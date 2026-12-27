// Geant4 cross-check for weak signals in distant rooms and behind lead.
// Keep each ordinary history intact. Independently aim its final free flights
// at the original 38 mm spheres with the conditional azimuth probability.
// Geant4 transports each additional photon only up to its first interaction.
#include "reference_scene.hpp"
#include "G4EmParameters.hh"
#include "G4EmProcessSubType.hh"
#include "CLHEP/Random/MixMaxRng.h"
#include <cstdint>
#include <random>

namespace {
using Vec = G4ThreeVector;
constexpr int stride = 128;

struct Query {
    Vec position, direction;
    double energy, weight;
    int sensor;
    bool primary;
    long start_seed = 0;
    std::size_t site = 0;
};

// Cumulative efficiencies at two pulse-height cuts, relative to 75 mm².
// Interpolate on incident energy before combining entries and dead time.
struct PulseTable {
    std::vector<std::array<double, 3>> rows;
    void load(const std::string &path) {
        std::ifstream input(path);
        std::array<double, 3> r;
        while (input >> r[0] >> r[1] >> r[2]) {
            if (!std::isfinite(r[0]+r[1]+r[2]) || r[0]<=0 || r[1]<r[2] || r[2]<0 ||
                (!rows.empty() && r[0]<=rows.back()[0]))
                throw std::runtime_error("invalid pulse response");
            rows.push_back(r);
        }
        if (!input.eof() || rows.size()<2 || rows.back()[0]<661.657)
            throw std::runtime_error("incomplete pulse response");
    }
    bool active() const { return !rows.empty(); }
    std::array<double, 2> weights(double e) const {
        if (e < rows.front()[0]) return {};
        auto hi=std::lower_bound(rows.begin()+1, rows.end(), e,
            [](const auto &row, double value) { return row[0]<value; });
        if (hi==rows.end()) throw std::runtime_error("pulse response out of range");
        const auto &a=*(hi-1), &b=*hi;
        const double u=(e-a[0])/(b[0]-a[0]);
        return {a[1]+u*(b[1]-a[1]), a[2]+u*(b[2]-a[2])};
    }
};

struct Scores {
    long long analog_hits = 0, direct_hits = 0, secondary_hits = 0;
    long long direct_attempts = 0, scatter_attempts = 0;
    long long direct_entries = 0, scatter_entries = 0;
    double analog_score = 0., analog_direct = 0., secondary_score = 0.;
    double direct = 0., scattered = 0.;
    enum Component { analog, primary_leg, scatter_leg, secondary_leg };
    std::array<std::array<double, 2>, 4> pulse{};
    void deposit(const PulseTable &table, Component k, double energy, double scale) {
        if (!table.active()) return;
        const auto w=table.weights(energy/keV);
        for (int j=0; j<2; ++j) pulse[k][j]+=scale*w[j];
    }
};

struct Flights final : G4VUserPrimaryGeneratorAction {
    Source emitter;
    G4ParticleGun ray{1};
    std::vector<Query> queries;
    bool testing = false;
    const Query *current = nullptr;
    const bool paired;
    bool by_site = false;
    std::size_t launched = 0, site = 0;
    std::mt19937_64 starts, auxiliary;

    Flights(const std::string &phase, const std::string &path, unsigned seed, bool common)
        : emitter(phase, path, 661.657), paired(common), starts(seed), auxiliary(seed) {
        ray.SetParticleDefinition(G4Gamma::Definition());
    }

    static long start(std::mt19937_64 &stream) {
        static_assert(sizeof(long)>=8, "paired streams require 64-bit seeds");
        return 1L + static_cast<long>(stream() >> 2);
    }

    void GeneratePrimaries(G4Event *event) override {
        if (!testing) {
            // The paired runs use two draws per incident photon, even
            // after early absorption and across BeamOn block boundaries.
            if (paired) {
                G4Random::setTheSeed(start(starts));
                auxiliary.seed(starts());
            }
            if (by_site) {
                // One stratum per actual emission site, independent of its
                // activity. Keep this counter across BeamOn boundaries.
                site = launched++ % emitter.positions.size();
                emitter.gun.SetParticlePosition(emitter.positions[site]);
                emitter.gun.SetParticleMomentumDirection(G4RandomDirection());
                emitter.gun.GeneratePrimaryVertex(event);
            } else {
                emitter.GeneratePrimaries(event);
            }
            return;
        }
        current = &queries.at(event->GetEventID());
        if (current->start_seed) G4Random::setTheSeed(current->start_seed);
        ray.SetParticlePosition(current->position);
        ray.SetParticleMomentumDirection(current->direction);
        ray.SetParticleEnergy(current->energy);
        ray.GeneratePrimaryVertex(event);
    }
};

struct Collect final : G4UserSteppingAction {
    const Room &room;
    Flights &flights;
    PulseTable pulses;
    const bool all_energies;
    std::array<Scores,sensors> scores{};
    // Per-site sums of conditional direct, scatter, secondary and ordinary
    // entry scores. Reweight only AFTER transport, before detector losses.
    std::vector<std::array<std::array<double,4>,sensors>> response;
    bool first_flight = true;

    Collect(const Room &geometry, Flights &generator, bool count_entries)
        : room(geometry), flights(generator), all_energies(count_entries) {}

    double unit() { return (static_cast<double>(flights.auxiliary() >> 12) + 0.5) * 0x1p-52; }

    // Uniform solid angle of a finite sphere seen from an isotropic source.
    // Thin the direct proposals by an independent Bernoulli draw.
    void isotropic(const Vec &p, double energy) {
        if (flights.by_site) {
            // Exactly one isotropic proposal per 128 launches at each
            // site avoids random fluctuations in the number of proposals.
            if ((flights.launched-1)/response.size() % stride != 0) return;
        } else if (unit() >= 1. / stride) return;
        for (int j = 0; j < sensors; ++j) {
            const Vec delta = room.centers[j] - p;
            const double r2 = probe_radius * probe_radius / delta.mag2();
            if (!(r2 < 1.)) throw std::runtime_error("emitter inside probe");
            const double span = r2 / (1. + std::sqrt(1. - r2));
            const double dc = span * unit();
            const double phi = CLHEP::twopi * unit();
            const double s = std::sqrt(dc * (2. - dc));
            Vec d(s * std::cos(phi), s * std::sin(phi), 1. - dc);
            d.rotateUz(delta.unit());
            flights.queries.push_back({p, d, energy, 0.5 * span * stride, j, true,
                                       flights.paired ? Flights::start(flights.auxiliary) : 0,
                                       flights.site});
            ++scores[j].direct_attempts;
        }
    }

    // At fixed outgoing energy and polar angle the unpolarized scattering
    // law is uniform in azimuth about the incoming direction. Retain that
    // polar angle and energy from Geant4, including its Doppler model.
    void scatter(const Vec &p, const Vec &in, const Vec &out, double energy) {
        const double c = std::clamp(in.dot(out), -1., 1.);
        const double s = std::sqrt(std::max(0., 1. - c*c));
        for (int j = 0; j < sensors; ++j) {
            // In a paired run, reserve the same two draws per surviving
            // collision and probe, even for an empty arc. Each survival
            // query gets a distinct stream. Boundary steps use no draws.
            const double u = flights.paired ? unit() : 0.;
            const long start = flights.paired ? Flights::start(flights.auxiliary) : 0;
            const Vec v = room.centers[j] - p;
            const double d2 = v.mag2();
            if (d2 <= probe_radius*probe_radius) continue; // born inside: no entry
            // Intersection if c*a + s*b*cos(phi) >= sqrt(d^2-r^2).
            const double a = in.dot(v);
            const double b2 = std::max(0., d2 - a*a);
            const double lower = std::sqrt(d2 - probe_radius*probe_radius) - c*a;
            if (lower > 0. && lower*lower >= s*s*b2) continue;
            const double den = s * std::sqrt(b2);
            Vec direction = out;
            double probability = 1.;
            if (den > 0. && lower > -den) {
                const double half = std::acos(std::clamp(lower/den, -1., 1.));
                if (half <= 0.) continue;
                const double phi = half * (2.*(flights.paired ? u : unit())-1.);
                const Vec basis = (v - a*in).unit();
                direction = c*in + s*(std::cos(phi)*basis + std::sin(phi)*in.cross(basis));
                probability = half/CLHEP::pi;
            }
            flights.queries.push_back({p, direction, energy, probability, j, false, start, flights.site});
            ++scores[j].scatter_attempts;
        }
    }

    void UserSteppingAction(const G4Step *step) override {
        auto *track = step->GetTrack();
        if (track->GetDefinition() != G4Gamma::Gamma()) return;
        const auto *pre = step->GetPreStepPoint();
        const auto *post = step->GetPostStepPoint();
        const auto *proc = post->GetProcessDefinedStep();
        const bool collision = proc && proc->GetProcessType() != fTransportation;
        const auto *volume = post->GetPhysicalVolume();
        const bool entry = volume && post->GetStepStatus() == fGeomBoundary &&
                           volume->GetLogicalVolume() == room.probe;
        const double energy = post->GetKineticEnergy();
        auto weight = [this](double e) {
            if (all_energies) return 1.;
            const auto w = response_weights(e / keV);
            return w[0]+w[1];
        };

        if (flights.testing) {
            // A query is only a survival test. Even if it creates particles,
            // neither they nor later flights contribute to either score.
            if (collision || track->GetParentID() != 0) {
                track->SetTrackStatus(fKillTrackAndSecondaries);
                return;
            }
            const auto &q = *flights.current;
            if (entry && volume->GetCopyNo() == q.sensor) {
                auto &bin = scores[q.sensor];
                if (flights.by_site)
                    response[q.site][q.sensor][q.primary ? 0 : 1] += q.weight * weight(energy);
                if (q.primary) {
                    ++bin.direct_entries;
                    bin.direct += q.weight * weight(energy);
                    bin.deposit(pulses, Scores::primary_leg,energy,q.weight);
                } else {
                    ++bin.scatter_entries;
                    bin.scattered += q.weight * weight(energy);
                    bin.deposit(pulses, Scores::scatter_leg,energy,q.weight);
                }
                track->SetTrackStatus(fKillTrackAndSecondaries);
            }
            return;
        }

        if (track->GetCurrentStepNumber() == 1) {
            first_flight = true;
            if (track->GetParentID() == 0)
                isotropic(pre->GetPosition(), pre->GetKineticEnergy());
        }
        if (collision) {
            first_flight = false;
            if (track->GetTrackStatus() == fAlive &&
                (all_energies || pulses.active() || energy >= 80*keV)) {
                const int type = proc->GetProcessSubType();
                if (type != fComptonScattering && type != fRayleigh)
                    throw std::runtime_error("unexpected surviving gamma process: " +
                                             std::string(proc->GetProcessName()));
                scatter(post->GetPosition(), pre->GetMomentumDirection(),
                        post->GetMomentumDirection(), energy);
            }
        }
        if (!entry) return;
        auto &bin = scores.at(volume->GetCopyNo());
        if (flights.by_site)
            response[flights.site][volume->GetCopyNo()][3] += weight(energy);
        ++bin.analog_hits;
        bin.analog_score += weight(energy);
        bin.deposit(pulses, Scores::analog,energy,1.);
        if (first_flight) {
            if (track->GetParentID() == 0) {
                ++bin.direct_hits;
                bin.analog_direct += weight(energy);
            } else {
                // Keep the first leg of secondary photons fully analog.
                // This includes bremsstrahlung and atomic de-excitation.
                ++bin.secondary_hits;
                bin.secondary_score += weight(energy);
                if (flights.by_site)
                    response[flights.site][volume->GetCopyNo()][2] += weight(energy);
                bin.deposit(pulses, Scores::secondary_leg,energy,1.);
            }
        }
    }
};
} // namespace

int main(int argc, char **argv) {
    const bool sites = argc==7 && std::string(argv[6])=="--by-site";
    const bool paired = argc==7 && std::string(argv[6])=="--paired";
    const bool individual = argc==10 && std::string(argv[9])=="--individual-gamma";
    const bool pulse = (argc==8 || argc==9 || individual) && std::string(argv[6])=="--pulse";
    if (argc != 6 && !paired && !pulse && !sites) {
        std::cerr << "last_flight initial|final|slab|store|raised seed histories "
                     "sources.tsv geometry.txt [--paired | --by-site | --pulse weights.tsv "
                     "[keV [--individual-gamma]]]\n";
        return 2;
    }
    const std::string phase = argv[1];
    const int seed = std::stoi(argv[2]), histories = std::stoi(argv[3]);
    const bool covered = phase == "store" || phase == "raised";
    if ((!covered && phase != "slab" && phase != "initial" && phase != "final") ||
        seed <= 0 || histories <= 0) return 2;
    if ((pulse || paired) && phase!="initial" && phase!="final") return 2;
    if (paired) G4Random::setTheEngine(new CLHEP::MixMaxRng(seed));
    G4RunManager run;
    auto *room = new Room(covered, argv[5]);
    run.SetUserInitialization(room);
    auto *physics = new FTFP_BERT(0);
    physics->ReplacePhysics(new G4EmStandardPhysics_option4(0));
    // Diagnostic for Co-60. In Geant4 11.2.1 the default general gamma
    // table omits Rayleigh above the pair-production threshold. Keep
    // the default reference unchanged unless explicitly requested.
    if (individual) G4EmParameters::Instance()->SetGeneralProcessActive(false);
    physics->SetDefaultCutValue(0.01*mm);
    run.SetUserInitialization(physics);
    auto *flights = new Flights(phase, argv[4], seed, paired);
    auto *collect = new Collect(*room, *flights, phase == "slab");
    if (sites) {
        const auto n = flights->emitter.positions.size();
        if (!n || histories % (stride*n) != 0)
            throw std::runtime_error("need a multiple of 128 emissions per site");
        flights->by_site = true;
        collect->response.resize(n);
    }
    if (pulse) {
        collect->pulses.load(argv[7]);
        if (argc>=9) {
            const double energy = std::stod(argv[8]);
            if (!(energy>0 && energy<=collect->pulses.rows.back()[0]))
                throw std::runtime_error("energy outside the instrument response");
            flights->emitter.gun.SetParticleEnergy(energy*keV);
            std::cout << "INCIDENT_KEV," << std::setprecision(15) << energy << '\n';
        }
    }
    run.SetUserAction(flights);
    run.SetUserAction(collect);
    run.Initialize();
    if (individual) {
        if (G4EmParameters::Instance()->GeneralProcessActive())
            throw std::runtime_error("individual gamma processes not selected");
        std::cout << "INDIVIDUAL_GAMMA,1\n";
    }
    if (G4EmParameters::Instance()->EnablePolarisation())
        throw std::runtime_error("azimuthal conditioning requires unpolarized transport");
    G4Random::setTheSeed(seed);
    const auto wall = std::chrono::steady_clock::now();
    const auto cpu = std::clock();
    auto execute = [&](int n) {
        if (!n) return;
        run.BeamOn(n);
        if (!run.GetCurrentRun() || run.GetCurrentRun()->GetNumberOfEvent() != n)
            throw std::runtime_error("truncated history batch");
    };
    // Bounded memory only; never truncate either set of events.
    for (int i = 0; i < histories; ) {
        const int block = std::min(250000, histories-i);
        flights->queries.clear();
        flights->testing = false;
        execute(block);
        flights->testing = true;
        execute(static_cast<int>(flights->queries.size()));
        i += block;
    }
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall).count();
    const double cpu_s = double(std::clock() - cpu) / CLOCKS_PER_SEC;
    if (sites) {
        if (flights->launched != static_cast<std::size_t>(histories))
            throw std::runtime_error("incomplete source strata");
        for (std::size_t site=0; site<collect->response.size(); ++site) {
            for (int j=0; j<sensors; ++j) {
                std::cout << "BASIS," << G4VERSION_NUMBER << ',' << seed << ','
                          << histories/collect->response.size() << ',' << site << ',' << j;
                for (double v:collect->response[site][j])
                    std::cout << ',' << std::setprecision(16) << v;
                std::cout << '\n';
            }
        }
    }
    for (int i = 0; i < sensors; ++i) {
        const auto &b = collect->scores[i];
        std::cout << "FLIGHT," << std::setprecision(15) << G4VERSION_NUMBER << ','
                  << phase << ',' << seed << ',' << histories << ',' << i << ','
                  << b.analog_hits << ',' << b.direct_hits << ',' << b.secondary_hits << ','
                  << b.analog_score << ',' << b.analog_direct << ',' << b.secondary_score << ','
                  << b.direct_attempts << ',' << b.scatter_attempts << ','
                  << b.direct_entries << ',' << b.scatter_entries << ','
                  << b.direct << ',' << b.scattered << ',' << seconds << ',' << cpu_s;
        if (pulse)
            for (const auto &component : b.pulse)
                std::cout << ',' << component[0] << ',' << component[1];
        std::cout << '\n';
    }
}
