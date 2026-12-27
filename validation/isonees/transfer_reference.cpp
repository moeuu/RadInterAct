// Independent static transfer test for the ISONEES study. See README.md.
// Each history starts with one isotropic photon. The scoring spheres contain
// the same air as the world. Neither a detector crystal nor dead time is modeled.
#include "reference_scene.hpp"

namespace {
// HITS deduplicates each category by history. The spectrum counts all photon
// entries so it is linear in the incident fluence. Rayleigh breaks directness.
struct Tally final : G4UserSteppingAction {
    const Room *room;
    const bool record_entries, record_directions;
    bool direct = false;
    struct Hits {
        int last = -1, n = 0;
        void mark(int event) {
            if (last != event) {
                last = event;
                ++n;
            }
        }
    };
    struct Bin {
        Hits uncollided, high, any;
        // Photon entries are linear scores. Retain the original unique-history
        // counts above as well, so that re-entry is visible in the comparison.
        std::array<int, 4> bands{};
        double bin0 = 0, bin2 = 0;
        int at511 = 0;
        int below5 = 0, born_by_annihilation = 0;
        std::array<int, 4> brems{};
        void score(double energy) {
            ++bands[energy < 80 ? 0 : energy < 300 ? 1 : energy < 600 ? 2 : 3];
            if (energy >= 510 && energy < 512)
                ++at511;
            const auto w = response_weights(energy);
            bin0 += w[0];
            bin2 += w[1];
        }
    };
    std::array<Bin, sensors> counts{};

    explicit Tally(const Room *geometry, bool entries, bool directions)
        : room(geometry), record_entries(entries), record_directions(directions) {}

    void UserSteppingAction(const G4Step *step) override {
        const auto *track = step->GetTrack();
        if (track->GetDefinition() != G4Gamma::Definition())
            return;
        const auto *end = step->GetPostStepPoint();
        if (track->GetParentID() == 0) {
            if (track->GetCurrentStepNumber() == 1)
                direct = true;
            const auto *process = end->GetProcessDefinedStep();
            if (process && process->GetProcessType() != fTransportation)
                direct = false;
        }
        const auto *volume = end->GetPhysicalVolume();
        if (!volume || end->GetStepStatus() != fGeomBoundary ||
            volume->GetLogicalVolume() != room->probe)
            return;
        const int event = G4RunManager::GetRunManager()->GetCurrentEvent()->GetEventID();
        auto &bin = counts.at(volume->GetCopyNo());
        const double e = end->GetKineticEnergy() / keV;
        bin.score(e);
        if (e < 5.)
            ++bin.below5;
        if (const auto *creator = track->GetCreatorProcess()) {
            // The process that created this photon, not its complete ancestry.
            if (creator->GetProcessName() == "eBrem" && e >= 5.)
                ++bin.brems[e < 80 ? 0 : e < 300 ? 1 : e < 600 ? 2 : 3];
            if (creator->GetProcessName() == "annihil")
                ++bin.born_by_annihilation;
        }
        if (record_entries) {
            std::cout << "ENTRY," << volume->GetCopyNo() << ','
                      << std::setprecision(15) << e;
            if (record_directions) {
                const auto d = end->GetMomentumDirection();
                std::cout << ',' << d.x() << ',' << d.y() << ',' << d.z() << ','
                          << int(track->GetParentID() == 0 && direct);
            }
            std::cout << '\n';
        }
        bin.any.mark(event);
        if (end->GetKineticEnergy() >= 600 * keV)
            bin.high.mark(event);
        if (track->GetParentID() == 0 && direct)
            bin.uncollided.mark(event);
    }
};
} // namespace

int main(int argc, char **argv) {
    if (argc < 6 || argc > 10) {
        std::cerr << "transfer_reference wall|store|raised|initial|final|slab open|covered SEED "
                     "EVENTS wall.tsv [geometry.txt [range_cut_mm "
                     "[slab_keV|--entries [line_keV]|--rays [line_keV]|--coefficients [option4|livermore|penelope]]]]\n";
        return 2;
    }
    const std::string source(argv[1]), port(argv[2]);
    const int seed = std::stoi(argv[3]), events = std::stoi(argv[4]);
    if ((source != "wall" && source != "store" && source != "raised" && source != "initial" &&
         source != "final" && source != "slab") ||
        (port != "open" && port != "covered") || events < 1 || seed < 1)
        return 2;

    G4RunManager run;
    const double cut_mm = argc >= 8 ? std::stod(argv[7]) : 0.7;
    const bool rays = argc >= 9 && std::string(argv[8]) == "--rays";
    const bool entries = rays || (argc >= 9 && std::string(argv[8]) == "--entries");
    const bool coefficients = argc >= 9 && std::string(argv[8]) == "--coefficients";
    if (argc == 10 && !entries && !coefficients)
        return 2;
    const std::string em = coefficients && argc == 10 ? argv[9] : "option4";
    if (em != "option4" && em != "livermore" && em != "penelope")
        return 2;
    const bool energy_sweep = argc == 9 && !entries && !coefficients;
    const double energy = entries && argc == 10 ? std::stod(argv[9])
                                     : (energy_sweep ? std::stod(argv[8]) : 661.657);
    if (!std::isfinite(cut_mm) || cut_mm <= 0. || !std::isfinite(energy) || energy <= 0. ||
        (energy_sweep && source != "slab"))
        return 2;
    if (entries)
        std::cout << std::setprecision(15) << "LINE," << energy << '\n';
    auto *geometry = new Room(port == "covered",
                              argc >= 7 ? argv[6] : "validation/isonees/transfer_geometry.txt");
    run.SetUserInitialization(geometry);
    auto *physics = new FTFP_BERT(0);
    // Alternative constructors are diagnostic only. Every transport run
    // uses the same physics, including when a non-Cs line is supplied.
    if (em == "livermore")
        physics->ReplacePhysics(new G4EmLivermorePhysics(0));
    else if (em == "penelope")
        physics->ReplacePhysics(new G4EmPenelopePhysics(0));
    else
        physics->ReplacePhysics(new G4EmStandardPhysics_option4(0));
    physics->SetDefaultCutValue(cut_mm * mm);
    run.SetUserInitialization(physics);
    auto *tally = new Tally(geometry, entries, rays);
    run.SetUserAction(new Source(source, argv[5], energy));
    run.SetUserAction(tally);
    run.Initialize();
    G4Random::setTheSeed(seed);
    const auto start = std::chrono::steady_clock::now();
    const auto cpu_start = std::clock();
    run.BeamOn(events);
    const double cpu = double(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!run.GetCurrentRun() || run.GetCurrentRun()->GetNumberOfEvent() != events)
        return 1;
    // Record the actual production thresholds. These are not transport cutoffs.
    const auto *cuts = G4ProductionCutsTable::GetProductionCutsTable();
    if (coefficients) {
        std::cout << "MODEL," << em << '\n';
        // Separate deterministic check of the direct term. Query after one
        // initialization event, without using that event as a scored history.
        G4EmCalculator calculator;
        double line;
        while (std::cin >> line) {
            if (!(line > 0) || !std::isfinite(line))
                throw std::runtime_error("invalid attenuation energy");
            for (std::size_t j = 0; j < cuts->GetTableSize(); ++j) {
                const auto *material = cuts->GetMaterialCutsCouple(j)->GetMaterial();
                const double mu = m / calculator.ComputeGammaAttenuationLength(line*keV, material);
                std::vector<double> terms;
                for (const auto *process : {"phot", "compt", "Rayl", "conv"})
                    terms.push_back(m * calculator.ComputeCrossSectionPerVolume(
                        line*keV, G4Gamma::Gamma(), process, material));
                std::cout << std::setprecision(15) << "MU," << G4VERSION_NUMBER << ','
                          << material->GetName() << ',' << line << ',' << mu;
                for (double term : terms)
                    std::cout << ',' << term;
                std::cout << '\n';
            }
        }
        return 0;
    }
    for (std::size_t j = 0; j < cuts->GetTableSize(); ++j) {
        const auto *material = cuts->GetMaterialCutsCouple(j)->GetMaterial();
        std::cout << "CUT," << material->GetName() << ',' << cut_mm << ','
                  << cuts->GetEnergyCutsVector(0)->at(j) / keV << '\n';
    }
    for (int i = 0; i < sensors; ++i) {
        const auto &bin = tally->counts[i];
        // The energy sweep uses incident entries, independent of the Cs counter.
        if (energy_sweep) {
            std::cout << std::setprecision(13) << "ENERGY," << G4VERSION_NUMBER << ','
                      << energy << ',' << seed << ',' << events << ',' << i << ','
                      << bin.uncollided.n;
            for (int hits : bin.bands)
                std::cout << ',' << hits;
            std::cout << ',' << bin.at511 << ',' << elapsed << ',' << cpu << '\n';
            std::cout << "SECONDARIES," << i << ',' << bin.below5 << ','
                      << bin.born_by_annihilation;
            for (int n : bin.brems)
                std::cout << ',' << n;
            std::cout << '\n';
            continue;
        }
        std::cout << "HITS," << G4VERSION_NUMBER << ',' << port << ',' << source << ',' << seed
                  << ',' << events << ',' << i << ',' << bin.uncollided.n << ',' << bin.high.n
                  << ',' << bin.any.n << '\n';
        std::cout << std::setprecision(13) << "SPECTRUM," << G4VERSION_NUMBER << ',' << port << ','
                  << source << ',' << seed << ',' << events << ',' << i << ',' << bin.uncollided.n
                  << ',' << bin.any.n;
        for (int hits : bin.bands)
            std::cout << ',' << hits;
        std::cout << ',' << bin.bin0 << ',' << bin.bin2 << ',' << elapsed << ',' << cpu << '\n';
    }
}
