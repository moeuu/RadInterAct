// Directional response of a four-crystal NaI spectrometer at 1 m from its
// front face. Dimensions and alignment follow Breitenmoser et al. (2022).
// The entrance layers and spacing are approximations (see README.md).
// Parallel beams can illuminate one nominal 4 L module or the whole array.
// --room instead follows isotropic photons from the laboratory source
// to deposits in each crystal, with the room present in the same history.
// --room-entries replaces the whole instrument by two transparent probes.
// No laboratory spectra or RadInterAct fields are read by Geant4.
#include "FTFP_BERT.hh"
#include "G4Box.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4RandomDirection.hh"
#include "G4Run.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4VProcess.hh"
#include "G4Version.hh"
#include "Randomize.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int bins = 3051;
constexpr double width = 0.60, height = 0.86;
constexpr double module_width = 0.14, module_height = 0.44;

struct Box final : G4VUserDetectorConstruction {
    explicit Box(bool one, bool angled, bool live, bool entries)
        : single(one), parallel_array(angled), laboratory(live), fluence(entries) {}
    const bool single;
    const bool parallel_array;
    const bool laboratory;
    const bool fluence;
    G4LogicalVolume *crystal = nullptr;
    G4LogicalVolume *probe = nullptr;
    G4VPhysicalVolume *Construct() override {
        auto *nist = G4NistManager::Instance();
        auto *vacuum = nist->FindOrBuildMaterial("G4_Galactic");
        auto *al = nist->FindOrBuildMaterial("G4_Al");
        auto *nai = nist->FindOrBuildMaterial("G4_SODIUM_IODIDE");
        const double span = parallel_array ? 2*m : m;
        auto *air = laboratory ? nist->FindOrBuildMaterial("G4_AIR") : vacuum;
        auto *space = laboratory ? new G4Box("world", 6*m, 6*m, 5*m)
                                 : new G4Box("world", 2*m, span, span);
        auto *world = new G4LogicalVolume(space, air, "world");
        auto *root = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
        auto *room = world;
        if (laboratory) {
            // Match spectrometer.laboratory() without importing its transport.
            auto *walls = new G4LogicalVolume(new G4Box("walls", 2.85*m, 2.45*m, 1.7*m),
                                              nist->FindOrBuildMaterial("G4_CONCRETE"), "walls");
            new G4PVPlacement(nullptr, {}, walls, "walls", world, false, 0, true);
            room = new G4LogicalVolume(new G4Box("room", 2.65*m, 2.25*m, 1.5*m), air, "room");
            new G4PVPlacement(nullptr, {}, room, "room", walls, false, 0, true);
        }
        if (fluence) {
            probe = new G4LogicalVolume(new G4Orb("probe", 38*mm), air, "probe");
            for (int j = 0; j < 2; ++j)
                new G4PVPlacement(nullptr, {j*150*mm,0,0}, probe, "probe", room, false, j, true);
            return root;
        }
        // One equivalent front skin, then four independent aluminium shells.
        // In the beam modes the region around the assembly is vacuum.
        auto *skin = new G4LogicalVolume(
            new G4Box("skin", 0.75*mm, (single ? module_width : width)*m/2,
                      (single ? module_height : height)*m/2), al, "skin");
        new G4PVPlacement(nullptr, {0.75*mm,0,0}, skin, "skin", room, false, 0, true);
        auto *shell = new G4LogicalVolume(
            new G4Box("case", 52*mm, 52*mm, 204*mm), al, "case");
        crystal = new G4LogicalVolume(
            new G4Box("crystal", 51*mm, 51*mm, 203*mm), nai, "crystal");
        new G4PVPlacement(nullptr, {}, crystal, "crystal", shell, false, 0, true);
        if (single) {
            new G4PVPlacement(nullptr, {54*mm,0,0}, shell, "case", room, false, 0, true);
            return root;
        }
        for (int j = 0; j < 4; ++j)
            new G4PVPlacement(nullptr, {150*mm, (j-1.5)*120*mm, 0}, shell, "case", room,
                              false, j, true);
        return root;
    }
};

struct Source final : G4VUserPrimaryGeneratorAction {
    G4ParticleGun gun{1};
    double area = 0;
    const bool single;
    const bool parallel_array;
    const double cosine;
    std::vector<double> energies, cumulative;
    explicit Source(bool one, bool angled, double c) : single(one), parallel_array(angled), cosine(c) {
        gun.SetParticleDefinition(G4Gamma::Definition());
        gun.SetParticlePosition({-m, 0, 0});
    }
    void GeneratePrimaries(G4Event *event) override {
        if (!energies.empty()) {
            const double u = G4UniformRand() * cumulative.back();
            const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), u);
            gun.SetParticleEnergy(energies.at(it - cumulative.begin()) * keV);
            gun.SetParticleMomentumDirection(G4RandomDirection());
            // Score unit-weight pulses per emitted photon. The external
            // normalization uses activity times total gamma yield per decay.
            area = 1.;
            gun.GeneratePrimaryVertex(event);
            return;
        }
        if (parallel_array) {
            // Uniform azimuth about the detector normal. Project a box enclosing
            // every component including the skin onto a plane normal to the
            // incident beam. This plane must cover the side and back faces too.
            const double phi = 2 * CLHEP::pi * G4UniformRand();
            const double a = std::cos(phi), b = std::sin(phi);
            const double sine = std::sqrt(std::max(0., 1 - cosine*cosine));
            const G4ThreeVector direction(cosine, sine*a, sine*b);
            const G4ThreeVector u(0., -b, a), v(-sine, cosine*a, cosine*b);
            auto extent = [](G4ThreeVector d) {
                return 0.202*std::abs(d.x()) + width*std::abs(d.y()) + height*std::abs(d.z());
            };
            const double du = extent(u), dv = extent(v);
            area = du * dv;
            const double y = du * (G4UniformRand() - 0.5);
            const double z = dv * (G4UniformRand() - 0.5);
            const G4ThreeVector center(0.101, 0, 0);
            gun.SetParticlePosition((center + y*u + z*v - direction)*m);
            gun.SetParticleMomentumDirection(direction);
            gun.GeneratePrimaryVertex(event);
            return;
        }
        if (single) {
            const double y = module_width * (G4UniformRand() - 0.5);
            const double z = module_height * (G4UniformRand() - 0.5);
            area = module_width * module_height;
            gun.SetParticlePosition({-m, y*m, z*m});
            gun.SetParticleMomentumDirection({1., 0., 0.});
            gun.GeneratePrimaryVertex(event);
            return;
        }
        const double y = width * (G4UniformRand() - 0.5);
        const double z = height * (G4UniformRand() - 0.5);
        const G4ThreeVector ray(1., y, z);
        // Uniform sampling of the front rectangle. Multiply dOmega/dA
        // by the reference distance squared to get area in square metres.
        area = width * height / (ray.mag2() * ray.mag());
        gun.SetParticleMomentumDirection(ray.unit());
        gun.GeneratePrimaryVertex(event);
    }
};

struct Accumulate final : G4UserEventAction {
    explicit Accumulate(const Source *src) : source(src) {}
    const Source *source;
    std::array<double,4> deposits{};
    std::array<double,bins> area{};
    void BeginOfEventAction(const G4Event *) override { deposits.fill(0.); }
    void EndOfEventAction(const G4Event *) override {
        for (double e : deposits) {
            if (!(e > 0.)) continue;
            const int lower = int(std::floor(e));
            const double fraction = e - lower;
            area.at(lower) += (1 - fraction) * source->area;
            area.at(lower + 1) += fraction * source->area;
        }
    }
};

struct Scoring final : G4UserSteppingAction {
    const Box *setup;
    Accumulate *event;
    bool direct = false;
    Scoring(const Box *detector, Accumulate *acc) : setup(detector), event(acc) {}
    void UserSteppingAction(const G4Step *step) override {
        if (setup->fluence) {
            const auto *track = step->GetTrack();
            if (track->GetDefinition() != G4Gamma::Gamma()) return;
            const auto *post = step->GetPostStepPoint();
            if (track->GetParentID() == 0) {
                if (track->GetCurrentStepNumber() == 1) direct = true;
                const auto *proc = post->GetProcessDefinedStep();
                if (proc && proc->GetProcessType() != fTransportation) direct = false;
            }
            const auto *volume = post->GetPhysicalVolume();
            if (volume && volume->GetLogicalVolume() == setup->probe
                && post->GetStepStatus() == fGeomBoundary) {
                std::cout << "ENTRANCE," << volume->GetCopyNo() << ','
                          << std::setprecision(15) << post->GetKineticEnergy()/keV << ','
                          << post->GetMomentumDirection().x() << ','
                          << int(track->GetParentID() == 0 && direct) << '\n';
            }
            return;
        }
        const auto *pre = step->GetPreStepPoint();
        if (pre->GetPhysicalVolume()->GetLogicalVolume() == setup->crystal) {
            const int crystal = pre->GetTouchableHandle()->GetCopyNumber(1);
            event->deposits.at(crystal) += step->GetTotalEnergyDeposit() / keV;
        }
    }
};
} // namespace

int main(int argc, char **argv) {
    const bool single = argc == 4 && std::string(argv[3]) == "--single-parallel";
    const bool fluence = argc == 4 && std::string(argv[3]) == "--room-entries";
    const bool laboratory = fluence || (argc == 4 && std::string(argv[3]) == "--room");
    const bool angled = argc == 5 && std::string(argv[3]) == "--array-cosine";
    if (argc != 3 && !single && !angled && !laboratory) {
        std::cerr << "crystal_response histories first_seed [--single-parallel | --array-cosine c] < energies_keV.txt\n"
                     "crystal_response histories seed --room|--room-entries < energy_keV_yield.txt\n";
        return 2;
    }
    const double cosine = angled ? std::stod(argv[4]) : 1.;
    if (!(cosine >= -1 && cosine <= 1)) return 2;
    const int n = std::stoi(argv[1]);
    int seed = std::stoi(argv[2]);
    if (n <= 0 || seed <= 0) return 2;
    G4RunManager run;
    auto *geometry = new Box(single, angled, laboratory, fluence);
    auto *physics = new FTFP_BERT(0);
    physics->ReplacePhysics(new G4EmStandardPhysics_option4(0));
    physics->SetDefaultCutValue(0.01*mm);
    run.SetUserInitialization(geometry);
    run.SetUserInitialization(physics);
    auto *source = new Source(single, angled, cosine);
    auto *acc = new Accumulate(source);
    run.SetUserAction(source);
    run.SetUserAction(acc);
    run.SetUserAction(new Scoring(geometry, acc));
    run.Initialize();
    double energy;
    if (laboratory) {
        double prob, sum = 0.;
        while (std::cin >> energy) {
            if (!(energy >= 50 && energy <= 3000) || !(std::cin >> prob)
                || !(prob > 0.) || !std::isfinite(prob)) return 2;
            source->energies.push_back(energy);
            source->cumulative.push_back(sum += prob);
        }
        if (!std::cin.eof() || source->energies.empty()) return 2;
        G4Random::setTheSeed(seed);
        run.BeamOn(n);
        if (!run.GetCurrentRun() || run.GetCurrentRun()->GetNumberOfEvent() != n) return 1;
        std::cout << std::setprecision(15) << (fluence ? "FIELD," : "ROOM,") << G4VERSION_NUMBER << ','
                  << source->energies.size() << ',' << sum << ',' << seed << ',' << n;
        if (!fluence)
            for (double d : acc->area) std::cout << ',' << d / n;
        std::cout << std::endl;
        return 0;
    }
    while (std::cin >> energy) {
        if (!(energy >= 5 && energy <= 3000)) return 2;
        source->gun.SetParticleEnergy(energy*keV);
        G4Random::setTheSeed(seed);
        acc->area.fill(0.);
        run.BeamOn(n);
        if (!run.GetCurrentRun() || run.GetCurrentRun()->GetNumberOfEvent() != n) return 1;
        std::cout << std::setprecision(12) << (single ? "MODULE," : angled ? "ARRAY," : "CRYSTAL,")
                  << G4VERSION_NUMBER << ',' << energy
                  << ',' << seed++ << ',' << n;
        if (angled) std::cout << ',' << cosine;
        for (double a : acc->area) std::cout << ',' << a / n;
        std::cout << std::endl;
    }
    return std::cin.eof() ? 0 : 2;
}
