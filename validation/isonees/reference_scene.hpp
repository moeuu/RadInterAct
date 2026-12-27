// Geometry, isotropic sampling and detector weighting shared by
// the analog and conditional Geant4 reference runs. Lengths in geometry
// files are metres. No RadInterAct transport or response code is included.
#pragma once
#include "FTFP_BERT.hh"
#include "G4Box.hh"
#include "G4EmCalculator.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmPenelopePhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RandomDirection.hh"
#include "G4Run.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Polyhedra.hh"
#include "G4SubtractionSolid.hh"
#include "G4Transform3D.hh"
#include "G4UserSteppingAction.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"
#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
#ifndef RADINTERACT_PROBES
#define RADINTERACT_PROBES 18
#endif
constexpr int sensors = RADINTERACT_PROBES;
static_assert(sensors > 0);
const double probe_radius = 38 * mm;

struct Room final : G4VUserDetectorConstruction {
    const bool covered;
    G4LogicalVolume *probe = nullptr;
    std::array<G4ThreeVector, sensors> centers;

    const std::string path;
    Room(bool cover, std::string input) : covered(cover), path(std::move(input)) {}

    G4VPhysicalVolume *Construct() override {
        auto *nist = G4NistManager::Instance();
        auto *air = nist->FindOrBuildMaterial("G4_AIR");
        auto *concrete = nist->FindOrBuildMaterial("G4_CONCRETE");
        auto *lead = nist->FindOrBuildMaterial("G4_Pb");
        std::ifstream input(path);
        if (!input)
            throw std::runtime_error("cannot read " + path);
        std::string kind;
        double x = 18, y = 8, z = 6;
        G4Material *steel = nullptr;
        if (input >> kind && kind == "world") {
            if (!(input >> x >> y >> z) || x <= 0 || y <= 0 || z <= 0)
                throw std::runtime_error("invalid world");
            steel = new G4Material("steel", 7.85 * g / cm3, 2);
            steel->AddElement(nist->FindOrBuildElement("Fe"), 0.98);
            steel->AddElement(nist->FindOrBuildElement("C"), 0.02);
        } else {
            input.clear();
            input.seekg(0);
        }
        auto *world = new G4LogicalVolume(new G4Box("world", x * m, y * m, z * m), air, "world");
        auto *root = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);

        // Two working rooms and connecting passage. Split overlapping corners
        // into disjoint volumes. Omit the distant wings, robots and equipment.
        int copy = 0;
        auto box = [&](G4Material *material, double x0, double x1, double y0, double y1, double z0,
                       double z1) {
            auto *solid =
                new G4Box("slab", (x1 - x0) * m / 2, (y1 - y0) * m / 2, (z1 - z0) * m / 2);
            auto *volume = new G4LogicalVolume(solid, material, "slab");
            G4ThreeVector center((x0 + x1) * m / 2, (y0 + y1) * m / 2, (z0 + z1) * m / 2);
            new G4PVPlacement(nullptr, center, volume, "slab", world, false, copy++, true);
        };
        // The native solver and this independent reference consume the same
        // ordered box bounds and probe centers. Units in the file are metres.
        int probes = 0;
        probe = new G4LogicalVolume(new G4Orb("probe", probe_radius), air, "probe");
        auto oriented_box = [&]() {
            double u[15];
            for (double &v : u)
                if (!(input >> v) || !std::isfinite(v))
                    throw std::runtime_error("invalid measured part pose");
            auto vec = [&](int i) { return G4ThreeVector(u[i], u[i + 1], u[i + 2]); };
            const G4RotationMatrix axes(vec(6), vec(9), vec(12));
            const G4Transform3D pose(axes, vec(0) * m);
            auto *solid = new G4Box("plate", u[3] * m, u[4] * m, u[5] * m);
            return std::make_pair(solid, pose);
        };
        while (input >> kind) {
            if (kind == "oriented_lead" || kind == "oriented_aluminum" ||
                kind == "oriented_water" || (steel && (kind == "oriented_steel" ||
                                                         kind == "trimmed_steel"))) {
                const auto [block, pose] = oriented_box();
                G4VSolid *solid = block;
                if (kind == "trimmed_steel") {
                    // The loaded carrier can settle a few micrometres into
                    // the store floor. Keep the complete, denser lead volume.
                    int n;
                    if (!(input >> n) || n < 1)
                        throw std::runtime_error("missing support bounds");
                    for (int i = 0; i < n; ++i) {
                        double a,b,c,d,e,f;
                        if (!(input >> a >> b >> c >> d >> e >> f) || a >= b || c >= d || e >= f)
                            throw std::runtime_error("invalid support");
                        const G4ThreeVector center((a+b)*m/2,(c+d)*m/2,(e+f)*m/2);
                        auto *support = new G4Box("support", (b-a)*m/2, (d-c)*m/2, (f-e)*m/2);
                        const G4Transform3D frame(G4RotationMatrix(), center);
                        solid = new G4SubtractionSolid("foot", solid, support, pose.inverse()*frame);
                    }
                }
                auto *material = kind == "oriented_lead" ? lead : steel;
                if (kind == "oriented_aluminum") material = nist->FindOrBuildMaterial("G4_Al");
                if (kind == "oriented_water") material = nist->FindOrBuildMaterial("G4_WATER");
                auto *volume = new G4LogicalVolume(solid, material, "plate");
                new G4PVPlacement(pose, volume, "plate", world, false, copy++, true);
                continue;
            }
            if (kind == "prism") {
                // Preserve the 64-sided USD cylinder including its orientation.
                int axis, cutters;
                double lo[3], hi[3];
                if (!steel ||
                    !(input >> axis >> lo[0] >> hi[0] >> lo[1] >> hi[1] >> lo[2] >> hi[2] >>
                      cutters) ||
                    axis < 0 || axis >= 3 || cutters < 0)
                    throw std::runtime_error("invalid equipment prism");
                G4ThreeVector center;
                for (int k = 0; k < 3; ++k)
                    center[k] = (hi[k] + lo[k]) * m / 2;
                G4RotationMatrix rotation;
                if (axis == 0)
                    rotation.rotateY(90 * deg);
                if (axis == 1)
                    rotation.rotateX(-90 * deg);
                G4Transform3D placement(rotation, center);
                const int radial = (axis + 1) % 3;
                const double half = (hi[axis] - lo[axis]) * m / 2;
                const double apothem = (hi[radial] - lo[radial]) * m / 2 * std::cos(180 * deg / 64);
                const double zs[] = {-half, half}, inner[] = {0, 0}, outer[] = {apothem, apothem};
                G4VSolid *solid =
                    new G4Polyhedra("steel part", 0, 360 * deg, 64, 2, zs, inner, outer);
                for (int i = 0; i < cutters; ++i) {
                    double a, b, c, d, e, f;
                    if (!(input >> a >> b >> c >> d >> e >> f))
                        throw std::runtime_error("missing union interface");
                    auto *block =
                        new G4Box("cut", (b - a) * m / 2, (d - c) * m / 2, (f - e) * m / 2);
                    G4ThreeVector mid((a + b) * m / 2, (c + d) * m / 2, (e + f) * m / 2);
                    solid = new G4SubtractionSolid("trim", solid, block,
                                                   placement.inverse() *
                                                       G4Transform3D(G4RotationMatrix(), mid));
                }
                auto *part = new G4LogicalVolume(solid, steel, "equipment");
                new G4PVPlacement(placement, part, "equipment", world, false, copy++, true);
                continue;
            }
            double a, b, c, d, e, f;
            if (!(input >> a >> b >> c))
                throw std::runtime_error("invalid geometry row");
            if (kind == "probe") {
                if (probes >= sensors)
                    throw std::runtime_error("too many stations");
                centers[probes] = G4ThreeVector(a, b, c) * m;
                new G4PVPlacement(nullptr, G4ThreeVector(a, b, c) * m, probe, "probe", world, false,
                                  probes++, true);
            } else {
                if (!(input >> d >> e >> f) || a >= b || c >= d || e >= f)
                    throw std::runtime_error("invalid box bounds");
                if (kind == "cover" && !covered)
                    continue;
                if (kind == "trimmed_concrete") {
                    int n;
                    if (!(input >> n) || n < 1)
                        throw std::runtime_error("invalid floor cutters");
                    G4VSolid *floor = new G4Box("floor", (b - a) * m / 2, (d - c) * m / 2, (f - e) * m / 2);
                    const G4ThreeVector center((a + b) * m / 2, (c + d) * m / 2, (e + f) * m / 2);
                    const G4Transform3D frame(G4RotationMatrix(), center);
                    for (int i = 0; i < n; ++i) {
                        const auto [part, pose] = oriented_box();
                        floor = new G4SubtractionSolid("floor", floor, part, frame.inverse() * pose);
                    }
                    auto *volume = new G4LogicalVolume(floor, concrete, "floor");
                    new G4PVPlacement(frame, volume, "floor", world, false, copy++, true);
                    continue;
                }
                G4Material *material = nullptr;
                if (kind == "concrete")
                    material = concrete;
                else if (kind == "steel")
                    material = steel;
                else if (kind == "water")
                    material = nist->FindOrBuildMaterial("G4_WATER");
                else if (kind == "aluminum")
                    material = nist->FindOrBuildMaterial("G4_Al");
                else if (kind == "lead" || kind == "cover")
                    material = lead;
                if (!material)
                    throw std::runtime_error("invalid material");
                box(material, a, b, c, d, e, f);
            }
        }
        if (probes != sensors)
            throw std::runtime_error("incomplete detector list");
        return root;
    }
};

struct Source final : G4VUserPrimaryGeneratorAction {
    G4ParticleGun gun{1};
    std::vector<G4ThreeVector> positions;
    std::vector<double> cumulative;

    Source(const std::string &placement, const std::string &path, double energy) {
        gun.SetParticleDefinition(G4Gamma::Definition());
        gun.SetParticleEnergy(energy * keV);
        if (placement == "slab") {
            gun.SetParticlePosition(G4ThreeVector());
            return;
        }
        if (placement == "store" || placement == "raised") {
            gun.SetParticlePosition(G4ThreeVector(-4.6, 2.6, placement == "raised" ? 0.70 : 0.02) *
                                    m);
            return;
        }
        std::ifstream input(path);
        double x, y, z, weight, sum = 0;
        while (input >> x >> y >> z >> weight) {
            if (!(weight > 0) || !std::isfinite(weight + x + y + z))
                throw std::runtime_error("invalid removed-activity sample");
            positions.push_back(G4ThreeVector(x, y, z) * m);
            cumulative.push_back(sum += weight);
        }
        if (!input.eof() || positions.empty())
            throw std::runtime_error("invalid wall source file");
    }

    void GeneratePrimaries(G4Event *event) override {
        if (!positions.empty()) {
            const double u = G4UniformRand() * cumulative.back();
            const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), u);
            gun.SetParticlePosition(positions.at(it - cumulative.begin()));
        }
        gun.SetParticleMomentumDirection(G4RandomDirection());
        gun.GeneratePrimaryVertex(event);
    }
};

// Synthetic response in units of the 75 mm² area at the Cs-137 line.
inline std::array<double, 2> response_weights(double energy_keV) {
    if (energy_keV < 80.) return {0., 0.};
    if (energy_keV < 300.)
        return {(180.0 - (energy_keV - 80.0) * 70.0 / 220.0) / 75.0, 0.};
    const double fraction = std::min(1.0, (energy_keV - 300.0) / (661.657 - 300.0));
    return {(1.0 - fraction) * 110.0 / 75.0, fraction};
}
} // namespace
