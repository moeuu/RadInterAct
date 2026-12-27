"""Geant4 and RadInterAct energy transfer through finite slabs, including air.

Both solvers use 18 distinct, non-intersecting air probes. Score linear photon
entries at the front surface of a transparent sphere. The 510–512 keV window
overlaps the 300–600 keV band and must not be added to the four disjoint bins.
"""

import argparse
import csv
import io
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

E = (80.997, 122.0607, 356.0134, 511.0, 661.657, 1173.228, 1332.492, 1836.06, 2614.511)
SLABS = dict(air=0, water=0.1, concrete=0.08, aluminum=0.04, steel=0.015, lead=0.0005)
# Same gauges as the portable screen and receiver, still in the controlled
# 2 m × 2 m slab geometry to isolate the sheet spectrum from the frame.
GAUGES = {"lead": 0.0004, "steel": 0.0008}
PANELS = {"full": 0, "penetration": 20_000_000, "secondary": 30_000_000, "hardware": 40_000_000}
# The three conditions above 5% on the original survey. Independently
# resample all three, spending extra histories on the 286-entry profile.
PENETRATION = {
    ("steel", E[0]): 90_000_000,
    ("concrete", E[0]): 10_000_000,
    ("steel", E[1]): 10_000_000,
}
ORIGIN = ("below5", "annihilation", "brem_low", "brem_mid", "brem_upper", "brem_high")
XYZ = np.asarray(
    [[1.0, y, z] for y in (-0.4, -0.24, -0.08, 0.08, 0.24, 0.4) for z in (-0.32, 0, 0.32)]
)
WORLD = ((-6, -6, -6), (6, 6, 6))
PROBE = 0.038
FIELDS = (
    "energy_keV",
    "seed",
    "histories",
    "station",
    "uncollided",
    "below80",
    "from80",
    "from300",
    "from600",
    "at511",
    "wall_s",
    "cpu_s",
)


def geometry(material, depth, path):
    with path.open("w") as stream:
        print("world", *WORLD[1], file=stream)
        if depth:
            print(material, 0.5 - depth / 2, 0.5 + depth / 2, -1, 1, -1, 1, file=stream)
        for p in XYZ:
            print("probe", *p, file=stream)


def reference(binary, path, energy, seed, histories, diagnostics=False):
    cmd = [
        str(binary),
        "slab",
        "open",
        str(seed),
        str(histories),
        str(path),
        str(path),
        "0.01",
        str(energy),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode or "G4Exception" in p.stdout or "overlap is detected" in p.stdout:
        raise RuntimeError(p.stdout[-1600:])
    rows = [row for row in csv.reader(io.StringIO(p.stdout)) if row and row[0] == "ENERGY"]
    if len(rows) != len(XYZ):
        raise ValueError("incomplete spectrum")
    for i, row in enumerate(rows):
        if (
            len(row) != len(FIELDS) + 2
            or row[1] != "1121"
            or tuple(map(float, row[2:6])) != (energy, seed, histories, i)
        ):
            raise ValueError("reference configuration mismatch")
    out = [row[2:] for row in rows]
    if diagnostics:
        origin = [
            row for row in csv.reader(io.StringIO(p.stdout)) if row and row[0] == "SECONDARIES"
        ]
        for i, (r, extra) in enumerate(zip(out, origin, strict=True)):
            if int(extra[1]) != i or len(extra) != 2 + len(ORIGIN):
                raise ValueError("incomplete secondary tallies")
            r.extend(extra[2:])
    return out


def probes():
    from radcounter.core.models.radiation import DetectorSpec

    steps = np.array([80.0, 300.0, 510.0, 512.0, 600.0])
    energy = np.sort(np.r_[5, np.nextafter(steps, 0), steps, 3000])
    bands = np.eye(4)[np.searchsorted([80, 300, 600], energy, side="right")]
    bins = np.column_stack((bands, (energy >= 510) & (energy < 512)))
    return DetectorSpec("entry", np.arange(6), energy, bins * np.pi * PROBE**2, np.zeros(5))


def scene(material, depth):
    import trimesh

    from radcounter.core.radiation.embree_native import (
        EmbreeTransportBackend,
        RadiationTriangleMesh,
    )
    from radcounter.core.radiation.multiple_scatter import photon_materials

    volumes = []
    if depth:
        box = trimesh.creation.box(extents=(depth, 2, 2))
        box.apply_translation((0.5, 0, 0))
        volumes.append(RadiationTriangleMesh(box.vertices, box.faces, material))
    transport = EmbreeTransportBackend()
    transport.build_scene(volumes, photon_materials())
    return transport


def solver(transport, spec, energy, seed, histories, workers, local_bremsstrahlung=False):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    model = MultipleScatterModel(
        histories=histories,
        seed=seed,
        workers=workers,
        world_bounds_m=WORLD,
        probe_radius_m=PROBE,
        local_bremsstrahlung=local_bremsstrahlung,
    )
    now, proc = time.perf_counter(), time.process_time()
    primary, full = model.kernel(transport, np.zeros((1, 3)), XYZ, [energy], [1.0], spec)
    elapsed, cpu = time.perf_counter() - now, time.process_time() - proc
    scores = np.column_stack((primary[0, :, :4].sum(axis=1), full[0])) * 1e6
    return [
        [energy, seed, histories, j, *[f"{v:.12g}" for v in row], f"{elapsed:.8f}", f"{cpu:.8f}"]
        for j, row in enumerate(scores)
    ]


def axial_energy(binary, workers, directory):
    """Recover the <5 keV sub-bin on the same two sets of axial histories."""
    path = Path(__file__).with_name("lead_geometry.txt")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "histories", "station", "below5", "below80", "entries"])
    jobs = {}
    with ThreadPoolExecutor(workers) as pool:
        for name, batches, events in (
            ("geant4_weak", 12, 90_000_000),
            ("geant4_lead_fine", 6, 20_000_000),
        ):
            by_seed = {}
            with (directory / f"{name}.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["source"] == "slab":
                        by_seed.setdefault(int(row["seed"]), []).append(row)
            if len(by_seed) != batches:
                raise ValueError("incomplete axial reference")
            for seed, prior in sorted(by_seed.items()):
                f = pool.submit(reference, binary.resolve(), path, E[4], seed, events, True)
                jobs[f] = sorted(prior, key=lambda r: int(r["station"]))
        for job in as_completed(jobs):
            total = 0
            for row, prior in zip(job.result(), jobs[job], strict=True):
                result = dict(zip((*FIELDS, *ORIGIN), row, strict=True))
                for key in (
                    "seed",
                    "histories",
                    "station",
                    "uncollided",
                    "below80",
                    "from80",
                    "from300",
                    "from600",
                ):
                    if int(prior[key]) != int(result[key]):
                        raise ValueError(f"axial rerun differs in {key} at seed {result['seed']}")
                hits = sum(int(result[k]) for k in ("below80", "from80", "from300", "from600"))
                total += int(result["below5"])
                writer.writerow(
                    [result[k] for k in ("seed", "histories", "station", "below5", "below80")]
                    + [hits]
                )
            sys.stdout.flush()
            print("Completed", prior["seed"], "below 5 keV", total, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geant4", type=Path, help="compiled transfer_reference binary")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--histories", type=int)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--start-batch", type=int, default=0)
    parser.add_argument("--local-bremsstrahlung", action="store_true")
    parser.add_argument("--panel", choices=tuple(PANELS), default="full")
    parser.add_argument("--axial-check", type=Path, help="directory of the two Geant4 Pb tables")
    args = parser.parse_args()
    if args.axial_check:
        if not args.geant4 or args.workers < 1:
            parser.error("the axial spectrum check requires a Geant4 binary and positive workers")
        axial_energy(args.geant4, args.workers, args.axial_check)
        return
    if args.panel == "penetration":
        if args.histories is not None:
            parser.error("the penetration panel specifies histories by material and energy")
        args.histories = 524288
    if args.geant4 and args.local_bremsstrahlung:
        parser.error("the reference uses the full Geant4 electron model")
    diagnostics = bool(args.geant4)
    slabs = GAUGES if args.panel == "hardware" else SLABS
    if args.histories is None:
        args.histories = 1_500_000 if args.geant4 else 32768
    if min(args.histories, args.batches, args.workers) < 1 or args.start_batch < 0:
        parser.error("positive budgets and nonnegative start required")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["material", "thickness_m", *FIELDS, *(ORIGIN if diagnostics else ())])
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.workers) as pool:
        prepared, jobs = {}, {}
        if not args.geant4:
            spec = probes()
        for material, depth in slabs.items():
            if args.panel == "penetration" and material not in ("steel", "concrete"):
                continue
            if args.geant4:
                path = Path(tmp) / (material + ".txt")
                geometry(material, depth, path)
                prepared[material] = path
            else:
                prepared[material] = scene(material, depth)
        for b in range(args.start_batch, args.start_batch + args.batches):
            for i, (material, depth) in enumerate(slabs.items()):
                for j, energy in enumerate(E):
                    if args.panel == "penetration" and (material, energy) not in PENETRATION:
                        continue
                    if args.panel == "secondary" and j < 4:
                        continue
                    if args.panel == "hardware" and energy not in (E[4], E[5], E[6], E[-1]):
                        continue
                    seed = (
                        PANELS[args.panel]
                        + (31_000_043 if args.geant4 else 32_000_009)
                        + 30133 * b
                        + 109 * i
                        + j
                    )
                    if args.geant4:
                        budget = (
                            PENETRATION[material, energy]
                            if args.panel == "penetration"
                            else args.histories
                        )
                        future = pool.submit(
                            reference,
                            args.geant4.resolve(),
                            prepared[material],
                            energy,
                            seed,
                            budget,
                            diagnostics,
                        )
                        jobs[future] = (material, depth)
                    else:
                        values = solver(
                            prepared[material],
                            spec,
                            energy,
                            seed,
                            args.histories,
                            args.workers,
                            args.local_bremsstrahlung,
                        )
                        writer.writerows([[material, depth, *row] for row in values])
                        sys.stdout.flush()
        for f in as_completed(jobs):
            writer.writerows([[*jobs[f], *row] for row in f.result()])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
