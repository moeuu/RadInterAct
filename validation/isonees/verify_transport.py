"""Fresh unit responses for the ISONEES verification on the four-room geometry.

Only emission coordinates, material volumes and detector locations enter the
runs. No post-wipe activities, pad exposures or scores enter either solver.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from intervention_layouts import PLANNED, edge_probes, probes, receiver
from intervention_transport import geometry_text, native, reference, save, scene

BASE = Path(__file__).resolve().parent
G4_HISTORY = (2048, 2**21, 2**20)
G4_SEEDS = 26302171 + np.arange(8)[:, None] * 1801 + np.arange(3) * 419
RI_SEEDS = 45213037 + np.arange(30) * 2003
BUDGET = 32768
PLATES = {"plan": 0.0, "y20_a0": 0.20}


def geometry(plate=None):
    # Use the actual active triangle order, including disconnected drops and holes.
    with np.load(BASE / "extension/dock_transfer/left_1103.npz") as tr:
        wall = tr["triangles"].mean(axis=1)
    with np.load(BASE / "intervention/basis" / f"{plate or 'rooms'}.npz") as raw:
        text, xyz = str(raw["geometry"]), raw["xyz"]
        aux = raw["site_xyz"][-2:]
        pose = raw["pose"] if plate else None
    if plate:
        expected = np.array(PLANNED)
        expected[1] += PLATES[plate]
        np.testing.assert_allclose(pose, expected, atol=1e-12)
        np.testing.assert_array_equal(xyz, edge_probes())
        # Preserve P and the five facility monitors, then add the two wall
        # ranges and the rest of the shield transect. No duplicate monitors.
        xyz = np.vstack((probes("rooms"), xyz[6:]))
        lines = [s for s in text.splitlines() if not s.startswith("probe ")]
        lines.extend("probe " + " ".join(map(str, p)) for p in xyz)
        text = "\n".join(lines) + "\n"
    else:
        np.testing.assert_array_equal(xyz, probes("rooms"))
    np.testing.assert_allclose(aux, [receiver("rooms"), [2.4, 0, 0.55]], atol=1e-6)
    if wall.shape != (3976, 3) or not np.isfinite(wall).all():
        raise ValueError("unexpected exposed wall")
    return text, xyz, (wall, aux[:1], aux[1:]), pose


def geant4(out, binary, jobs, plate=None):
    text, xyz, sites, _ = geometry(plate)
    seeds = G4_SEEDS + {None: 0, "plan": 1000000, "y20_a0": 2000000}[plate]
    names = ("wall", "receiver", "drum")
    result = [[None] * 3 for _ in G4_SEEDS]
    start = monotonic()
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
        folder = Path(tmp)
        geo = folder / "scene.txt"
        geo.write_text(text)
        for name, points in zip(names, sites, strict=True):
            np.savetxt(folder / f"{name}.tsv", np.c_[points, np.ones(len(points))], fmt="%.17g")
        pending = {
            pool.submit(
                reference,
                binary,
                folder,
                names[j],
                sites[j],
                geo,
                int(seeds[i, j]),
                G4_HISTORY[j],
                probes_n=len(xyz),
            ): (i, j)
            for j in range(3)
            for i in range(len(G4_SEEDS))
        }
        for future in as_completed(pending):
            i, j = pending[future]
            result[i][j] = future.result()
            print(f"Geant4 {i + 1}: {names[j]} at {monotonic() - start:.1f} s", flush=True)
    columns = np.stack([np.concatenate(batch, axis=0) for batch in result])
    save(
        out / "geant4.npz",
        seeds=seeds,
        histories=G4_HISTORY,
        xyz=xyz,
        sites=np.vstack(sites),
        geometry=text,
        conditional=columns[..., :3].sum(-1),
        analog=columns[..., 3],
        direct=columns[..., 0],
    )


def radinteract(out, jobs, plate=None):
    text, xyz, sites, pose = geometry(plate)
    # Native launch and scoring use seed + site or seed + block. Reserve
    # distinct ranges for each source group and replicate in the crossed study.
    # Only matching groups at the two plate positions use the same random draws.
    seeds = (
        100000000 + 100000 * np.arange(30)[:, None] + 10000 * np.arange(3)
        if plate
        else np.repeat(RI_SEEDS[:, None], 3, axis=1)
    )
    direct, full = None, []
    start = monotonic()
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp), pose) as (sim, _, drum):
        if geometry_text(sim, xyz) != text:
            raise ValueError("material or detector geometry mismatch")
        np.testing.assert_array_equal(drum.positions_m, sites[-1])
        for i, group_seeds in enumerate(seeds):
            response = np.concatenate(
                [
                    native(sim, xyz, group, int(seed), BUDGET, jobs)
                    for group, seed in zip(sites, group_seeds, strict=True)
                ]
            )
            if direct is None:
                direct = response[..., 0]
            np.testing.assert_array_equal(response[..., 0], direct)
            if not np.isfinite(response).all() or np.any(response[..., 1] < direct):
                raise ValueError("invalid scattered contribution")
            full.append(response[..., 1])
            if (i + 1) % 5 == 0:
                print(f"RadInterAct {i + 1} streams in {monotonic() - start:.1f} s", flush=True)
    save(
        out / "radinteract.npz",
        seeds=seeds if plate else RI_SEEDS,
        histories=BUDGET,
        xyz=xyz,
        sites=np.vstack(sites),
        geometry=text,
        full=full,
        direct=direct,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--geant4", type=Path, help="last_flight.cpp (30 probes with --plate, else 18)"
    )
    parser.add_argument("--plate", choices=PLATES, help="installed pose for the crossed study")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.plate:
        args.out = args.out / args.plate
    args.out.mkdir(exist_ok=True, parents=True)
    if args.geant4:
        geant4(args.out, args.geant4.resolve(), args.jobs, args.plate)
    else:
        radinteract(args.out, args.jobs, args.plate)
