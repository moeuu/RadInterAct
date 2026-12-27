"""Finite retained source and self-shielding on measured pad deliveries.

The metal and wet-pad solids are a declared sensitivity model, not a
measurement of robot composition. Both photon solvers see the same boxes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_summary import basis, gross, read
from intervention_transport import native, reference, save, scene
from scipy.spatial.transform import Rotation
from scipy.stats import t

from radcounter.core.radiation.multiple_scatter import photon_materials

MON = [4, 2, 0]
MODELS = {
    "point": (0, 0),
    "uniform": (0, 1),
    "trace": (0, 2),
    "point_body": (1, 0),
    "uniform_body": (1, 1),
    "trace_body": (1, 2),
}
SEEDS = (317, 421, 557)


def frames(track):
    pose = track["body_poses"]
    rot = (
        Rotation.from_quat(pose.reshape(-1, 7)[:, [4, 5, 6, 3]])
        .as_matrix()
        .reshape(*pose.shape[:2], 3, 3)
    )
    return pose[:, :, :3], rot


def solids(x, u):
    """Interior material approximations at the actual link poses."""

    def link(key, material, k, offset, half):
        return key, material, x[k] + u[k] @ offset, np.array(half), u[k]

    yield link("Base", "steel", 0, [0, 0, 0.13], [0.385, 0.27, 0.007])
    yield link("Deck", "steel", 0, [0, 0, 0.242], [0.35, 0.24, 0.006])
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 9)):
        z = x[b] - x[a]
        length = np.linalg.norm(z)
        z = z / length
        e = np.eye(3)[np.argmin(abs(z))]
        v = np.cross(e, z)
        v /= np.linalg.norm(v)
        yield (
            f"Arm{a}",
            "aluminum",
            (x[b] + x[a]) / 2,
            np.array([0.026, 0.026, 0.31 * length]),
            np.stack([v, np.cross(z, v), z], axis=1),
        )
    yield link("Gripper", "aluminum", 9, [0, 0, 0.036], [0.037, 0.032, 0.026])
    yield link("Backing", "aluminum", 10, [0, 0, -0.033], [0.085, 0.065, 0.002])
    yield link("Pad", "water", 10, [0, 0, -0.011], [0.095, 0.075, 0.004])


def moving_scene(sim, parts):
    from pxr import Sdf, UsdGeom
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    stage = sim.stage
    transforms = {}
    table = photon_materials()
    materials = dict(sim.configuration.materials)
    for name, mat, _, _, _ in parts:
        spec = table.get(mat)
        materials[mat] = (spec.energies_keV, spec.linear_attenuation_m_inv)
        cube = UsdGeom.Cube.Define(stage, "/World/RecordedHardware/" + name)
        cube.CreateSizeAttr(2.0)
        transforms[name] = UsdGeom.Xformable(cube).MakeMatrixXform()
        for prop, value in [("id", mat), ("mode", "solid")]:
            cube.GetPrim().CreateAttribute("rad:material:" + prop, Sdf.ValueTypeNames.String).Set(
                value
            )
    set_parts(transforms, parts)
    hardware = IsaacRadiationSimulation(stage, replace(sim.configuration, materials=materials))
    if len(hardware.transport.geometry_paths) != len(sim.transport.geometry_paths) + len(parts):
        raise ValueError("a hardware volume is missing from photon transport")
    return hardware, transforms


def set_parts(transforms, parts):
    from pxr import Gf

    for name, _, x, h, a in parts:
        mat = np.eye(4)
        mat[:3, :3] = a * h[None, :]
        mat[:3, 3] = x
        transforms[name].Set(Gf.Matrix4d(mat.T.tolist()))


def geometry(base, parts, xyz):
    text = base.split("probe ")[0]
    for _, mat, x, h, a in parts:
        for center in xyz:
            dist = np.linalg.norm(np.maximum(np.abs((center - x) @ a) - h, 0))
            if dist < 0.038:
                raise ValueError("detector intersects a moving solid")
        text += f"oriented_{mat} " + " ".join(map(str, np.r_[x, h, a.T.ravel()])) + "\n"
    return text + "".join("probe " + " ".join(map(str, p)) + "\n" for p in xyz)


def delivery(trace, side=5):
    x, u = frames(trace)
    c = trace["clock"]
    pos = c[:, 1:4]
    np.testing.assert_allclose(x[:, -1] - 0.02 * u[:, -1, :, 2], pos, atol=1e-7)
    origin, tri, amount = trace["transfers"].T
    tick = origin.astype(int) - int(c[0, 0])
    if tick.min() < 0 or tick.max() >= len(c) or np.any(amount <= 0):
        raise ValueError("invalid transfers")
    i = tri.astype(int)
    # Assign the activity leaving each visible triangle to the nearest
    # pad cell in its contact frame. The same mass also leaves that face.
    offset = trace["centroids"][i] - pos[tick]
    uv = np.einsum("bi,bij->bj", offset, u[tick, -1, :, :2])
    dim = np.array([0.19, 0.15])
    bins = ((uv / dim + 0.5) * side).astype(int).clip(0, side - 1)
    patch = side * bins[:, 0] + bins[:, 1]
    out = np.zeros((len(c), side**2))
    np.add.at(out, (tick, patch), amount)
    out = np.cumsum(out, 0)
    out[c[:, 6] > 0] = 0
    np.testing.assert_allclose(out.sum(1), c[:, 5], atol=1e-5)
    wall = np.zeros((len(c), len(trace["initial"])))
    np.add.at(wall, (tick, i), amount)
    wall = trace["initial"] - np.cumsum(wall, 0)
    np.testing.assert_allclose(wall.sum(1), c[:, 4], atol=1e-4)
    np.testing.assert_allclose(wall[-1], trace["remaining"], atol=1e-6)
    np.testing.assert_allclose(c[:, 4:7].sum(1), 20e6, atol=1e-4)
    ab = ((np.indices((side, side)).reshape(2, -1).T + 0.5) / side - 0.5) * dim
    pad = pos[:, None, :] + np.einsum("kij,nj->kni", u[:, -1, :, :2], ab)
    return x, u, c, wall, out, pad


def activity(wall, patch, c, i):
    # Tabulate distinct models, keeping the sum and the receiver fixed.
    total = c[i, 5]
    w = np.r_[wall[i], c[i, 6], 50e6]
    uniform = np.full(patch.shape[1], total / patch.shape[1])
    return np.stack([np.r_[w, total, 0 * uniform], np.r_[w, 0.0, uniform], np.r_[w, 0.0, patch[i]]])


def knots(c, station):
    # At most 1 s intervals, 0.2 s near the pass. Split at release.
    near = np.linalg.norm(c[:, 1:4] - station, axis=1) < 0.65
    release = np.flatnonzero(c[:, 6] > 0)[0]
    a = np.arange(len(c))
    fine = (a % 6 == 0) | (a == release - 1) | (a == release) | (a == len(c) - 1)
    check = (
        (a % 60 == 0)
        | ((a % 12 == 0) & near)
        | (a == release - 1)
        | (a == release)
        | (a == len(c) - 1)
    )
    return a[fine], a[check]


def score_one(binary, geo, origins, activity, seed):
    # Share photon columns across alternative activity weights. Replicate
    # intense compact sources to avoid treating a 50 MBq drum like one face.
    repeat = np.r_[np.ones(len(origins) - 28, dtype=int), 128, 128, 128, np.full(25, 8)]
    index = np.repeat(np.arange(len(origins)), repeat)
    with TemporaryDirectory() as work:
        folder = Path(work)
        txt = folder / "source.tsv"
        np.savetxt(txt, np.c_[origins[index], np.ones(len(index))], fmt="%.16g")
        path = folder / "room.txt"
        path.write_text(geo)
        response = reference(binary, folder, "source", origins[index], path, seed, 128, probes_n=3)
        columns = (
            np.add.reduceat(response[:, :, :3].sum(2), np.r_[0, repeat.cumsum()[:-1]], axis=0)
            / repeat[:, None]
        )
        return gross(activity @ columns)


def run(folder, mode, jobs, binary):
    seed = SEEDS[0]
    raw = basis("near")
    trace = read(folder / "carry" / f"near_{seed}.npz")
    x, u, c, wall, patch, pad = delivery(trace)
    np.testing.assert_allclose(trace["centroids"], raw["site_xyz"][:-2], atol=1e-7)
    probes = raw["xyz"][MON]
    fine, check = knots(c, probes[1])
    if mode == "diagnose":
        check = np.unique(
            [0, len(c) // 4, np.argmin(np.linalg.norm(c[:, 1:4] - probes[1], axis=1)), len(c) - 1]
        )
        fine = check
    for i in fine:
        geometry("", list(solids(x[i], u[i])), probes)
    print(
        "Delivery",
        seed,
        "samples",
        len(fine),
        len(check),
        "closest",
        np.linalg.norm(pad - probes[1], axis=-1).min(),
        flush=True,
    )
    # Poses must coincide before sharing a response across efficiency draws.
    all_transfers = [(wall, patch, c)]
    for s in SEEDS[1:]:
        other = read(folder / "carry" / f"near_{s}.npz")
        np.testing.assert_array_equal(trace["body_poses"], other["body_poses"])
        np.testing.assert_array_equal(c[:, :4], other["clock"][:, :4])
        _, _, c2, wall2, patch2, _ = delivery(other)
        all_transfers.append((wall2, patch2, c2))

    def inventories_at(i):
        return np.stack([activity(a, b, d, i) for a, b, d in all_transfers])

    if mode != "reference":
        predictions = []
        with TemporaryDirectory() as td, scene("near", Path(td)) as (sim, _, _):
            # Keep the original scene exclusively for the moving emissive points.
            groups = [raw["site_xyz"][:-2], raw["site_xyz"][-2:-1], raw["site_xyz"][-1:]]
            fixed = np.vstack(
                [
                    native(sim, probes, g, 3218101, budget, 2)[:, :, 1]
                    for g, budget in zip(groups, (16384, 4096, 4096), strict=True)
                ]
            )
            for i in fine:
                a = inventories_at(i)
                dyn = np.vstack((c[i, 1:4], pad[i]))
                rates = native(sim, probes, dyn, 3218101 + int(i), 26 * 1024, 2)[:, :, 1]
                predictions.append(gross(a @ np.vstack([fixed, rates])))
            hardware, transforms = moving_scene(sim, list(solids(x[0], u[0])))
            covered = []
            for j, i in enumerate(fine):
                parts = list(solids(x[i], u[i]))
                set_parts(transforms, parts)
                hardware.transport.synchronize_transforms()
                if j % 100 == 0:
                    print("moving", seed, j, flush=True)
                origins = np.vstack((raw["site_xyz"], c[i, 1:4], pad[i]))
                # Material transforms are read back by the photon backend.
                if j == 0 or j % 100 == 0:
                    for name, _, center, half, axes in parts:
                        matrix = hardware.transport._geometry[
                            "/World/RecordedHardware/" + name
                        ].world_transform
                        np.testing.assert_allclose(matrix[:3, 3], center, atol=1e-7)
                        np.testing.assert_allclose(matrix[:3, :3], axes * half[None, :], atol=1e-7)
                groups = [origins[:-28], origins[-28:-27], origins[-27:-26], origins[-26:]]
                rates = np.vstack(
                    [
                        native(
                            hardware,
                            probes,
                            group,
                            3218101 + (int(i) if len(group) == 26 else 0),
                            h,
                            2,
                        )[:, :, 1]
                        for group, h in zip(groups, (16384, 4096, 4096, 26 * 1024), strict=True)
                    ]
                )
                covered.append(gross(inventories_at(i) @ rates))
        pred = np.stack([predictions, covered], axis=1)
        if mode == "native":
            for k, s in enumerate(SEEDS):
                save(folder / f"pad_{s}.npz", tick=fine, rates=pred[:, :, k], seed=s, xyz=probes)
            return
        print("native W", pred[:, :, 0, :, 1], flush=True)
    batches = 1 if mode == "diagnose" else 6
    stems = (
        np.arange(2 * len(check) * batches).reshape(len(check), 2, batches) * 263
        + 182040981
        + 10091 * seed
    )
    scores = np.full((len(check), 2, batches, len(SEEDS), 3, 3), np.nan)
    checkpoint = folder / ".pad_work.npz"
    if mode == "reference" and checkpoint.is_file():
        a = read(checkpoint)
        np.testing.assert_array_equal(a["seeds"], stems)
        np.testing.assert_array_equal(a["tick"], check)
        scores = a["scores"]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {}
        for j, i in enumerate(check):
            orig = np.vstack((raw["site_xyz"], c[i, 1:4], pad[i]))
            for marker, parts in enumerate(([], list(solids(x[i], u[i])))):
                geo = geometry(str(raw["geometry"]), parts, probes)
                for b in range(batches):
                    if np.all(np.isfinite(scores[j, marker, b])):
                        continue
                    task = pool.submit(
                        score_one,
                        binary,
                        geo,
                        orig,
                        inventories_at(i),
                        int(stems[j, marker, b]),
                    )
                    futures[task] = (j, marker, b)
        for n, task in enumerate(as_completed(futures)):
            idx = futures[task]
            try:
                scores[idx] = task.result()
            except Exception as exc:
                for later in futures:
                    later.cancel()
                raise RuntimeError(
                    f"delivery {seed}, tick {check[idx[0]]}, body/batch {idx[1:]}"
                ) from exc
            if mode == "reference" and n % 20 == 0:
                save(checkpoint, tick=check, seeds=stems, scores=scores)
            if n % 50 == 0:
                print("scored", n + 1, len(futures), flush=True)
    if not np.all(np.isfinite(scores)):
        raise ValueError("incomplete shape study")
    if mode == "diagnose":
        print("G4 W", scores[:, :, 0, 0, :, 1], flush=True)
    else:
        for k, s in enumerate(SEEDS):
            save(
                folder / f"pad_g4_{s}.npz",
                tick=check,
                rates=scores[:, :, :, k],
                seeds=stems,
                seed=s,
                xyz=probes,
            )
        checkpoint.unlink(missing_ok=True)


def summary(folder):
    rows = []
    contrasts = []
    for seed in SEEDS:
        a = read(folder / f"pad_{seed}.npz")
        b = read(folder / f"pad_g4_{seed}.npz")
        ix = np.searchsorted(a["tick"], b["tick"])
        np.testing.assert_array_equal(a["tick"][ix], b["tick"])
        np.testing.assert_array_equal(a["xyz"], b["xyz"])
        totals = {}
        for name, (body, k) in MODELS.items():
            n = a["rates"][:, body, k]
            ref = b["rates"][:, body, :, k]
            g = np.trapezoid(ref, b["tick"] / 60, axis=0)
            fast = np.trapezoid(n, a["tick"] / 60, axis=0)
            sample = np.trapezoid(n[ix], b["tick"] / 60, axis=0)
            totals[name] = (sample, g)
            for j, station in enumerate(("R", "W", "P")):
                rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        station=station,
                        native=fast[j],
                        same_clock=sample[j],
                        reference=g[:, j].mean(),
                        half95=t.ppf(0.975, 5) * g[:, j].std(ddof=1) / np.sqrt(6),
                        peak_cps=n[:, j].max(),
                        peak_s=a["tick"][n[:, j].argmax()] / 60,
                        quadrature_error_pct=100 * (sample[j] / fast[j] - 1),
                        error_pct=100 * (sample[j] / g[:, j].mean() - 1),
                    )
                )
        # Contrast within each source-bank draw before summarizing across
        # streams. Hardware and open geometry use independent shower seeds.
        for left, right in [
            ("point", "uniform"),
            ("uniform", "uniform_body"),
            ("uniform_body", "trace_body"),
            ("point", "trace_body"),
            ("point", "point_body"),
            ("trace", "trace_body"),
        ]:
            a1, g1 = totals[left]
            a2, g2 = totals[right]
            for j, station in enumerate(("R", "W", "P")):
                shift = (g2 - g1)[:, j]
                contrasts.append(
                    dict(
                        seed=seed,
                        station=station,
                        baseline=left,
                        variant=right,
                        native_difference=a2[j] - a1[j],
                        reference_difference=shift.mean(),
                        reference_half95=t.ppf(0.975, 5) * shift.std(ddof=1) / np.sqrt(6),
                        reference_percent=100 * shift.mean() / g1[:, j].mean(),
                    )
                )
    pd.DataFrame(contrasts).to_csv(folder / "pad_contrasts.csv", index=False, float_format="%.10g")
    df = pd.DataFrame(rows)
    df.to_csv(folder / "pad_models.csv", index=False, float_format="%.10g")
    print(df.groupby(["station", "model"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=["native", "reference", "diagnose", "summary"])
    p.add_argument("--binary", type=Path, help="Geant4 scorer built with RADINTERACT_PROBES=3")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.mode == "summary":
        summary(args.folder)
    else:
        run(args.folder, args.mode, args.jobs, args.binary)
