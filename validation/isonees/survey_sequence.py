"""Two local detector scans after the four recorded surveys of seed 317.

Re-evaluate saved scenes on a horizontal grid. This is offline transport,
not a second execution of the controller. Output F in cps (source part after
dead time) and keep the actual GUI observations separate.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from robot_replay import HERE, PROJECT, endpoint_scenes

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

VIDEO = PROJECT / "artifacts/isonees2027/scattering/fit_scatter.json"
BASE = "nominal-count_feedback-00317"
STAGES = ("initial", "first_wipe", "shield", "second_wipe")
# Left crop contains W and P, right crop R. Same height and spatial scale.
EXTENTS = np.array([[-5.9, 1.3, -0.9, 3.9], [9.6, 14.4, -1.4, 3.4]])
PITCH = 0.05
HEIGHT = 0.80


def record(archive, key):
    with np.load(HERE / archive, allow_pickle=False) as x:
        (i,) = np.flatnonzero(x["key"] == key)
        return {name: x[name][i] for name in x.files}


def inputs_for_run(run):
    first = record("placement_states.npz", "scatter_fit/" + BASE)
    last = record("live_states.npz", BASE)
    for k in ("xyz", "initial_pose", "pose", "extra"):
        np.testing.assert_allclose(first[k], last[k], rtol=0, atol=1e-7)
    ops = run["operations"]
    if not (run["success"] and run["seed"] == 317 and run["photon"]["mode"] == "multiple_scatter"):
        raise ValueError("expected the completed nominal scattering run")
    if [o["type"] for o in ops] != ["decontaminate", "place_shield", "decontaminate"]:
        raise ValueError("unexpected action sequence")
    moved = ops[1]["motion"]
    np.testing.assert_allclose(
        last["pose"], moved["final_position_m"] + moved["final_orientation_wxyz"], atol=1e-7
    )
    removed = np.cumsum([ops[i]["motion"]["removed_activity_bq"] for i in (0, 2)])
    np.testing.assert_allclose(
        [first["final"].sum(), last["final"].sum()], 20e6 - removed, rtol=0, atol=1e-5
    )
    archived = np.asarray(run["count_policy"]["source_cps"])
    np.testing.assert_allclose(first["online"], archived[[0, 2]], rtol=0, atol=1e-7)
    np.testing.assert_allclose(last["archived"], archived[[0, 3]], rtol=0, atol=1e-7)
    return dict(
        key=STAGES[1:],
        xyz=np.stack([last["xyz"]] * 3),
        extra=np.stack([last["extra"]] * 3),
        initial_pose=np.stack([last["initial_pose"]] * 3),
        pose=np.stack([first["first_pose"], first["pose"], last["pose"]]),
        final=np.stack([first["final"], first["final"], last["final"]]),
    )


def locations():
    panels = []
    for lo, hi, bottom, top in EXTENTS:
        x, y = np.meshgrid(
            np.arange(lo + PITCH / 2, hi, PITCH), np.arange(bottom + PITCH / 2, top, PITCH)
        )
        panels.append(np.stack((x, y, np.full_like(x, HEIGHT)), axis=-1))
    return np.concatenate(panels, axis=1)


def air_mask(sim, xyz, radius):
    # All tagged objects meeting these two cuts are cuboids. Test the
    # distance to the box in its own frame, including the actual plate yaw.
    free = np.ones(len(xyz), dtype=bool)
    for obj in sim.transport._geometry.values():
        lo, hi = obj.world_bounds
        hit = ((xyz >= lo - radius) & (xyz <= hi + radius)).all(axis=1)
        if not hit.any():
            continue
        if sim.stage.GetPrimAtPath(obj.prim_path).GetTypeName() != "Cube":
            raise ValueError(f"unexpected solid in survey window: {obj.prim_path}")
        rotation = obj.world_transform[:3, :3]
        scale = np.linalg.norm(rotation, axis=0)
        local = (xyz[hit] - obj.world_transform[:3, 3]) @ (rotation / scale)
        solid = obj.local_vertices * scale
        nearest = np.clip(local, solid.min(0), solid.max(0))
        free[hit] &= np.linalg.norm(local - nearest, axis=1) > radius
    return free


def main(output, workers):
    run = json.loads(VIDEO.read_text())
    states = inputs_for_run(run)
    grid = locations()
    xyz = grid.reshape(-1, 3)
    recorded = np.array(run["count_policy"]["source_cps"])
    check = np.empty_like(recorded)
    model = MultipleScatterModel(
        workers=workers, histories=run["photon"]["histories"], seed=run["photon"]["seed"]
    )
    rates = np.full((4, len(xyz)), np.nan)
    with tempfile.TemporaryDirectory() as work:
        for index, post, sim in endpoint_scenes(states, model, Path(work)):
            i = index + 1 if post else 0
            check[i] = sim.fixed_response_snapshot(states["xyz"][index]).source_cps
            error = np.max(np.abs(check[i] - recorded[i]))
            print(STAGES[i], "largest difference at 18 original sites, cps", error, flush=True)
            free = air_mask(sim, xyz, model.probe_radius_m)
            rows = np.flatnonzero(free)
            for j in range(0, len(rows), 192):
                batch = rows[j : j + 192]
                rates[i, batch] = sim.fixed_response_snapshot(xyz[batch]).source_cps
            if not np.isfinite(rates[i, free]).all() or (rates[i, free] < 0).any():
                raise ValueError("invalid detector response")
            print(STAGES[i], len(rows), "clear points", flush=True)
    temp = output.with_suffix(".part.npz")
    np.savez_compressed(
        temp,
        stages=STAGES,
        seed=run["seed"],
        transport_seed=model.seed,
        histories=model.histories,
        extents_m=EXTENTS,
        z_m=HEIGHT,
        pitch_m=PITCH,
        source_cps=rates.reshape(4, *grid.shape[:2]),
        stations_m=states["xyz"][0],
        recorded_cps=recorded,
        replay_cps=check,
    )
    temp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    main(args.output, args.workers)
