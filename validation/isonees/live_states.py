"""Export the endpoints of fresh, completed trials to the independent solver.

Use --collect on the simulation host before discarding continuous telemetry.
Unsuccessful trials remain in the live results. Only a finished treatment has
the paired final state needed for this transport comparison.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from facility_export import export, state_indices
from robot_replay import endpoint_scenes
from scipy.spatial.transform import Rotation

PHASES = ("initial", "final")


def rigid_pose(values):
    transform = np.asarray(values)
    rotation = transform[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-8)
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return np.r_[transform[:3, 3], xyzw[3], xyzw[:3]]


def equipment(snapshot):
    poses = snapshot["payload_poses"]
    receiver = rigid_pose(poses["/World/DisposalStorage/WipeReceiver"])
    np.testing.assert_allclose(receiver[:3], [-4.6, 3.38, 0.1], atol=1e-7)
    return np.stack(
        [
            rigid_pose(poses["/World/" + name])
            for name in ("LeadShield", "HiddenContaminatedDrum", "MovableObstacle")
        ]
    )


def extract(folder, row, *, first_pass=False, run=None):
    case = row["case"]
    if run is None:
        run = json.loads((folder / "run.json").read_bytes())
    if not (
        run["success"]
        and run["photon_transport"] == row["mode"]
        and run["seed"] == row["seed"]
        and run["policy"] == row["policy"]
        and run["policy_comparison"]["work_time_capped"] is False
    ):
        raise ValueError(f"invalid live endpoint identity for {case}")
    snapshots = run["fixed_evaluation"]["snapshots"]
    np.testing.assert_array_equal(row["xyz_m"], snapshots[0]["positions_world_m"])
    np.testing.assert_array_equal(row["source_cps"], [s["source_cps"] for s in snapshots])
    frames = run["time_resolved_acquisition"]["execution_telemetry"]
    extra_fields = {}
    settings = row.get("settings", {})
    if "fixture_seed" in settings and settings["fixture_seed"] != run["fixture_seed"]:
        raise ValueError("unexpected removal-field seed")
    if "feedback_fit" in settings:
        expected = "uncollided" if settings["feedback_fit"] == "direct" else None
        if run["photon_buildup"].get("public_transport") != expected:
            raise ValueError("paired fit used a different response")
        first_time = snapshots[1]["timestamp_sim_s"]
        terminal = min(frames, key=lambda frame: abs(first_time - frame["timestamp_sim_s"]))
        if abs(first_time - terminal["timestamp_sim_s"]) > 1 / 60 + 1e-6:
            raise ValueError("no post-wipe pose")
        extra_fields["first_pose"] = rigid_pose(terminal["poses_world"]["/World/LeadShield"])
        extra_fields["first_counter"] = rigid_pose(
            terminal["poses_world"]["/World/MeasurementRobot/chassis_link/Detector"]
        )
    if "fixture_seed" in settings or "feedback_fit" in settings:
        extra_fields["after_first"] = np.asarray(snapshots[1]["surface_activity_bq"])
    spectrum = row.get("settings", {}).get("source_spectrum")
    if run.get("source_spectrum") != spectrum:
        raise ValueError("the recorded emitter spectrum does not match the live run")
    if spectrum:
        from pulse_thresholds import COUNTER_FIELDS, cobalt_spectrum

        if spectrum != cobalt_spectrum() or row["pulse_cut_keV"] != 100:
            raise ValueError("unexpected photon lines or pulse cut")
        extra_fields["isotope"] = spectrum["isotope_id"]
        extra_fields["source_lines"] = [
            [line["energy_keV"], line["yield_per_decay"]] for line in spectrum["lines"]
        ]
        extra_fields["pulse_cut_keV"] = row["pulse_cut_keV"]
        for name in COUNTER_FIELDS:
            extra_fields["counter_" + name] = run["trial_counter"][name]
    if first_pass:
        # Earlier engines did not embed the inventory. The first fixed-order
        # case has its live sidecar saved between the first two actions.
        if "surface_activity_bq" in snapshots[1]:
            remaining = np.asarray(snapshots[1]["surface_activity_bq"])
        else:
            with np.load(folder / "after_first.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["triangle_indices"], np.arange(994))
                remaining = f["activity_bq"]
        first = row["decisions"][0]
        if first["action"] != "decontaminate" or remaining.shape != (994,):
            raise ValueError("expected the common first treatment")
        np.testing.assert_allclose(20e6 - remaining.sum(), first["removed_bq"], rtol=0, atol=1e-5)
        if row["decisions"][1]["action"] != "place_shield":
            raise ValueError("expected a placement with unchanged inventory")
        phases = [("first-", 1), ("placed-", 2)]
    else:
        with np.load(folder / "runtime_workbench_activity.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["triangle_indices"], np.arange(994))
            remaining = f["activity_bq"]
            extra_fields["exposure"] = f["cumulative_treatment_exposure"]
        final = run["decontamination_inventory"]["final"]
        np.testing.assert_allclose(
            [remaining.sum(), 20e6 - remaining.sum()],
            [final["surface_activity_bq"], final["waste_activity_bq"]],
            atol=1e-5,
            rtol=0,
        )
        phases = [("", -1)]
    hidden = run["disturbance_configuration"].get("hidden_point_source")
    if hidden and spectrum and hidden["isotope_id"] != spectrum["isotope_id"]:
        raise ValueError("additional source uses a different isotope")
    extra = np.r_[hidden["position_world_m"], hidden["activity_bq"]] if hidden else np.zeros(4)
    for prefix, last in phases:
        frame = frames[-1]
        if first_pass:
            at = snapshots[last]["timestamp_sim_s"]
            frame = min(frames, key=lambda r: abs(r["timestamp_sim_s"] - at))
            if abs(frame["timestamp_sim_s"] - at) > 1 / 60 + 1e-6:
                raise ValueError("no plate pose at the decision point")
        if row.get("portable"):
            if run["mobile_screen"]["type"] != "framed_sheet":
                raise ValueError("expected the framed lead sheet")

            initial, placed = equipment(snapshots[0]), equipment(snapshots[last])
            extra_fields.update(initial_cargo=initial[1:], cargo=placed[1:])
            initial_plate, plate = initial[0], placed[0]
        else:
            initial_plate = rigid_pose(frames[0]["poses_world"]["/World/LeadShield"])
            plate = rigid_pose(frame["poses_world"]["/World/LeadShield"])
        yield dict(
            key=prefix + case,
            xyz=row["xyz_m"],
            extra=extra,
            initial_pose=initial_plate,
            pose=plate,
            final=remaining,
            archived=np.asarray(row["source_cps"])[[0, last]],
            **extra_fields,
        )


def handling(movie, output):
    """Extract six material changes from the eight-operation GUI test."""
    run = json.loads(movie.read_bytes())
    if not (
        run["success"]
        and run["mode"] == "visible_production_gui_commands"
        and run["photon_buildup"]["mode"] == "multiple_scatter"
        and run["mobile_screen"]["type"] == "framed_sheet"
    ):
        raise ValueError("expected a successful portable, scattered GUI run")
    snapshots = run["handling_evaluation"]
    first = snapshots[0]
    material = [r for r in run["operations"] if r["action"]["action_type"] != "measure"]
    if len(material) != 6 or first["phase"] != "initial":
        raise ValueError("incomplete equipment sequence")
    initial = equipment(first)
    states = []
    for j, (snapshot, op) in enumerate(zip(snapshots[1:], material, strict=True), 1):
        if snapshot["phase"] != op["action"]["action_id"]:
            raise ValueError("unexpected operation order")
        poses = equipment(snapshot)
        inventory = op["evaluation_inventory"]
        carrier = inventory["/World/HiddenContaminatedDrum"]
        np.testing.assert_allclose(poses[1, :3], carrier["point_xyz_m"], atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            sum(s["bq"] for s in inventory.values()), 70e6, rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(carrier["bq"], 50e6)
        np.testing.assert_array_equal(first["positions_world_m"], snapshot["positions_world_m"])
        remaining = np.asarray(snapshot["surface_activity_bq"])
        np.testing.assert_allclose(
            remaining.sum(), inventory["/World/DeconWorkSurface"]["bq"], atol=1e-5, rtol=0
        )
        states.append(
            dict(
                key=f"handling-{j:02d}-{snapshot['phase']}",
                xyz=first["positions_world_m"],
                extra=np.zeros(4),
                initial_pose=initial[0],
                pose=poses[0],
                initial_cargo=initial[1:],
                cargo=poses[1:],
                final=remaining,
                archived=[first["source_cps"], snapshot["source_cps"]],
                sim_time_s=[first["timestamp_sim_s"], snapshot["timestamp_sim_s"]],
            )
        )
    part = output.with_suffix(".partial.npz")
    np.savez_compressed(part, **{k: [s[k] for s in states] for k in states[0]})
    os.replace(part, output)


def collect(work, output, *, first_pass=False):
    rows = json.loads((work / "multiple_scatter.json").read_bytes())
    if any(r["mode"] != "multiple_scatter" for r in rows):
        raise ValueError("expected live scattered-count trials")
    complete = [r for r in rows if r["success"]]
    if first_pass:
        # Both policies have the same first action. Use one per seed and
        # scenario, then check agreement against the feedback runs separately.
        complete = [r for r in complete if r["policy"] == "open_loop"]
    previous = {}
    if output.is_file():
        with np.load(output, allow_pickle=False) as old:
            previous = dict(old)
    prefixes = [("first-", 1), ("placed-", 2)] if first_pass else [("", -1)]
    first, remainder = divmod(len(previous.get("key", [])), len(prefixes))
    if remainder:
        raise ValueError("incomplete state pair")
    if first:
        np.testing.assert_array_equal(
            previous["key"], [p + r["case"] for r in complete[:first] for p, _ in prefixes]
        )
        np.testing.assert_array_equal(
            previous["archived"],
            [np.asarray(r["source_cps"])[[0, n]] for r in complete[:first] for _, n in prefixes],
        )
    new = [
        entry
        for row in complete[first:]
        for entry in extract(work / "multiple_scatter" / row["case"], row, first_pass=first_pass)
    ]
    if new:
        extra = {k: np.array([entry[k] for entry in new]) for k in new[0]}
        if first:
            if extra.keys() != previous.keys():
                raise ValueError("different detector or equipment across trials")
            extra = {k: np.concatenate([previous[k], v]) for k, v in extra.items()}
        part = output.with_suffix(".partial.npz")
        np.savez_compressed(part, **extra)
        os.replace(part, output)
    print(f"{len(complete)} completed of {len(rows)} attempts, {len(new)} new")


def native_world(sim):
    _, bounds = sim.transport.photon_scene()[0].scatter_state
    return np.array(bounds) + np.array([[-5.0], [5.0]])


def prepare(archive, destination, *, first_new=0, reconstruct=None):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    with np.load(archive, allow_pickle=False) as saved:
        data = dict(saved)
    groups = state_indices(data)
    if reconstruct and "archived" not in data:
        raise ValueError("reconstruction requires archived detector rates")
    checks = {}
    model = MultipleScatterModel(histories=4096, seed=96487)
    with tempfile.TemporaryDirectory() as tmp:
        for j, post, sim in endpoint_scenes(data, model, Path(tmp)):
            phase = PHASES[post]
            if j < first_new or j != groups[phase][j]:
                continue
            path = destination / f"{j:02d}" if destination else None
            world = native_world(sim)
            # Refresh the small geometry inputs together from the actual
            # stage even on resume. Only new states need another online solve.
            known = path and all((path / f"{phase}.{ext}").is_file() for ext in ("txt", "tsv"))
            if not known and "archived" in data:
                snap = sim.fixed_response_snapshot(data["xyz"][j])
                rates = np.asarray(snap.source_cps)
                diff = rates - data["archived"][j, int(post)]
                if reconstruct:
                    if diff.shape != (18,) or not np.isfinite(diff).all():
                        raise ValueError("expected 18 finite rate differences")
                    checks[int(post), j] = [
                        reconstruct,
                        phase,
                        data["key"][j],
                        np.max(abs(diff)),
                        *world.ravel(),
                    ]
                    continue
                print(
                    phase,
                    j,
                    "max abs (cps)",
                    np.max(abs(diff)),
                    "bounds",
                    world.tolist(),
                    flush=True,
                )
            export(path, phase, sim, data["xyz"][j], extra_bq=data["extra"][j, 3], world=world)
    if reconstruct:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "experiment",
                "phase",
                "first_case",
                "largest_abs_difference_cps",
                "xmin_m",
                "ymin_m",
                "zmin_m",
                "xmax_m",
                "ymax_m",
                "zmax_m",
            ]
        )
        writer.writerows(checks[key] for key in sorted(checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--collect", type=Path, help="live_trials work folder")
    sources.add_argument("--handling", type=Path, help="portable GUI result.json")
    sources.add_argument(
        "--reconstruct",
        metavar="PANEL",
        help="recompute archived rates and print the per-state differences as CSV",
    )
    parser.add_argument("--geometry", type=Path, help="Geant4 scene destination")
    parser.add_argument(
        "--first-pass",
        action="store_true",
        help="collect both sides of the fixed policy's placement",
    )
    args = parser.parse_args()
    if args.reconstruct is not None:
        if args.geometry or not args.reconstruct.strip():
            parser.error("supply a panel name and omit --geometry for reconstruction")
        prepare(args.archive, None, reconstruct=args.reconstruct)
        return
    if args.handling:
        handling(args.handling, args.archive)
    if args.collect:
        collect(args.collect, args.archive, first_pass=args.first_pass)
    if args.geometry:
        prepare(args.archive, args.geometry)


if __name__ == "__main__":
    main()
