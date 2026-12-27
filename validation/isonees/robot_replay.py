"""Rescore the two recorded states of each count-group run on the shared USD geometry.

No new actions, physical contacts, Poisson draws or policy decisions are generated.
The original primary model is a control for endpoint reconstruction. The two terms
of the scatter model use identical cross sections and separate live fractions.
"""

import argparse
import csv
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from paired_endpoints import ROOT, STORE, R, W, count_record

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORLD = ((-28, -16, -8), (28, 16, 8))


def export_inputs(destination):
    """Extract only the state data needed for remote calculation. No transport."""
    runs = []
    with (HERE / "paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["family"] != "physical":
                continue
            scenario, policy, seed = row["scenario"], row["policy"], int(row["seed"])
            key = f"{scenario}-{policy}-{seed:05d}"
            folder = ROOT / f"evaluation-physical-{policy}-s{seed}" / "executions" / key
            record = count_record(folder / "run.json")
            if not record["success"] or record["seed"] != seed:
                raise ValueError(f"unexpected run {key}")
            probes = record["fixed_evaluation"]["snapshots"]
            with np.load(folder / "runtime_workbench_activity.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["triangle_indices"], np.arange(994))
                final = f["activity_bq"]
            np.testing.assert_allclose(20e6 - final.sum(), float(row["transferred_MBq"]) * 1e6)
            for snap in (probes[0], probes[-1]):
                if runs:
                    np.testing.assert_array_equal(snap["positions_world_m"], runs[0]["xyz"])
            offset = record["disturbance_configuration"].get("hidden_point_source")
            extra = (
                np.zeros(4)
                if not offset
                else np.r_[offset["position_world_m"], offset["activity_bq"]]
            )
            pose = [4.8, 2.8, 0, 1, 0, 0, 0]
            for op in record["operations"]:
                motion = op["result"]["public_details"].get("motion_audit", {})
                if motion.get("object_path") == "/World/LeadShield":
                    pose = motion["final_position_m"] + motion["final_orientation_wxyz"]
            runs.append(
                dict(
                    key=key,
                    xyz=probes[0]["positions_world_m"],
                    extra=extra,
                    pose=pose,
                    final=final,
                    archived=[probes[i]["source_cps"] for i in (0, -1)],
                )
            )
    if len(runs) != 24 or len({r["key"] for r in runs}) != len(runs):
        raise ValueError("incomplete count-group archive")
    np.savez_compressed(destination, **{k: [r[k] for r in runs] for k in runs[0]})


def point(name, xyz, activity, isotope="Cs-137"):
    from radcounter.isaac.runtime.simulation import RuntimeSource

    return RuntimeSource(
        f"/World/{name}",
        isotope,
        "point",
        np.asarray([xyz]),
        np.array([activity]),
        np.array([-1]),
        name == "ExperimentalHiddenSource",
    )


def endpoint_scenes(inputs, model, workdir):
    """Yield the live USD scene at each unique initial state and each final state."""
    from pxr import Gf, Usd, UsdGeom
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        author_intervention_environment,
        create_decontamination_activity_map,
    )
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation, RuntimeConfiguration

    runtime = PROJECT / "configs/scenarios/vertical_slice.runtime.json"
    isotope = "Cs-137"
    if "isotope" in inputs:
        from pulse_thresholds import COUNTER_FIELDS, check_counter, cobalt_spectrum, trial_runtime

        spectrum = cobalt_spectrum()
        isotope = spectrum["isotope_id"]
        if not np.all(inputs["isotope"] == isotope) or not np.all(inputs["pulse_cut_keV"] == 100):
            raise ValueError("unexpected live emitter or instrument")
        expected = [[line["energy_keV"], line["yield_per_decay"]] for line in spectrum["lines"]]
        np.testing.assert_array_equal(
            inputs["source_lines"], np.tile(expected, (len(inputs["key"]), 1, 1))
        )
        payload = trial_runtime(json.loads(runtime.read_text()), 100, spectrum=spectrum)
        for j in range(len(inputs["key"])):
            recorded = {name: inputs["counter_" + name][j] for name in COUNTER_FIELDS}
            check_counter(recorded, payload["detectors"]["gamma-counter"])
        runtime = workdir / "runtime.json"
        runtime.write_text(json.dumps(payload, allow_nan=False))
    config = RuntimeConfiguration.from_json(runtime)
    if model is not None:
        config = replace(config, buildup_model=model)
    portable = "cargo" in inputs
    cfg = RealRobotAssetConfig(
        decon_workbench_center_m=(14.39, 0.80, 1.15),
        shield_initial_position_m=(4.8, 2.8, 0),
        lightweight_screen=portable,
        portable_cargo=portable,
    )
    # USD shares file-backed layers across live stages. Isolate each replay
    # even when a caller keeps an earlier stage for a paired comparison.
    source = PROJECT / "assets/environments/radcounter_vertical_slice.usda"
    # The activity loader resolves paths relative to a file-backed layer.
    # The caller supplies a temporary directory for these writable stages.
    with tempfile.NamedTemporaryFile(suffix=".usda", dir=workdir, delete=False) as layer:
        layer.write(source.read_bytes())
    stage = Usd.Stage.Open(layer.name)
    activity = create_decontamination_activity_map(workdir / "wall.npz")
    author_intervention_environment(
        stage,
        activity,
        PROJECT / "configs/decontamination/concrete_surface.synthetic.yaml",
        config=cfg,
    )
    if "isotope" in inputs:
        from scripts.run_gui_validation import _set_trial_isotope

        _set_trial_isotope(stage, config, isotope)
    sim = IsaacRadiationSimulation(stage, config)
    (wall,) = (s for s in sim.sources if s.prim_path == cfg.decon_surface_path)
    fixed = tuple(s for s in sim.sources if s is not wall)
    np.testing.assert_array_equal(wall.element_indices, np.arange(994))
    np.testing.assert_allclose(wall.total_activity_bq, 2e7)
    receiver = "/World/DisposalStorage/WipeReceiver" if portable else "/World/DisposalZone"
    waste_xyz = sim._world_position(stage.GetPrimAtPath(receiver))
    np.testing.assert_allclose(waste_xyz, [-4.6, 3.38, 0.1] if portable else STORE)
    positions = inputs["xyz"][0]
    if positions.shape != (18, 3):
        raise ValueError("expected 18 fixed stations")
    moving = [cfg.shield_path]
    if portable:
        moving.extend(["/World/HiddenContaminatedDrum", "/World/MovableObstacle"])
    bodies = [stage.GetPrimAtPath(p) for p in moving]
    rotations = [UsdGeom.Xformable(b).AddOrientOp(UsdGeom.XformOp.PrecisionDouble) for b in bodies]

    def set_sources(j, post):
        sources = [
            replace(s, positions_m=np.asarray([sim._world_position(bodies[1])]))
            if portable and s.prim_path == moving[1]
            else s
            for s in fixed
        ]
        extra = inputs["extra"][j]
        if extra[3]:
            sources.append(point("ExperimentalHiddenSource", extra[:3], extra[3], isotope))
        if post:
            residual = inputs["final"][j]
            collected = wall.total_activity_bq - residual.sum()
            if (
                residual.shape != wall.activity_bq.shape
                or (residual > wall.activity_bq + 1e-6).any()
            ):
                raise ValueError("invalid treatment outcome")
            before_treatment = str(inputs["key"][j]).startswith(("handling-01-", "handling-02-"))
            if before_treatment:
                np.testing.assert_allclose(residual, wall.activity_bq, atol=1e-8, rtol=0)
                sources.append(wall)
            else:
                if collected <= 0:
                    raise ValueError("missing transfer")
                sources += [
                    replace(wall, activity_bq=residual),
                    point("DecontaminationWaste", waste_xyz, collected, isotope),
                ]
        else:
            sources.append(wall)
        sim.sources = tuple(sources)

    def set_pose(j, prefix=""):
        poses = [inputs[prefix + "pose"][j]]
        if portable:
            poses.extend(inputs[prefix + "cargo"][j])
        for body, rotate, pose in zip(bodies, rotations, poses, strict=True):
            body.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3]))
            rotate.Set(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:])))
        sim.transport.synchronize_transforms()

    seen = set()
    for j, extra in enumerate(inputs["extra"]):
        identity = (tuple(extra), inputs["xyz"][j].tobytes())
        if "initial_pose" in inputs:
            identity += (tuple(inputs["initial_pose"][j]),)
        if portable:
            identity += (inputs["initial_cargo"][j].tobytes(),)
        if identity not in seen:
            seen.add(identity)
            if "initial_pose" in inputs:
                set_pose(j, "initial_")
            set_sources(j, False)
            yield j, False, sim
    # A common transport seed within each replicate reduces noise on differences.
    # Sorting by recorded pose permits exact kernel reuse between identical states.
    for j in sorted(range(len(inputs["key"])), key=lambda i: tuple(inputs["pose"][i])):
        set_pose(j)
        set_sources(j, True)
        yield j, True, sim


def evaluate(inputs, model, workdir, station_writer=None):
    initial = {}
    for j, post, sim in endpoint_scenes(inputs, model, workdir):
        snapshot = sim.fixed_response_snapshot(inputs["xyz"][j])
        # Recover the zero-collision-only counterfactual under its own dead time.
        tau = sim.configuration.detectors["gamma-counter"].dead_time_s
        direct, total = snapshot.primary_cps, snapshot.source_cps
        values = np.array([direct / (1 - tau * (total - direct)), total])
        extra = tuple(inputs["extra"][j])
        if not post:
            initial[extra] = values
            continue
        rates = np.stack((initial[extra], values), axis=1)
        for k, label in enumerate(("direct", "multiple_scatter")):
            if model is None and k:
                break
            pair = rates[k]
            if station_writer is not None and inputs["key"][j] == "nominal-count_feedback-00317":
                for index, (pre, end) in enumerate(pair.T):
                    station_writer.writerow(
                        [
                            label if model else "primary_only",
                            model.seed if model else 0,
                            index,
                            f"{pre:.10g}",
                            f"{end:.10g}",
                        ]
                    )
            delta = pair[1] - pair[0]
            crossing = -delta[R] / (delta[W] - delta[R]) if delta[R] * delta[W] < 0 else np.nan
            # For the shared nonparalyzable electronics, gross rate =
            # (live source component + incident background)/(1 + tau*background).
            background = sim.configuration.detectors["gamma-counter"].background_cps_per_bin.sum()
            gross = (pair + background) / (1 + tau * background)
            yield [
                inputs["key"][j],
                label if model else "primary_only",
                model.seed if model else 0,
                model.histories if model else 0,
                len(sim.transport.geometry_paths),
                *(
                    f"{x:.10g}"
                    for x in (
                        pair[0].mean(),
                        pair[1].mean(),
                        delta.mean(),
                        100 * delta.mean() / pair[0].mean(),
                        delta[R],
                        delta[W],
                        crossing,
                        gross[0, R],
                        gross[1, R],
                        gross[0, W],
                        gross[1, W],
                        np.abs(pair - inputs["archived"][j]).max(),
                    )
                ),
            ]


def time_nominal(inputs, writer, batches, workers):
    """Measure complete 18-probe solves on the two independent reference states."""
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel, _interaction_tables

    _interaction_tables()
    writer.writerow(
        [
            "requested",
            "seed",
            "state",
            "histories",
            "collisions",
            "station",
            "source_cps",
            "wall_s",
            "cpu_s",
        ]
    )
    with np.load(inputs, allow_pickle=False) as f, tempfile.TemporaryDirectory() as tmp:
        select = f["key"] == "nominal-count_feedback-00317"
        states = {k: f[k][select] for k in f}
        for b in range(batches):
            for n in (4096, 32768):
                model = MultipleScatterModel(
                    histories=n, workers=workers, seed=7_201_151 + 1009 * b, world_bounds_m=WORLD
                )
                for j, post, sim in endpoint_scenes(states, model, Path(tmp)):
                    model.clear()
                    before = model.statistics
                    start, cpu = time.perf_counter(), time.process_time()
                    result = sim.fixed_response_snapshot(states["xyz"][j])
                    elapsed = time.perf_counter() - start
                    processor = time.process_time() - cpu
                    counts = model.statistics
                    histories = counts["histories"] - before["histories"]
                    collisions = counts["collisions"] - before["collisions"]
                    for k, rate in enumerate(result.source_cps):
                        writer.writerow(
                            [
                                n,
                                model.seed,
                                "final" if post else "initial",
                                histories,
                                collisions,
                                k,
                                f"{rate:.10g}",
                                f"{elapsed:.8f}",
                                f"{processor:.8f}",
                            ]
                        )
                    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--export", type=Path)
    paths.add_argument("--inputs", type=Path)
    parser.add_argument("--stations", type=Path, help="also save the nominal 18-station rates")
    parser.add_argument("--timing", action="store_true", help="time cold nominal state solves")
    parser.add_argument("--histories", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batches", type=int, default=6)
    args = parser.parse_args()
    if args.export:
        export_inputs(args.export)
        return
    from contextlib import ExitStack

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.timing:
        time_nominal(args.inputs, writer, args.batches, args.workers)
        return
    writer.writerow(
        [
            "key",
            "model",
            "transport_seed",
            "requested",
            "geometries",
            "pre_cps",
            "post_cps",
            "delta_cps",
            "delta_pct",
            "R_cps",
            "W_cps",
            "crossing",
            "R0_gross_cps",
            "R1_gross_cps",
            "W0_gross_cps",
            "W1_gross_cps",
            "max_abs_vs_archive_cps",
        ]
    )
    with ExitStack() as resources:
        tmp = resources.enter_context(tempfile.TemporaryDirectory())
        station_writer = None
        if args.stations:
            station_writer = csv.writer(
                resources.enter_context(args.stations.open("w")), lineterminator="\n"
            )
            station_writer.writerow(["model", "transport_seed", "station", "pre_cps", "post_cps"])
        with np.load(args.inputs, allow_pickle=False) as f:
            states = dict(f)
        for b in range(-1, args.batches):
            model = (
                None
                if b == -1
                else MultipleScatterModel(
                    histories=args.histories,
                    workers=args.workers,
                    seed=7_201_151 + 1009 * b,
                    probe_radius_m=0.038,
                    world_bounds_m=WORLD,
                )
            )
            for result in evaluate(states, model, Path(tmp), station_writer):
                writer.writerow(result)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
