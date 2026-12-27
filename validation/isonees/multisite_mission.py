"""Paired physical executions. Run with Isaac Sim on the lab workstation.

One process owns a fresh physics scene for one branch. Only the measurement
routine can read source truth. The controller receives no radiation feedback.
"""

from __future__ import annotations

import argparse
import json
import traceback
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from facility_export import partition
from facility_mission import setup
from intervention_transport import save
from multisite_layout import (
    BRANCHES,
    DISTURBED_LANES,
    GAP,
    HISTORIES,
    OFFSET,
    PHASES,
    PILOT,
    SEEDS,
    WORLD,
    layout,
    rotation,
    transport_group,
)

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel


def make_simulation(stage, cfg_data, root_seed, histories):
    """Give each source its own native launch and detector scoring range."""
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    model = MultipleScatterModel(
        histories=histories, seed=root_seed, workers=2, world_bounds_m=WORLD, paired_aperture=True
    )

    class Sources(IsaacRadiationSimulation):
        def _linear_rates(self, source, activity_bq, locations):
            # Share geometry, never mutate the live simulation configuration.
            group = copy(self)
            group.configuration = self.configs[source.prim_path]
            yield from IsaacRadiationSimulation._linear_rates(group, source, activity_bq, locations)

    sim = Sources(stage, replace(cfg_data, buildup_model=model))
    paths = sorted(s.prim_path for s in sim.sources)
    sim.configs = {
        path: replace(sim.configuration, buildup_model=replace(model, seed=root_seed + 100_000 * j))
        for j, path in enumerate(paths)
    }
    if len(paths) > 10 or any(len(s.activity_bq) >= 100_000 for s in sim.sources):
        raise ValueError("source seed range exceeded")
    return sim


def carry_from_staging(execute, destination, final_yaw, note):
    """Turn inside a room before entering the next narrow passage.

    Each call recaptures the measured chassis, held object and obstacles.
    The controller certifies and monitors translation and the terminal pivot.
    No turn is inferred from a waypoint or accepted without the full sweep.
    """
    x, y = destination[:2]
    route = [
        ([(19.25, 7.88)], np.pi),
        ([(11.08, 7.96)], -np.pi / 2),
        ([(11.10, -0.83)], np.pi),
        ([(11.10, -1.5), (x, -1.50)], np.pi / 2),
        ([(x, y)], final_yaw),
    ]
    completed = []
    steps = 0
    for points, yaw in route:
        result = execute(points, yaw)
        note("loaded", points, yaw, result.success, result.message)
        steps += result.steps
        completed.extend(result.loaded_legs)
        if not result.success:
            break
    return replace(
        result,
        steps=steps,
        loaded_legs=tuple(completed),
        phases=tuple(leg.mode for leg in completed),
    )


def run(app, args, folder):
    from pxr import UsdGeom
    from radcounter.isaac.robot import ContactDrivenDecontaminator, RidgebackFrankaController
    from radcounter.isaac.robot.pad_exchange import ExchangeStation
    from radcounter.isaac.robot.real_robots import _world_pose

    site, branch = args.layout, args.branch
    started = perf_counter()
    center = np.asarray(site.wall)
    matrix = rotation(site.yaw)
    normal = matrix[:, 0]
    contacts, hit_ids, commands = [], [], []
    reports, placement = [], {}
    sweep = 0

    class Pad(ContactDrivenDecontaminator):
        def tick(self, dt_s, simulation_step):
            result = super().tick(dt_s, simulation_step)
            pos, quat = _world_pose(self.stage, self.tool_path)
            ids = result.dwell_qualified_triangle_indices + result.dwell_pending_triangle_indices
            contacts.append(
                [
                    world.current_time_step_index,
                    sweep,
                    *pos,
                    *quat,
                    result.pad_normal_force_n,
                    result.pad_total_force_n,
                    result.removed_activity_bq,
                    len(ids),
                ]
            )
            hit_ids.extend(ids)
            return result

    class Service(RidgebackFrankaController):
        def _navigate_loaded_route(self, route, placement_yaw_rad):
            if site.code != "F":
                return super()._navigate_loaded_route(route, placement_yaw_rad)
            return carry_from_staging(
                super()._navigate_loaded_route, route[-1], placement_yaw_rad, note
            )

        def execute_decontamination(self, decontaminator, hand_waypoints_m, **kw):
            # Express the ordinary six passes in the actual work-face frame.
            # A wrist calibration error acts only in the first two lanes
            # of the first sweep. PhysX still measures all loads and contacts.
            path = (np.asarray(hand_waypoints_m) - center) @ matrix.T + center
            commanded = path.copy()
            if branch == "contact" and sweep == 1:
                path[: 2 * DISTURBED_LANES] -= GAP * normal
            commands.append(np.stack([commanded, path]))
            half = np.deg2rad(site.yaw) / 2
            c, s = np.cos(half), np.sin(half)
            kw["orientation_wxyz"] = np.array([c, -s, c, s]) * np.sqrt(0.5)
            for key in ("approach_offset_m", "retreat_offset_m"):
                kw[key] = matrix @ kw[key]
            return super().execute_decontamination(decontaminator, tuple(path), **kw)

    station = ExchangeStation(site.receiver)
    cfg, stage, world, step, rover, patrol, pad, runtime = setup(
        app, args, folder, controller=Service, tool=Pad, exchange=station
    )
    group = transport_group(site.code, args.seed, args.pilot)
    root_seed = 50000000 + 10000000 * group
    budget = 4096 if args.pilot else HISTORIES
    sim = make_simulation(stage, runtime, root_seed, budget)
    paths = sorted(sim.configs)
    source_seeds = [sim.configs[k].buildup_model.seed for k in paths]
    print("SOURCES", dict(zip(paths, source_seeds, strict=True)), flush=True)
    count_seed = 817000 + group * 10 + BRANCHES.index(branch)
    rng = np.random.default_rng(count_seed)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(cfg.decon_surface_path))
    points = np.array(mesh.GetPointsAttr().Get(), float)
    triangles = points[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    unturned = (points - center) @ matrix + center
    bounds = np.stack([unturned.min(0), unturned.max(0)])
    held = [stage.GetPrimAtPath(path + "/RetainedActivity").GetAttribute("rad:source:activityBq")
            for path in station.pads]
    stored = [stage.GetPrimAtPath(path + "/StoredActivity").GetAttribute("rad:source:activityBq")
              for path in station.pads]

    def inventory():
        return [pad.activity_bq.sum(), sum(a.Get() for a in held), sum(a.Get() for a in stored)]

    screen_mass = stage.GetPrimAtPath(cfg.shield_path).GetAttribute("physics:mass").Get()
    events, poses, windows, ticks, shots = [], [], [], [], []
    monitor = site.xyz
    start_time = int(world.current_time_step_index)
    balance = 0.0
    view = None
    if getattr(args, "movie", None):
        from four_room_view import FourRoomView

        view = FourRoomView(cfg, stage, world, rover, args.movie, args.seed)

    recorder = None
    if args.record_scene:
        from examples.pad_exchange.visuals import Recorder

        recorder = Recorder(
            args.record_scene, stage, world, pad, f"{site.code}_{args.seed}_{branch}"
        )

    def note(event, *values):
        if recorder:
            recorder.mark(event)
        row = [event, int(world.current_time_step_index), *values]
        events.append(row)
        print("MISSION", row, flush=True)

    station.notify = note
    if args.gui:
        from service_view import service_view
        paint_gui = service_view(stage, world, cfg, site, station)

    def record(final=False):
        nonlocal balance
        tick = int(world.current_time_step_index)
        amounts = inventory()
        if not np.isfinite(amounts).all() or min(amounts) < 0:
            raise ValueError("invalid inventory")
        balance = max(balance, abs(sum(amounts) - 20e6))
        if args.gui:
            paint_gui(tick, events[-1][0] if events else "start", final)
        if recorder:
            recorder.sample()
        if balance > 1e-4:
            raise ValueError("unbalanced transfer")
        sample = tick % 6 == 0 and (not poses or poses[-1][0] != tick)
        paint = view is not None and (final or (tick - start_time) % 2 == 0)
        if sample or paint:
            p, q = _world_pose(stage, cfg.shield_path)
            row = [
                tick,
                *_world_pose(stage, cfg.detector_path)[0],
                *rover.base_pose(),
                *p,
                *q,
                *_world_pose(stage, pad.pad_source_path)[0],
                *amounts,
            ]
            if sample:
                poses.append(row)
            if paint:
                event = events[-1][0] if events else "start"
                view.capture(row, windows, "done" if final else event)

    def snapshot(name, snap):
        # Rebuild geometry and all caches at the same tick. The Geant4 file
        # gets only source coordinates, activities, material poses and probes.
        cold = make_simulation(stage, runtime, root_seed, budget)
        check = cold.fixed_response_snapshot(monitor)
        rows = {s.prim_path: s for s in cold.sources}
        wall = rows[cfg.decon_surface_path]
        np.testing.assert_allclose(wall.positions_m, triangles.mean(1), atol=1e-6, rtol=0)
        np.testing.assert_allclose(wall.activity_bq, pad.activity_bq, atol=1e-6, rtol=0)
        for a in held + stored:
            path = str(a.GetPrim().GetPath())
            np.testing.assert_allclose(
                rows[path].positions_m[0], _world_pose(stage, path)[0], atol=1e-6, rtol=0
            )
            np.testing.assert_allclose(rows[path].total_activity_bq, a.Get(), atol=1e-6, rtol=0)
        if set(rows) != set(paths):
            raise ValueError("source set changed during exchange")
        geom = ["world " + " ".join(map(str, WORLD[1]))]
        for key, data in partition(stage, cold.transport._geometry.values()):
            geom.append(key + " " + " ".join(format(v, ".16g") for v in data))
        geom.extend("probe " + " ".join(map(str, p)) for p in monitor)
        sources = np.vstack([np.c_[rows[k].positions_m, rows[k].activity_bq] for k in paths])
        # Fold measured and proportional maps with the *same* response.
        # The first stream is the live one, the rest quantify Monte Carlo
        # sensitivity without replaying physics or changing an observation.
        streams = 2 if args.pilot else 8
        contributions = np.empty((streams, len(paths) + 1, len(monitor)))
        for stream in range(streams):
            for j, key in enumerate(paths):
                src = rows[key]
                model = cold.configs[key].buildup_model
                if stream:
                    model = replace(model, seed=model.seed + 1_000_000 * stream, cache_mib=0)
                _, kernel = model.kernel(
                    cold.transport,
                    src.positions_m,
                    monitor,
                    [661.657],
                    [0.851],
                    runtime.detectors["gamma-counter"],
                    runtime.minimum_distance_m,
                )
                response = kernel.sum(-1)
                contributions[stream, j] = src.activity_bq @ response
                if key == cfg.decon_surface_path:
                    contributions[stream, -1] = (
                        pad.initial_activity_bq @ response * wall.total_activity_bq / 20e6
                    )
        u = contributions[0, :-1].sum(0) + 2
        np.testing.assert_allclose(u / (1 + 1e-6 * u), check.total_cps, atol=1e-8, rtol=1e-10)
        p, q = _world_pose(stage, cfg.shield_path)
        shots.append(
            dict(
                cartridges=np.stack(
                    [np.concatenate(_world_pose(stage, path)) for path in station.pads]
                ),
                lid_travel=station.lid(),
                geometry="\n".join(geom) + "\n",
                sources=sources,
                sizes=[len(rows[k].activity_bq) for k in paths],
                plate=np.r_[p, q],
                components=contributions,
                residual=wall.activity_bq.copy(),
                exposure=pad.exposure.copy(),
                live=snap.total_cps[1:],
                fresh=check.total_cps,
                stamp=world.current_time_step_index,
                station=_world_pose(stage, cfg.detector_path)[0],
            )
        )
        print(
            "STATE",
            name,
            "cold difference",
            abs(check.total_cps - snap.total_cps[1:]).max(),
            "plate",
            p.tolist(),
            "inventory",
            inventory(),
            flush=True,
        )

    def survey(name):
        note(name)
        rates = []
        for j in range(21):
            if j:
                for _ in range(60):
                    step.step()
            pad.flush()
            sim.synchronize()
            mobile = _world_pose(stage, cfg.detector_path)[0]
            snap = sim.fixed_response_snapshot(np.vstack([mobile, monitor]))
            if j == 10:
                snapshot(name, snap)
            # The primary component in the snapshot shares the full live
            # fraction. Undo it and apply separate electronics to direct only.
            raw = snap.primary_cps / (1 - snap.total_cps * 1e-6) + 2
            direct = raw / (1 + raw * 1e-6)
            rates.append(snap.total_cps.copy())
            ticks.append(
                [
                    world.current_time_step_index,
                    *mobile,
                    *snap.total_cps,
                    *direct,
                    *_world_pose(stage, pad.pad_source_path)[0],
                    *np.concatenate(_world_pose(stage, cfg.shield_path)),
                ]
            )
        expectation = np.sum(rates, axis=0) - 0.5 * (rates[0] + rates[-1])
        windows.append(
            dict(
                stage=name, counts=rng.poisson(expectation).tolist(), expected=expectation.tolist()
            )
        )

    def drive(route, *, reverse=False, allow_redock=True):
        for i, (x, y, yaw) in enumerate(route):
            motion = rover.navigate_to(
                (x, y),
                yaw,
                keep_heading=reverse,
                tolerance_m=0.025 if i == len(route) - 1 and yaw is not None else 0.075,
            )
            note("base", x, y, motion.success, rover.base_pose().tolist(), motion.message)
            if not motion.success:
                pose = rover.base_pose()
                if (not allow_redock or reverse or yaw is None or i != len(route)-1
                        or "stalled" not in motion.message
                        or np.linalg.norm(pose[:2]-[x,y])>.06 or abs(pose[2]-yaw)>.12):
                    return False
                # One wheel-driven retry for a small terminal stick-slip error.
                # Keep both tolerances and the failed attempt in the trace.
                note("redock")
                back = (x-.18*np.cos(yaw),y-.18*np.sin(yaw),yaw)
                return drive([back],reverse=True) and drive([(x,y,yaw)],reverse=True)
        return True

    def patrol_to(points):
        for goal in points:
            motion = patrol.navigate_to(goal)
            note("survey", goal, motion.success, list(motion.final_position_m))
            if not motion.success:
                return False
        return True

    wx, wy, _ = site.receiver
    sx, sy, _ = site.rack
    gx, gy, _ = site.target
    heading = np.deg2rad(site.yaw)

    def dock():
        approach, stop = [(*(center - d * normal)[:2], heading) for d in (1.46, 0.75)]
        if drive([approach, stop], allow_redock=False):
            return True
        # A small wheel stall can leave the chassis at the position limit
        # with an out-of-tolerance heading. Keep both limits and retry once
        # from an axial stand-off. Do not credit a failed navigation call.
        pose = rover.base_pose()
        if np.linalg.norm(pose[:2] - stop[:2]) > 0.06 or abs(pose[2] - heading) > 0.12:
            return False
        note("redock")
        back = (*(center - 1.13 * normal)[:2], heading)
        return drive([back], reverse=True) and drive([stop], reverse=True)

    def wipe_and_store(second):
        nonlocal sweep
        sweep += 1
        note("wipe", sweep)
        report = rover.execute_surface_decontamination(
            pad, 1.5, raster_bounds_world_m=bounds, reverse_raster=True
        )
        reports.append(asdict(report))
        note(
            "withdraw",
            report.success,
            report.coverage_fraction,
            report.removed_activity_bq,
            report.failure_reason,
            report.mean_loaded_pad_force_n,
        )
        if not second:
            survey("held")
        if not report.success:
            return "contact"
        if not drive([(*(center - 1.52 * normal)[:2], heading)], reverse=True):
            return "backoff"
        if not rover.stow_arm().success:
            return "loaded stow"
        if site.code in ("A", "F"):
            route = [
                (12.05, -1.45, None),
                (9.9, -1.50, None),
                (5.45, -1.50, None),
                (3.2, -1.50, None),
            ]
        elif site.code == "B":
            route = [(-10.52, -0.25, None)]
        else:
            route = [(-10.65, 0.25, None), (-14.4, 0.35, None), (-14.4, 2.95, None)]
        if second:
            route += [(wx - 0.74, wy - 1.40, 0.0), (wx - 0.74, wy, 0.0)]
        else:
            route += [(wx - 1.68, wy - 1.85, None), (wx - 1.68, wy, 0.0), (wx - 0.74, wy, 0.0)]
        if not drive(route):
            return "carry"
        try:
            received = station.store()
        except (ValueError,RuntimeError) as error:
            note("gate", str(error))
            return "transfer"
        note("deposit", received)
        survey("final" if second else "stored")
        return None

    def mission():
        note("start", site.code, args.seed, branch, screen_mass)
        station.grip()
        if not rover.stow_arm().success:
            return "stow"
        survey_route, park, approach = {
            "A": (
                [(12.12, -0.85), (12.60, 0.75)],
                [(11.15, 2.34)],
                [(6.55, -1.50, None), (10.25, -1.50, None), (12.0, -0.62, 0.0)],
            ),
            "F": (
                [(12.12, -0.85), (12.60, 0.75), (11.20, 2.25), (11.20, 6.20), (9.87, 5.95)],
                [],
                [(6.55, -1.50, None), (10.25, -1.50, None), (12.0, -0.62, 0.0)],
            ),
            "B": (
                [(-16.4, 7.10), (-16.3, 3.8), (-15.7, 0.35), (-10.40, 0.25)],
                [(-13.2, 0.2), (-17.3, -2.40)],
                [(-16.35, -5.0, None), (-14.3, -1.25, None), (-10.6, -1.1, heading)],
            ),
            "C": (
                [(-12.2, 0.15), (-10.1, 0.35)],
                [(-12.65, -0.2), (-11.0, -2.9)],
                [(-16.35, -2.0, None), (-14.3, -1.25, None), (-10.6, -1.1, 0.0)],
            ),
        }[site.code]
        if not patrol_to(survey_route):
            return "survey"
        survey("initial")
        if not patrol_to(park):
            return "clear"
        if not drive(approach) or not dock():
            return "docking"
        failure = wipe_and_store(False)
        if failure:
            return failure
        if not rover.stow_arm().success:
            return "empty stow"
        if site.code == "F":
            # The survey robot stays by the pipe rack for all five windows.
            # Fetch the actual frame from the fourth room. The narrow doors
            # and turns remain subject to the normal loaded sweep checks.
            staging = [
                (1.0, -0.75, None),
                (3.2, -1.50, None),
                (6.5, -1.5, None),
                (11.20, -1.50, None),
                (11.2, 2.7, None),
                (11.2, 7.95, None),
                (15.6, 7.95, None),
                (18.7, 7.95, 0.0),
            ]
        elif site.code=="A":
            # Complete the turn beside the rack. Enter along the handle axis
            # so the lightweight panel is not used to straighten the wrist.
            staging = [(wx-1.70,wy+1.05,None), (sx-1.80, sy-1.35,None),
                       (sx-1.80,sy,0.)]
        else:
            staging = [(wx - 1.7, wy + 1.05, None), (sx - 0.95, sy - 1.35, None)]
        if not drive(staging):
            return "staging"
        note("pickup", sx, sy)

        def slip():
            # The grasp is still closed. Move the wrist laterally with IK
            # and let the usual settling and withdrawal checks run unchanged.
            move = rover.move_hand(
                rover.end_effector_position() + [0, OFFSET, 0], tolerance_m=0.012
            )
            placement["offset_reached"] = bool(move.success)
            note("wrist offset", move.success, move.position_error_m)

        placed = rover.execute_pick_and_place(
            cfg.shield_path,
            (sx - 0.96, sy, 0),
            (gx - 0.96, gy, 0),
            pickup_base_yaw_rad=0.0,
            placement_base_yaw_rad=0.0,
            target_root_position_m=site.target,
            before_release=slip if branch == "release" else None,
        )
        for field in (
            "success",
            "grasp_distance_m",
            "target_position_m",
            "release_position_m",
            "release_orientation_wxyz",
            "final_position_m",
            "final_orientation_wxyz",
            "placement_error_m",
            "payload_held",
        ):
            placement[field] = getattr(placed, field)
        placement["grip"] = rover.last_grip
        placement["settlement"] = rover.last_settlement
        placement["loaded_legs"] = [asdict(leg) for leg in placed.loaded_legs]
        note("place", placed.success, placed.placement_error_m, placed.message)
        if not placed.success:
            return "shield"
        survey("shield")
        if branch == "release" and not placement.get("offset_reached"):
            return "wrist offset"
        x, y, a = rover.base_pose()
        if not drive([(x - 1.04 * np.cos(a), y - 1.04 * np.sin(a), a)], reverse=True):
            return "retreat"
        if not rover.stow_arm().success:
            return "stow after release"
        staging = [(wx - 3.78, wy - 2.42, None)] if site.code in ("A", "F") else []
        if not drive([*staging, (wx - .74, wy - 1.40, 0.), (wx - .74, wy, 0.)]):
            return "spare approach"
        try:
            station.load_clean()
        except (ValueError,RuntimeError) as error:
            note("spare", str(error))
            return "spare pickup"
        if not rover.stow_arm().success:
            return "spare stow"
        note("return")
        if site.code in ("A", "F"):
            route = [(1.6,-1.48,0.),(5.1, -1.5, None), *approach]
        elif site.code == "B":
            route = [(wx - .74, .20, 0.), (-10.6, -1.1, heading)]
        else:
            route = [(-14.4, 3.45, None),(-14.4, 0.32, None),(-10.6, -1.1, 0)]
        if not drive(route) or not dock():
            return "return"
        return wipe_and_store(True) or "complete"

    step.before_step = record
    record()
    try:
        outcome = mission()
        if outcome != "complete":
            survey("stopped")
        record(final=True)
    finally:
        step.before_step = None
        recording = view.finish() if view else {}
    p = np.asarray(poses)
    if not np.isfinite(p).all() or not np.all(np.diff(p[:, 0]) == 6):
        raise ValueError("incomplete pose log")
    if outcome == "complete" and tuple(w["stage"] for w in windows) != PHASES:
        raise ValueError("unexpected completed stage order")

    def distance(first):
        return float(np.linalg.norm(np.diff(p[:, first : first + 2], axis=0), axis=1).sum())

    info = dict(
        layout=asdict(site),
        seed=args.seed,
        branch=branch,
        outcome=outcome,
        rays=args.rays,
        gap=GAP,
        disturbed_lanes=DISTURBED_LANES,
        offset=OFFSET,
        mass=screen_mass,
        monitors=site.monitors,
        histories=budget,
        count_seed=count_seed,
        reports=reports,
        placement=placement,
        deposits=station.events,
        exchange="two-bay",
        paths=paths,
        seeds=source_seeds,
        events=events,
        windows=windows,
        max_balance_bq=balance,
        minimum_dwell=pad.minimum_tool_dwell_s,
        mobile_m=distance(1),
        carrier_m=distance(4),
        duration=(world.current_time_step_index - start_time) / 60,
        elapsed=perf_counter() - started,
        kappa=pad.treatment_model.dry_contact.rate_constant_s_inv,
    )
    save(
        args.output,
        info=json.dumps(info, default=lambda a: a.item(), allow_nan=False),
        poses=p,
        probes=monitor,
        readings=np.asarray(ticks),
        contacts=np.asarray(contacts),
        commands=np.asarray(commands),
        hits=np.asarray(hit_ids, dtype=np.int32),
        triangles=triangles,
        efficiency=pad.truth_efficiency,
        initial=pad.initial_activity_bq,
        **{key: np.array([x[key] for x in shots]) for key in shots[0]},
        **recording,
    )
    if recorder:
        recorder.mark(outcome)
        recorder.save()
    print("END", outcome, info["mobile_m"], info["carrier_m"], info["elapsed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=list(SEEDS))
    p.add_argument("seed", type=int)
    p.add_argument("branch", choices=BRANCHES)
    p.add_argument("output", type=Path)
    p.add_argument("--record-scene", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--gui", action="store_true", help="Draw the live multi-site mission on the Isaac viewport"
    )
    p.add_argument("--asset-root", required=True)
    p.add_argument(
        "--movie", type=Path, help="Capture the four-room baseline on an isolated X11 display"
    )
    args = p.parse_args()
    if args.record_scene and args.movie:
        p.error("record the unchanged scene separately from wheel instrumentation")
    if args.record_scene and not args.gui:
        p.error("--record-scene requires --gui to capture the displayed camera")
    args.wheel_reports = bool(args.movie)
    args.benchmark = True
    if args.movie:
        if args.site != "F" or args.branch != "nominal" or args.pilot:
            p.error("the instrumented view follows the A-remote nominal mission")
        if args.movie.exists() or args.movie.suffix != ".mp4":
            p.error("choose an unused .mp4 path")
        args.movie.parent.mkdir(exist_ok=True, parents=True)
    args.layout = layout(args.site, args.pilot)
    args.rays = 17
    if args.seed not in ((PILOT,) if args.pilot else SEEDS[args.site]):
        p.error("commissioning and evaluation seeds are disjoint")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)

    from isaacsim import SimulationApp

    with TemporaryDirectory() as td:
        app = SimulationApp(
            dict(
                headless=not (args.wheel_reports or args.gui),
                disable_viewport_updates=not (args.wheel_reports or args.gui),
                **(
                    dict(width=1280, height=720, window_width=1904, window_height=1160)
                    if args.movie
                    else {}
                ),
                limit_cpu_threads=4,
                enable_crashreporter=False,
                extra_args=[
                    "--/app/audio/enabled=false",
                    *(
                        [
                            "--/app/window/dpiScaleOverride=1.0",
                            "--/app/renderer/skipWhileMinimized=false",
                            "--/app/hydraEngine/waitIdle=true",
                            "--/app/updateOrder/checkForHydraRenderComplete=1000",
                        ]
                        if args.movie
                        else []
                    ),
                    "--/log/file=" + str(Path(td) / "kit.log"),
                ],
            )
        )
        try:
            run(app, args, Path(td))
        except Exception:
            traceback.print_exc()
            raise
        finally:
            app.close()


if __name__ == "__main__":
    main()
