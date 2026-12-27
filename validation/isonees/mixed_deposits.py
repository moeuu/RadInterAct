"""Two independently treatable deposits, two waste locations and an unlisted source.

The public candidate list contains both tagged work surfaces and receivers.
Only detector observations enter the choice of the next work surface.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from radcounter.core.estimation.dead_time import (
    DeadTimePoissonEstimator,
    DeadTimePoissonInverseProblem,
)
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

ROOT = Path(__file__).resolve().parents[2]
WALLS = ("/World/DeconWorkSurface", "/World/CobaltSurface")
WASTE = ("/World/WasteCaesium", "/World/WasteCobalt")
LOCATIONS = (0.8, -0.8)
NUCLIDES = ("Cs-137", "Co-60")
# Source inventories and unlisted emitters are used only by the scene and
# the retrospective scorer, never by the ranking functions below.
CASES = {
    "pair": (14.0, 6.0, None),
    "reverse": (6.0, 14.0, None),
    "stray_cs": (9.0, 11.0, ("Cs-137", 12.17, 0.61, 1.15, 4.0)),
    "stray_co": (11.0, 9.0, ("Co-60", 11.93, -0.61, 0.95, 4.0)),
}
# Two probes by the receiver openings and eight around the work areas.
# Last four positions are held out of every fit.
XYZ = np.array(
    [
        (-3.35, 1.75, 0.6),
        (-3.35, 3.45, 0.7),
        (13.42, -1.35, 0.9),
        (13.52, -0.55, 1.33),
        (13.45, 0.48, 0.99),
        (13.53, 1.31, 1.26),
        (12.21, -1.48, 1.18),
        (11.38, -0.42, 0.79),
        (11.37, 0.57, 1.25),
        (12.46, 1.62, 1.12),
        (13.18, -0.27, 0.99),
        (12.95, 0.84, 1.46),
        (-3.16, 2.67, 0.96),
        (11.03, 1.48, 0.80),
    ]
)
GRID = np.array(
    [(x, y, 1.0) for x in (11.2, 11.8, 12.4, 13.0, 13.6) for y in (-1.6, -0.8, 0.0, 0.8, 1.6)]
)
FIT = 10


def setup(stage, folder, case):
    from pxr import Gf, Sdf, UsdGeom
    from radcounter.isaac.robot.real_robots import (
        author_wall_contamination,
        create_decontamination_activity_map,
    )

    from radcounter.core.surface_decontamination import irregular_deposition_field

    stage.RemovePrim(WALLS[0])
    for i, site in enumerate(WALLS):
        field = irregular_deposition_field(rng=np.random.default_rng(3841 + i)).reshape(28, 48)
        dest = create_decontamination_activity_map(
            folder / f"wall{i}.npz", total_activity_bq=1e6 * CASES[case][i], deposition_field=field
        )
        author_wall_contamination(
            stage,
            site,
            (14.39, LOCATIONS[i], 1.15),
            dest,
            ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
            deposition_field=field,
        )
        surface = stage.GetPrimAtPath(site)
        surface.GetAttribute("rad:source:isotopeId").Set(NUCLIDES[i])
        surface.SetDisplayName(f"{NUCLIDES[i]} deposit")
        anchor = UsdGeom.Xform.Define(stage, f"/World/DisposalStorage/Slot{i}")
        anchor.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.58 + 1.16 * i, 0.18))
    stage.GetPrimAtPath("/World/HiddenContaminatedDrum").GetAttribute("rad:source:enabled").Set(
        False
    )
    hidden = CASES[case][2]
    if hidden:
        name, x, y, z, mbq = hidden
        marker = UsdGeom.Xform.Define(stage, "/World/UnlistedPoint")
        marker.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        for attr, typ, value in [
            ("role", "String", "source"),
            ("source:type", "String", "point"),
            ("source:isotopeId", "String", name),
            ("source:hiddenFromEstimator", "Bool", True),
            ("source:enabled", "Bool", True),
            ("source:activityBq", "Double", mbq * 1e6),
        ]:
            marker.GetPrim().CreateAttribute("rad:" + attr, getattr(Sdf.ValueTypeNames, typ)).Set(
                value
            )


def fit(obs, columns, retries=None):
    """All counters see one dead time after summing isotope lines and sources."""
    n = obs.shape[0]
    rates = columns.sum(2)
    estimator = DeadTimePoissonEstimator()

    def solve(x):
        problem = DeadTimePoissonInverseProblem(
            obs.sum(1), x, np.full(n, 2.0), np.full(n, 20.0), np.full(n, 1.0e-6)
        )
        return estimator.fit_coefficients(problem)

    try:
        estimate = solve(rates)
    except RuntimeError as exc:
        if retries is None or "did not converge" not in str(exc):
            raise
        # Retain the very same physical columns. The occasionally ill-
        # conditioned exploratory grid is refitted in MBq instead of Bq,
        # with the nuisance column first. Never drop a failed candidate.
        retries.append(str(exc))
        try:
            estimate = solve(rates[:, ::-1] * 1.0e6)[::-1] * 1.0e6
        except RuntimeError:
            estimate = solve(rates[:, ::-1])[::-1]
    predicted = expectation(estimate, columns)
    score = 2 * np.sum(predicted - obs * np.log(predicted))
    return estimate, float(score)


def expectation(amplitude, columns):
    q = np.einsum("c,dcb->db", amplitude, columns) + 0.5
    return 20 * q / (1 + q.sum(axis=1, keepdims=True) * 1.0e-6)


def select(obs, public, grid, indices, retries=None):
    """Compare known targets to a single nuisance candidate on a fixed grid."""
    base = public[:, indices, :]
    fitted, score = fit(obs, base[:FIT], retries)
    best = score
    extra = None
    result = fitted
    for i in range(grid.shape[1]):
        x = np.concatenate((base[:FIT], grid[:FIT, i : i + 1]), axis=1)
        candidate, value = fit(obs, x, retries)
        if value < best:
            result, extra, best = candidate, i, value
    # An exploratory improvement threshold, not a calibrated test.
    if score - best <= 12:
        result = fitted
        extra = None
    known = np.zeros(4)
    est = np.zeros(4)
    known[indices] = fitted
    est[indices] = result[: len(indices)]
    return known, est, extra, result[-1] if extra is not None else 0.0, score - best


def experiment(args, stage, world, step, rover, cfg):
    from intervention_transport import save
    from pxr import Sdf
    from radcounter.isaac.robot import ContactDrivenDecontaminator, DecontaminationConfig
    from radcounter.isaac.runtime.simulation import (
        DetectorLocation,
        IsaacRadiationSimulation,
        RuntimeConfiguration,
        RuntimeLine,
    )
    from robot_replay import WORLD
    from spectrometer import LINES

    case = args.study.split("/")[1]
    handlers = []
    zone = stage.GetPrimAtPath("/World/DisposalZone")
    for i, site in enumerate(WALLS):
        zone.CreateAttribute("rad:disposal:wipeReceiver", Sdf.ValueTypeNames.String).Set(
            f"/World/DisposalStorage/Slot{i}"
        )
        handler = ContactDrivenDecontaminator(
            stage,
            cfg.decon_tool_path,
            site,
            DecontaminationConfig(
                footprint_points_local_m=tuple(
                    (float(u), float(v), 0.0)
                    for u in np.linspace(-0.085, 0.085, 17)
                    for v in np.linspace(-0.065, 0.065, 17)
                ),
                treatment_axis_local=(0.0, 0.0, 1.0),
                max_contact_distance_m=0.045,
                max_surface_speed_m_s=0.35,
                transfer_mode="transfer_to_waste",
                waste_source_path=WASTE[i],
                random_seed=args.seed + i,
            ),
        )
        handler.prepare_wipe_receiver()
        handlers.append(handler)
    zone.RemoveProperty("rad:disposal:wipeReceiver")
    config = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    isotope = {**config.isotopes, "Co-60": tuple(RuntimeLine(e, y) for e, y in LINES["Co60"])}
    config = replace(
        config,
        isotopes=isotope,
        buildup_model=MultipleScatterModel(
            histories=16384, world_bounds_m=WORLD, workers=2, seed=693414
        ),
    )
    sim = IsaacRadiationSimulation(stage, config)
    public_model = MultipleScatterModel(
        histories=32768, workers=2, seed=2341501, world_bounds_m=WORLD
    )

    def template(positions, name):
        lines = isotope[name]
        return public_model.kernel(
            sim.transport,
            positions,
            XYZ,
            [line.energy_keV for line in lines],
            [line.yield_per_decay for line in lines],
            config.detectors["gamma-counter"],
            0.05,
        )[1]

    sources = {s.prim_path: s for s in sim.sources}
    columns = []
    for i, p in enumerate(WALLS + WASTE):
        # Use only immutable surface support or declared receiver position.
        if p in WALLS:
            coords = sources[p].positions_m
        else:
            coords = sim._world_position(stage.GetPrimAtPath(p))[None]
        columns.append(template(coords, NUCLIDES[i % 2]).mean(axis=0))
    public = np.stack(columns, axis=1)
    grid = np.concatenate([template(GRID, name) for name in NUCLIDES], axis=0).transpose(1, 0, 2)
    rng = np.random.default_rng(282019 + args.seed)
    windows, actions = [], []
    pose_log = []

    def record():
        pose_log.append([int(world.current_time_step_index), *rover.base_pose()])

    step.before_step = record

    def measure():
        for handler in handlers:
            handler.flush()
        sim.synchronize()
        sim.detectors = tuple(
            DetectorLocation(f"/Survey/S{i}", "gamma-counter", xyz) for i, xyz in enumerate(XYZ)
        )
        # No actuator command or change of inventory during these 20 seconds.
        start = int(world.current_time_step_index)
        first = sim.expected_spectra()
        expected = 20 * np.stack([first[m.prim_path] for m in sim.detectors])
        for _ in range(1200):
            step.step()
        if int(world.current_time_step_index) - start != 1200:
            raise ValueError("wrong live window")
        counts = rng.poisson(expected)
        indices = [0, 1] + [2 + step["index"] for step in actions]
        a, b, j, mbq, gain = select(counts[:FIT], public, grid, indices)
        prediction = expectation(b, public)
        if j is not None:
            prediction = expectation(
                np.r_[b, mbq], np.concatenate((public, grid[:, j : j + 1]), axis=1)
            )
        truth = []
        for i, h in enumerate(handlers):
            waste = stage.GetPrimAtPath(WASTE[i])
            if waste.GetAttribute("rad:source:isotopeId").Get() != NUCLIDES[i]:
                raise ValueError("mixed receiver")
            amount = waste.GetAttribute("rad:source:activityBq").Get()
            np.testing.assert_allclose(
                h.activity_bq.sum() + amount, h.initial_activity_bq.sum(), atol=1e-4
            )
            truth.append([h.activity_bq.sum(), amount])
        known = [s.prim_path for s in sim.sources if s.total_activity_bq > 0.0]
        if "/World/HiddenContaminatedDrum" in known:
            raise ValueError("unexpected additional source")
        if ("/World/UnlistedPoint" in known) != (CASES[case][2] is not None):
            raise ValueError("wrong nuisance condition")
        windows.append(
            dict(
                start=start,
                expected=expected.tolist(),
                counts=counts.tolist(),
                fit=a.tolist(),
                search=b.tolist(),
                candidate=j,
                unlisted_bq=mbq,
                gain=gain,
                heldout=prediction[FIT:].tolist(),
                heldout_base=expectation(a, public)[FIT:].tolist(),
                truth=truth,
            )
        )
        print("FIT", case, start, b / 1e6, j, mbq / 1e6, flush=True)
        return b[:2]

    remaining = {0, 1}
    failure = ""
    while remaining:
        scores = measure()
        i = max(sorted(remaining), key=lambda k: scores[k])
        remaining.remove(i)
        untouched = handlers[1 - i].activity_bq.copy()
        if actions:
            # The folded-arm trajectory passes through the wall at working
            # distance. Withdraw the full chassis before stowing the tool.
            retreat = rover.navigate_to((12.99, rover.base_pose()[1]), 0.0, keep_heading=True)
            if not retreat.success:
                failure = retreat.message
                break
        stow = rover.stow_arm()
        if not stow.success:
            failure = stow.message
            break
        for x, y in [(12.94, LOCATIONS[i]), (13.64, LOCATIONS[i])]:
            move = rover.navigate_to(
                (x, y), 0.0, keep_heading=True, tolerance_m=0.025 if x > 13 else 0.06
            )
            if not move.success:
                failure = move.message
                break
        if failure:
            break
        result = rover.execute_surface_decontamination(handlers[i], 1.5)
        np.testing.assert_array_equal(handlers[1 - i].activity_bq, untouched)
        actions.append(
            dict(
                index=i,
                success=bool(result.success),
                message=result.failure_reason,
                removed=result.removed_activity_bq,
                coverage=result.coverage_fraction,
            )
        )
        print("ACTION", actions[-1], flush=True)
        if not result.success:
            break
    measure()
    step.before_step = None
    data = dict(case=case, seed=args.seed, actions=actions, windows=windows, failure=failure)
    print("MIXED", case, len(actions), failure, flush=True)
    save(
        args.output,
        info=json.dumps(data, default=lambda a: a.item(), allow_nan=False),
        poses=np.asarray(pose_log),
        public=public,
        grid=grid,
        initial_cs=handlers[0].initial_activity_bq,
        initial_co=handlers[1].initial_activity_bq,
        final_cs=handlers[0].activity_bq,
        final_co=handlers[1].activity_bq,
    )
