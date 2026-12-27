"""System-level timing while driving a physical Nova Carter in a visible Isaac window.

The shared-budget mode measures two loads at fixed total histories, with
matched per-counter high-budget comparisons outside the timer.
Every measurement includes one physics/render update and, for a loaded
condition, geometry synchronization and a 4096-history-per-point detector array
update on the selected acquisition ticks. Test 60, 15 and 4 Hz detector clocks.
Hardware counters and screenshots are outside the clock.
"""

import argparse
import json
import os
import resource
import subprocess
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from facility_mission import ROOT, WORLD, prepare
from intervention_transport import LINE, YIELD, save

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

SETTINGS = [
    (0, 0, 0),
    (1, 1, 0),
    (1, 6, 0),
    (10, 6, 0),
    (30, 6, 0),
    (100, 6, 0),
    (10, 1, 0),
    (10, 18, 0),
    (10, 6, 1),
    (10, 6, 3),
    (30, 18, 3),
]


def memory():
    import psutil

    # nvidia-smi includes all clients, not just this process.
    total = float(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).splitlines()[0]
    )
    return [
        psutil.Process().memory_info().rss / (1024**2),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        total,
    ]


def gross_counters(model, sim, points, detectors, response):
    """Generate gross counts/s in each counter, keeping 20 MBq total."""
    _, full = model.kernel(sim.transport, points, detectors, [LINE], [YIELD], response, 0.05)
    rate = full.sum((0, 2)) * (20e6 / len(points)) + 2
    return rate / (1 + 1.0e-6 * rate)


def compare_budgets(counters, reference):
    """Mean absolute discrepancy over all selected times AND counters."""
    target = reference.mean(axis=0)
    if (
        counters.shape != target.shape
        or not np.isfinite(counters).all()
        or not np.all(np.isfinite(target))
        or np.any(target <= 0)
    ):
        raise ValueError("incompatible per-probe reference")
    diff = np.abs(counters - target)
    return dict(
        probe_l1_pct=100 * diff.sum() / target.sum(),
        probe_p95_pct=100 * np.quantile(diff / target, 0.95),
        reference_spread_pct=100 * np.abs(reference - target).mean() / target.mean(),
    )


def benchmark(app, args, tmp):
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Sdf, UsdGeom
    from radcounter.isaac.robot import NovaCarterController
    from radcounter.isaac.robot.real_robots import _cube
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation, RuntimeConfiguration

    from scripts.run_gui_validation import _GuiStepper

    args.benchmark = True
    cfg, stage = prepare(app, args, tmp)
    rng = np.random.default_rng(8229)
    sites = rng.uniform([-14.95, -5.05, 0.32], [-13.7, -3.76, 1.39], size=(100, 3))
    offsets = rng.uniform([-0.08, -0.16, -0.10], [0.08, 0.16, 0.1], size=(18, 3))
    offsets[0] = 0
    if args.site == "building":
        # The imported deck blocks ambient light. Place work lights on the
        # camera side of the rails, without adding photon geometry.
        from pxr import UsdLux

        for k, (pos, radius, intensity) in enumerate(
            [((-18.3, -6.67, 1.87), 0.25, 34000.0), ((-15.93, -3.3, 1.82), 0.18, 23000.0)]
        ):
            light = UsdLux.SphereLight.Define(stage, f"/World/InspectionLighting/Fill{k}")
            light.CreateIntensityAttr(intensity)
            light.CreateRadiusAttr(radius)
            light.CreateColorAttr(Gf.Vec3f(0.93, 0.97, 1.0))
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*pos))
    # The plates slide on the same steel bench in both rooms. Include
    # its material in transport, even for the stationary control.
    for label, xyz, h in [
        ("Rail", (-15.63, -4.4, 0.518), (0.395, 0.475, 0.012)),
        *[
            (f"Foot{k}", (-15.63 + x, -4.4 + y, 0.253), (0.017, 0.017, 0.253))
            for k, (x, y) in enumerate([(-0.35, -0.41), (-0.35, 0.41), (0.35, -0.41), (0.35, 0.41)])
        ],
    ]:
        part = _cube(
            stage, "/World/Mount/" + label, translate=xyz, half_scale=h, color=(0.13, 0.16, 0.20)
        )
        for field, value in (("id", "steel"), ("mode", "solid")):
            part.CreateAttribute("rad:material:" + field, Sdf.ValueTypeNames.String).Set(value)
    shifts = []
    for k in range(3):
        block = _cube(
            stage,
            f"/World/Movers/Plate{k}",
            translate=(-15.95 + 0.32 * k, -4.4, 0.84),
            half_scale=(0.02, 0.135, 0.31),
            color=(0.65, 0.5, 0.32),
            collision=False,
        )
        for key, value in (("id", "steel"), ("mode", "solid")):
            block.CreateAttribute("rad:material:" + key, Sdf.ValueTypeNames.String).Set(value)
        shifts.append(block.GetAttribute("xformOp:translate"))
    dots = UsdGeom.Points.Define(stage, "/World/BenchEmitters")
    dots.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.51, 0.19)])
    dots.CreateWidthsAttr([0.04])
    dots.SetWidthsInterpolation("constant")
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    world.scene.add(SingleArticulation(cfg.countermeasure_articulation, name="service"))
    car = world.scene.add(
        WheeledRobot(
            prim_path=cfg.measurement_articulation,
            name="patrol",
            wheel_dof_names=list(NovaCarterController.wheel_names),
        )
    )
    world.reset()
    for _ in range(100):
        world.step(render=False)
    step = _GuiStepper(app, 0.0, world)
    step.physics_only = True
    controller = NovaCarterController(stage, step, config=cfg, articulation=car)
    controller.set_initial_pose(cfg.measurement_spawn_m)
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("GUI viewport required")
    viewport.set_texture_resolution((1280, 720))
    set_camera_view(
        eye=np.array([-18.97, -7.50, 2.00]),
        target=np.array([-16.02, -4.83, 0.50]),
        camera_prim_path="/OmniverseKit_Persp",
    )
    base = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    sim = IsaacRadiationSimulation(
        stage,
        replace(
            base,
            buildup_model=MultipleScatterModel(histories=4096, workers=4, world_bounds_m=WORLD),
        ),
    )
    detector = sim.configuration.detectors["gamma-counter"]
    model_faces = sum(len(r.local_triangles) for r in sim.transport._geometry.values())
    if args.site == "building" and model_faces < 2310913:
        raise ValueError("missing CAD")

    # Require air at every emitted site. The same sites and moving slabs
    # are used in the rendered hall and the building.
    def free(points):
        for axis in np.eye(3):
            if (
                np.max(
                    sim.transport.trace_path_lengths(
                        points - 0.038 * axis, points + 0.038 * axis
                    ).lengths_m.sum(1)
                )
                > 1e-6
            ):
                raise ValueError("source or detector in material")

    free(sites)
    import omni.ui as ui

    panel = ui.Window("RadInterAct   |   Mobile detector", width=1000, height=195)
    panel.position_x = 59
    panel.position_y = 674
    values = []
    place = "Pipe gallery" if args.site == "gallery" else "Fukushima Daiichi CAD"
    with panel.frame, ui.VStack(spacing=8):
        ui.Spacer(height=4)
        ui.Label(
            f"    {place}    /    {model_faces:,} radiation triangles    /    60 Hz physics",
            height=26,
            style={"font_size": 20},
        )
        with ui.HStack(spacing=10, height=81):
            ui.Spacer(width=14)
            for label in (
                "Point sources",
                "Detectors",
                "Moving plates",
                "Mean gross cps",
                "Loop FPS",
            ):
                with ui.VStack(spacing=6):
                    ui.Label(label, height=24, style={"font_size": 17, "color": 0xFFC0C0C0})
                    values.append(
                        ui.Label("-", height=38, style={"font_size": 29, "color": 0xFFD6E99C})
                    )
        location = ui.Label("", height=24, style={"font_size": 16})
    for _ in range(55):
        world.step(render=True)
    print("VIEWPORT", str(viewport.frame_info)[:500], flush=True)
    rows = []
    settings = SETTINGS if not args.pilot else [SETTINGS[i] for i in (0, 1, 9)]
    tasks = [
        (*item, stride, item[0] * 4096)
        for item in settings
        for stride in ([1, 4, 15] if item in ((10, 6, 3), (30, 18, 3)) else [1])
    ]
    if args.budget_study:
        tasks = [
            (*item, 1, budget) for item in [(100, 6, 0), (30, 18, 3)] for budget in [4096, 16384]
        ]

    def shift(j, moving):
        for m in range(moving):
            shifts[m].Set(Gf.Vec3d(-15.95 + 0.32 * m, -4.4 + 0.30 * np.sin(0.12 * j + m), 0.84))

    def high_statistics(obs, rates, ns, nd, nm):
        # Outside all measured frame intervals. Use the same exact detector
        # and moving-solid poses as each lower-budget observation.
        ticks = np.unique(np.r_[np.arange(0, len(obs), 10), len(obs) - 1])
        seeds = 1393139 + 5039 * np.arange(3)
        refs = []
        for seed in seeds:
            high = MultipleScatterModel(
                histories=4096 * ns, seed=int(seed), workers=4, world_bounds_m=WORLD, cache_mib=128
            )
            series = []
            for j in ticks:
                shift(int(j), nm)
                sim.transport.synchronize_transforms()
                detectors = obs[j, 4:7] + offsets[:nd]
                series.append(gross_counters(high, sim, sites[:ns], detectors, detector))
            refs.append(series)
        reference = np.stack(refs)
        metrics = compare_budgets(rates[ticks], reference)
        return metrics, dict(sample_ticks=ticks, counters=rates, reference=reference, seeds=seeds)

    for ns, nd, nm, stride, budget in tasks:
        # The viewport supplies a fresh result dictionary per rendered
        # texture. Count observed publications separately from loop steps.
        last_info = viewport.frame_info
        model = MultipleScatterModel(
            histories=max(1, budget), workers=4, world_bounds_m=WORLD, cache_mib=128
        )
        dots.GetPointsAttr().Set([Gf.Vec3f(*x.tolist()) for x in sites[:ns]])
        readings = []
        captured = [] if args.budget_study else None
        for widget, v in zip(values[:3], (ns, nd, nm), strict=True):
            widget.text = str(v)
        values[3].text = values[4].text = "-"

        def frame(
            j,
            nm=nm,
            nd=nd,
            ns=ns,
            model=model,
            readings=readings,
            stride=stride,
            budget=budget,
            captured=captured,
        ):
            nonlocal last_info
            start = perf_counter()
            # Prescribed kinematic objects in the photon scene only.
            shift(j, nm)
            controller._command(0.0 if j < 0 else (0.13 if j % 60 < 30 else -0.13), 0.0)
            world.step(render=True)
            current = viewport.frame_info
            published = bool(current and current is not last_info)
            last_info = current
            viewport_hz = float(current.get("fps", 0.0))
            rendered = perf_counter()
            changed = sim.transport.synchronize_transforms()
            xyz = sim._world_position(stage.GetPrimAtPath(cfg.detector_path))
            stations = xyz + offsets[:nd]
            sync = perf_counter()
            response = readings[-1][7] if readings else 0.0
            measure = bool(ns and (j < 0 or j % stride == 0))
            if measure:
                counts = gross_counters(model, sim, sites[:ns], stations, detector)
                response = counts.mean()
                if j >= 0 and captured is not None:
                    captured.append(counts)
            solver_end = perf_counter()
            if j >= 0:
                values[3].text = f"{response:.2f}" if ns else "-"
                location.text = (
                    f"    Detector position    x {xyz[0]:.3f} m      "
                    f"y {xyz[1]:.3f} m      z {xyz[2]:.3f} m        |        "
                    f"{budget:,} requested histories at {60 // stride if ns else 0} Hz"
                )
                if readings:
                    values[4].text = f"{len(readings) / sum(r[0] for r in readings):.1f}"
            end = perf_counter()
            if not np.isfinite(response):
                raise ValueError("bad detector result")
            if j >= 0:
                readings.append(
                    [
                        end - start,
                        rendered - start,
                        sync - rendered,
                        solver_end - sync,
                        *xyz,
                        response,
                        len(changed),
                        int(measure),
                        int(published),
                        viewport_hz,
                    ]
                )
            return stations

        for k, attr in enumerate(shifts):
            attr.Set(Gf.Vec3d(-15.95 + 0.32 * k, -4.4, 0.84))
        for j in range(-4, 0):
            startpos = frame(j)
        if nd:
            free(startpos)
        pos = int(world.current_time_step_index)
        sample_memory = memory()
        for j in range(args.frames):
            lastpos = frame(j)
        if nd:
            free(lastpos)
        elapsed = int(world.current_time_step_index) - pos
        if elapsed != args.frames:
            raise ValueError("GUI clock drift")
        a = np.asarray(readings)
        if nm and (a[:, 8] < nm).any():
            raise ValueError("stale motion")
        rss, peak, gpu = np.maximum(sample_memory, memory())
        m = a[:, 0].sum()
        hits = a[:, 9] > 0
        if ns and hits.sum() != (elapsed + stride - 1) // stride:
            raise ValueError("detector clock drift")
        row = dict(
            site=args.site,
            detector_hz=60 // stride if ns else 0,
            readings=int(hits.sum()),
            signal_cps=a[:, 7].mean(),
            held_error_15hz_pct=100
            * np.abs(a[:, 7] - a[(np.arange(len(a)) // 4) * 4, 7]).sum()
            / a[:, 7].sum()
            if ns and stride == 1
            else None,
            held_error_pct=100
            * np.abs(a[:, 7] - a[(np.arange(len(a)) // 15) * 15, 7]).sum()
            / a[:, 7].sum()
            if ns and stride == 1
            else None,
            faces=model_faces,
            emitters=ns,
            detectors=nd,
            moving=nm,
            frames=elapsed,
            fps=len(a) / m,
            viewport_fps=np.median(a[len(a) // 2 :, 11]),
            fresh_views=int(a[:, 10].sum()),
            fresh_fps=a[:, 10].sum() / m,
            wall_s=m,
            simulation_s=elapsed / 60,
            rtf=elapsed / 60 / m,
            rss_mib=rss,
            peak_rss_mib=peak,
            device_mib=gpu,
            p95_ms=1000 * np.quantile(a[:, 0], 0.95),
            transport_ms=1000 * np.median(a[hits, 3]) if ns else 0.0,
            render_step_ms=1000 * np.median(a[:, 1]),
            dx_m=np.ptp(a[:, 4]),
            latency_ms=1000 * np.median(a[:, 0]),
        )
        suffix = f"_{60 // stride}Hz" if stride > 1 else ""
        details = {}
        if args.budget_study:
            rates = np.stack(captured)
            np.testing.assert_allclose(rates.mean(1), a[:, 7])
            summary, details = high_statistics(a, rates, ns, nd, nm)
            row.update(summary, requested=budget, scheduled=((budget + ns - 1) // ns) * ns)
            suffix = f"_{budget}hist"
            # A new frame sequence follows a pause for the reference transport.
            controller._command(0.0, 0.0)
            for _ in range(12):
                world.step(render=True)
        rows.append(row)
        print("BENCH", row, flush=True)
        save(
            args.output / f"frames_{args.site}_{ns}_{nd}_{nm}{suffix}.npz",
            obs=a,
            meta=json.dumps(row),
            **details,
        )
        if not args.budget_study and (ns, nd, nm) == settings[-1] and stride == 1:
            # Capture the actual private X11 window, outside the benchmark.
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-f",
                    "x11grab",
                    "-video_size",
                    "1600x1000",
                    "-i",
                    os.environ["DISPLAY"],
                    "-frames:v",
                    "1",
                    "-threads",
                    "1",
                    str(args.output / f"{args.site}.png"),
                ],
                check=True,
            )
    controller.stop()
    panel.visible = False
    import csv

    with (args.output / f"{args.site}.csv").open("w") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=["gallery", "building"])
    p.add_argument("output", type=Path)
    p.add_argument("--building", type=Path)
    p.add_argument("--asset-root", required=True)
    p.add_argument("--frames", type=int, default=60)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument(
        "--budget-study",
        action="store_true",
        help="Share the history budget across all sources. Output goes to the shared subdirectory.",
    )
    opts = p.parse_args()
    if opts.budget_study:
        opts.output = opts.output / "shared"
    opts.output.mkdir(exist_ok=True, parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=False,
            width=1280,
            height=720,
            window_width=1540,
            window_height=950,
            window_title="RadInterAct survey",
            limit_cpu_threads=4,
            enable_crashreporter=False,
            extra_args=[
                "--/app/audio/enabled=false",
                "--/log/file=" + str(opts.output / f"{opts.site}.kit.log"),
            ],
        )
    )
    try:
        with TemporaryDirectory() as folder:
            benchmark(app, opts, Path(folder))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
