"""Single-update errors on both endpoints of one real controller trajectory.

Only --compute runs transport. Compare the two aperture samplers with the
same launch streams or cross the two Co-60 lines between stream pairs.
These fixed-state solves are not additional physical or counting trials.
"""

import argparse
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from live_reference import (
    EVENTS,
    ONLINE_HISTORIES,
    read,
    reference_seeds,
    scene_inputs,
    states_for,
)
from robot_replay import endpoint_scenes
from scatter_summary import HERE, NOMINAL, interval, normalized_l1

SEEDS = np.arange(32) * 1009 + 252000121
DRAWS = (0, 4)
LINE_SEEDS = np.random.SeedSequence(361_001_177).generate_state(192, dtype=np.uint64)
ENERGY_SEEDS = np.random.SeedSequence(397_200_119).generate_state(96, dtype=np.uint64)
ANCHORS = (96487, 252009202)  # online and the large storage observation in the pilot


def compute(inputs, output, *, energy=False):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    seeds = ENERGY_SEEDS if energy else SEEDS
    shape = 2, len(seeds), 2
    cpu = np.full(shape, np.nan)
    field = np.full((*shape, 18), np.nan)
    base = MultipleScatterModel(histories=ONLINE_HISTORIES, workers=1, cache_mib=0)
    with tempfile.TemporaryDirectory() as tmp:
        for i, post, sim in endpoint_scenes(inputs, base, Path(tmp)):
            assert i == 0
            k = int(post)
            for b, seed in enumerate(seeds):
                launched = None
                for n in (0, 1) if b % 2 == 0 else (1, 0):
                    options = (
                        dict(separate_line_streams=bool(n))
                        if energy
                        else dict(rayleigh_samples=DRAWS[n])
                    )
                    model = replace(base, seed=int(seed), **options)
                    sim.configuration = replace(sim.configuration, buildup_model=model)
                    start = time.process_time()
                    snap = sim.fixed_response_snapshot(inputs["xyz"][0])
                    cpu[n, b, k] = time.process_time() - start
                    field[n, b, k] = snap.source_cps
                    if model.statistics["collisions"] <= 0:
                        raise ValueError("missing collision histories")
                    if launched is not None and model.statistics["histories"] != launched:
                        raise ValueError("unequal transport work")
                    launched = model.statistics["histories"]
                if energy and b % 24 == 23:
                    print("Completed", k, b + 1, flush=True)
            print("Completed", "final" if post else "initial", flush=True)
    np.savez_compressed(
        output,
        seeds=seeds,
        **({"separate_line_streams": [False, True]} if energy else {"draws": DRAWS}),
        histories=ONLINE_HISTORIES,
        cpu_s=cpu,
        source_cps=field,
        **inputs,
    )


def solve_lines(inputs, output):
    """Retain per-line rates before the shared electronics for recombination."""
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    base = MultipleScatterModel(histories=ONLINE_HISTORIES, workers=1, cache_mib=0)
    seeds = np.r_[np.asarray(ANCHORS, dtype=np.uint64), LINE_SEEDS]
    raw = np.full((len(seeds), 2, 2, 18), np.nan)
    cpu = np.full((len(seeds), 2), np.nan)
    with tempfile.TemporaryDirectory() as tmp:
        for i, post, sim in endpoint_scenes(inputs, base, Path(tmp)):
            if i != 0 or not all(s.isotope_id == "Co-60" for s in sim.sources):
                raise ValueError("expected one pair of Co-60 states")
            detector = sim.configuration.detectors["gamma-counter"]
            phase = int(post)
            for b, seed in enumerate(seeds):
                model = replace(base, seed=int(seed))
                tic = time.process_time()
                for j, (energy, intensity) in enumerate(inputs["source_lines"][0]):
                    value = np.zeros(18)
                    for source in sim.sources:
                        _, total = model.kernel(
                            sim.transport,
                            source.positions_m,
                            inputs["xyz"][0],
                            [energy],
                            [intensity],
                            detector,
                        )
                        value += np.einsum("s,sdb->d", source.activity_bq, total)
                    raw[b, phase, j] = value
                cpu[b, phase] = time.process_time() - tic
                if model.statistics["collisions"] <= 0:
                    raise ValueError("no collision samples")
                if b % 24 == 1:
                    print("Completed", phase, b + 1, flush=True)
    np.savez_compressed(
        output, seeds=seeds, raw=raw, cpu_s=cpu, histories=ONLINE_HISTORIES, **inputs
    )


def line_schemes(raw, background_cps, dead_time_s):
    """Use each line once per solve. Exchange the second line within a pair."""
    if raw.ndim != 4 or raw.shape[:3] != (len(raw), 2, 2) or len(raw) % 2:
        raise ValueError("expected pairs of streams with two states and two lines")
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("invalid pre-electronics rate")
    partner = np.arange(len(raw)) ^ 1
    total = np.stack([raw.sum(axis=2), raw[:, :, 0] + raw[partner, :, 1]])
    return total / (1 + dead_time_s * (background_cps + total))


def report_lines(inputs, output, target, archived):
    with np.load(output) as f:
        for key, v in inputs.items():
            np.testing.assert_array_equal(f[key], v)
        np.testing.assert_array_equal(f["seeds"][:2], ANCHORS)
        np.testing.assert_array_equal(f["seeds"][2:], LINE_SEEDS)
        raw, cpu = f["raw"], f["cpu_s"]
        if (
            raw.shape != (len(LINE_SEEDS) + 2, 2, 2, 18)
            or cpu.shape != raw.shape[:2]
            or not np.isfinite(cpu).all()
            or cpu.min() <= 0
            or f["histories"] != ONLINE_HISTORIES
        ):
            raise ValueError("incomplete two-line study")
    bg = inputs["counter_background_cps_per_bin"][0].sum()
    tau = inputs["counter_dead_time_s"][0]
    original = line_schemes(raw[:2], bg, tau)[0]
    print("Rebuilt online, max rate difference", abs(original[0] - archived).max())
    with np.load(output.parent / "rayleigh_live.npz") as pilot:
        index = pilot["seeds"].tolist().index(ANCHORS[1])
        np.testing.assert_allclose(original[1], pilot["source_cps"][0, index], rtol=1e-10)
    print("Storage in pilot, incident cps by line", raw[1, 1, :, 2])
    print("Median single endpoint CPU (s)", round(np.median(cpu[2:]), 4))
    panel = line_schemes(raw[2:], bg, tau)
    ref_change = target[1] - target[0]
    changes = panel[:, :, 1] - panel[:, :, 0]
    for label, values in (("mean", changes.mean(-1)), ("W", changes[:, :, 2])):
        print(label, "mean / SD", values.mean(1), values.std(1, ddof=1))
    print("Positive survey changes", (changes.mean(-1) > 0).sum(1))
    for label, errors in (
        ("mean MAE cps", abs(changes.mean(-1) - ref_change.mean())),
        ("18 changes L%", abs(changes - ref_change).sum(-1) * 100 / abs(ref_change).sum()),
    ):
        # Each pair is one independent unit, including both crossed solves.
        diff = np.diff(errors, axis=0).reshape(-1, 2).mean(1)
        print(label, "means", errors.mean(1), "paired ± 95%", interval(diff, batches=len(diff)))
    with np.errstate(divide="ignore"):
        line_delta = raw[2:, 1] - raw[2:, 0]
        print("Spatial mean correlation", np.corrcoef(line_delta.mean(-1).T)[0, 1])


def report(directory, inputs, output, data, i, *, lines=False, energy=False):
    _, states, idx = states_for(data)
    reference = directory / "geant4_live.npz"
    with np.load(reference) as saved:
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(saved[k], v)
    labels = [f"{p}-{data['key'][j]}" for p, j in states]
    ref = read(reference, labels, reference_seeds(data, states), EVENTS)
    truth = ref[:, :, 1, :, 0][:, idx[:, i]].mean(0)
    if lines:
        return report_lines(inputs, output, truth, data["archived"][i])
    seeds = ENERGY_SEEDS if energy else SEEDS
    option, levels = ("separate_line_streams", [False, True]) if energy else ("draws", DRAWS)
    with np.load(output) as saved:
        for k, v in inputs.items():
            np.testing.assert_array_equal(saved[k], v)
        np.testing.assert_array_equal(saved["seeds"], seeds)
        np.testing.assert_array_equal(saved[option], levels)
        np.testing.assert_equal(saved["histories"].item(), ONLINE_HISTORIES)
        field, cpu = saved["source_cps"], saved["cpu_s"]
    if (
        field.shape != (2, len(seeds), 2, 18)
        or cpu.shape != field.shape[:3]
        or not np.isfinite(field).all()
        or field.min() < 0
        or not np.isfinite(cpu).all()
        or cpu.min() <= 0
    ):
        raise ValueError("invalid single-stream panel")
    loss = 100 * abs(field - truth).sum((2, 3)) / truth.sum()
    change = np.diff(field, axis=2)[:, :, 0]
    target = truth[1] - truth[0]
    errors = 100 * abs(change - target).sum(2) / abs(target).sum()
    for n, level in enumerate(levels):
        print(
            option,
            level,
            "median CPU ms per endpoint",
            round(1000 * np.median(cpu[n]), 2),
        )
        for label, x in (("36 rates", loss[n]), ("18 changes", errors[n])):
            print(label, "L% median / p90", np.percentile(x, [50, 90]).round(4))
        print("pooled L%", round(normalized_l1(field[n].mean(0), truth), 4))
    effort = field.var(1).sum((1, 2)) * cpu.mean((1, 2))
    print("summed station variances times CPU ratio", round(effort[1] / effort[0], 4))
    print(
        "paired change in mean L (pp) ± 95% half width for rates / changes",
        np.round([interval(x[1] - x[0], batches=len(seeds)) for x in (loss, errors)], 4),
    )
    if energy:
        residual = change.mean(-1) - target.mean()
        print("Mean survey change and SD", change.mean((1, 2)), residual.std(1, ddof=1))
        for label, values in (("survey MAE", abs(residual)), ("18 changes L%", errors)):
            print(
                label,
                values.mean(1),
                "difference",
                interval(values[1] - values[0], batches=len(seeds)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--compute", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--line-pairs", action="store_true", help="exchange precomputed lines")
    study.add_argument("--energy-streams", action="store_true", help="test separate_line_streams")
    args = parser.parse_args()
    with np.load(args.directory / "live_states.npz") as archive:
        data = dict(archive)
    i = data["key"].tolist().index(NOMINAL)
    inputs = {k: v[[i]] for k, v in {"key": data["key"], **scene_inputs(data)}.items()}
    if (args.line_pairs or args.energy_streams) and (
        "isotope" not in inputs or inputs["isotope"][0] != "Co-60"
    ):
        parser.error("line sampling requires a Co-60 run directory")
    name = (
        "line_pairs"
        if args.line_pairs
        else "energy_streams"
        if args.energy_streams
        else "rayleigh_live"
    )
    output = args.directory / (name + ".npz")
    if args.compute and args.line_pairs:
        solve_lines(inputs, output)
    elif args.compute:
        compute(inputs, output, energy=args.energy_streams)
    else:
        report(
            args.directory,
            inputs,
            output,
            data,
            i,
            lines=args.line_pairs,
            energy=args.energy_streams,
        )


if __name__ == "__main__":
    main()
