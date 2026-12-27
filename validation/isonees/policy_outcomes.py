"""Score the physical states reached by alternative controllers with Geant4.

At each fixed instrument setting separate the change due to using full
transport on the same trajectory from the change due to the robot reaching
a different final state. Identical states use the same six reference streams.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from live_reference import (
    EDGES,
    EVENTS,
    check_live_response,
    check_response,
    pulse_areas,
    read,
    reference,
    reference_seeds,
    scene_inputs,
    states_for,
)
from live_states import extract, prepare
from pulse_thresholds import check_counter, trial_runtime
from scatter_summary import HERE, R, W, holm_changes, interval, normalized_l1

FITS = ("direct_fit", "scatter_fit")
CONTROLS = ("uncollided", "primary_only", "pulse_100", "pulse_150", *FITS)
# First column of read() is the original instrument, or 100 keV for Co-60.
# Higher columns use the pulse-height thresholds on the common Geant4 entries.


def collect(study, directory, modes, *, counting=False, placement=False):
    if placement and (counting or tuple(modes) != FITS):
        raise ValueError("the placement contrast requires both public fits")
    with np.load(directory / "live_states.npz") as f:
        base = dict(f)
    fields = scene_inputs(base)
    names = base["key"].tolist()
    initial_length = len(names)
    records = []
    if counting:
        with np.load(directory / "decision_states.npz") as f:
            common = f["key"].tolist().index("first-low_efficiency-open_loop-00317")
            after_first = f["final"][common]
    if ("isotope" in base or "cargo" in base) and modes != ["uncollided"]:
        raise ValueError("only the paired direct control belongs in this fixture")
    if set(modes).intersection(FITS) and not set(FITS).issubset(modes):
        raise ValueError("supply both fresh inference panels")
    common = {}
    for label in modes:
        pulse = label.startswith("pulse_")
        feedback_only = pulse or label in FITS
        mode = "multiple_scatter" if feedback_only else label
        cut = int(label[6:]) if pulse else (100 if "isotope" in base else None)
        rows = json.loads((study / f"{label}.json").read_text())
        expected = [k for k in base["key"] if not feedback_only or "-count_feedback-" in k]
        if counting:
            expected = [f"low_efficiency-count_feedback-{n:05d}" for n in range(1001, 1007)]
            if len(rows) != len(expected):
                raise ValueError("expected exactly six new counting seeds per model")
        if len(rows) != len({r["case"] for r in rows}):
            raise ValueError("duplicate live control")
        if not set(expected) <= {r["case"] for r in rows}:
            raise ValueError(f"missing attempts in {label}")
        if pulse:
            runtime = json.loads((study / label / "runtime.json").read_text())
            template = json.loads(
                (HERE.parents[1] / "configs/scenarios/vertical_slice.runtime.json").read_text()
            )
            check_counter(
                runtime["detectors"]["gamma-counter"],
                trial_runtime(template, cut)["detectors"]["gamma-counter"],
            )
        for row in rows:
            if (
                row["mode"] != mode
                or row.get("settings", {}).get("feedback_fit")
                != (label.split("_")[0] if label in FITS else None)
                or row.get("pulse_cut_keV") != cut
                or row.get("portable", False) != ("cargo" in base)
                or (
                    row["success"]
                    and row["transport"].get("public_transport")
                    != ("uncollided" if label == "direct_fit" else None)
                )
            ):
                raise ValueError("mismatched control parameters")
            if not row["success"] or row["case"] not in expected:
                print("No complete matched pair", label, row["case"])
                continue
            if placement and row["decisions"][1]["action"] != "place_shield":
                print("No placement directly after first wipe", label, row["case"])
                continue
            extracted = extract(study / label / row["case"], row, first_pass=placement)
            if placement:
                _, state = extracted
            else:
                (state,) = extracted
            if label in FITS:
                previous = common.setdefault(row["case"], state)
                for name in (
                    "extra",
                    "xyz",
                    "initial_pose",
                    "first_pose",
                    "first_counter",
                    "after_first",
                ):
                    np.testing.assert_array_equal(previous[name], state[name], err_msg=name)
                with np.load(directory / "decision_states.npz") as decisions:
                    name = "first-" + row["case"].replace("-count_feedback-", "-open_loop-")
                    first = decisions["key"].tolist().index(name)
                    np.testing.assert_array_equal(state["after_first"], decisions["final"][first])
                    np.testing.assert_array_equal(state["first_pose"], decisions["pose"][first])
                    if placement:
                        np.testing.assert_array_equal(state["final"], state["after_first"])
                        np.testing.assert_array_equal(state["extra"], decisions["extra"][first])
                        np.testing.assert_array_equal(state["xyz"], decisions["xyz"][first])
            if counting:
                if (
                    row["settings"]["fixture_seed"] != 317
                    or row["policy"] != "count_feedback"
                    or not all(r.get("pulses") for r in row["windows"])
                ):
                    raise ValueError("expected steering pulses on the fixed physical fixture")
                np.testing.assert_array_equal(state["after_first"], after_first)
            if set(scene_inputs(state)) != set(fields):
                raise ValueError("source or instrument settings differ between fixtures")
            state["key"] = ("counting-" if counting else "") + label + "/" + row["case"]
            records.append(state)
    if not records:
        raise ValueError("no matched control trajectories")
    added = {k: np.asarray([r[k] for r in records]) for k in fields}
    if counting:
        directory = directory / "counting"
        directory.mkdir(exist_ok=True)
        added["after_first"] = np.stack([r["after_first"] for r in records])
    if placement:
        # Retain both pre-placement poses for inspection alongside the common
        # activity map. Only the achieved shield pose changes in transport.
        for field in ("first_counter", "first_pose"):
            added[field] = np.stack([r[field] for r in records])
    np.savez_compressed(
        directory / ("placement_states.npz" if placement else "control_states.npz"),
        **added,
        key=[r["key"] for r in records],
        online=[r["archived"] for r in records],
    )
    print("Live cases and completed controls", initial_length, len(records))


def combine(directory, *, counting=False, placement=False):
    if placement and counting:
        raise ValueError("counting and placement are separate panels")
    folder = directory / "counting" if counting else directory
    with (
        np.load(directory / ("decision_states.npz" if placement else "live_states.npz")) as f,
        np.load(folder / ("placement_states.npz" if placement else "control_states.npz")) as g,
    ):
        base = dict(f)
        other = dict(g)
    if set(scene_inputs(base)) != set(scene_inputs(other)):
        raise ValueError("unmatched inventory fields")
    if placement:
        keys = other["key"].tolist()
        cases = {name.split("/", 1)[1] for name in keys}
        if len(keys) != 2 * len(cases) or set(keys) != {
            f"{mode}/{case}" for mode in FITS for case in cases
        }:
            raise ValueError("missing or repeated placement comparison")
        for case in cases:
            i, j = (keys.index(f"{mode}/{case}") for mode in FITS)
            for k in ("first_pose", "first_counter", "initial_pose", "extra", "xyz", "final"):
                np.testing.assert_array_equal(other[k][i], other[k][j], err_msg=k)
    data = {k: np.concatenate((base[k], other[k])) for k in (*scene_inputs(base), "key")}
    data["online"] = np.concatenate((base["archived"], other["online"]))
    if not np.isfinite(data["online"]).all() or data["online"].min() < 0:
        raise ValueError("invalid recorded rates")
    _, original, _ = states_for(base)
    _, states, ix = states_for(data)
    n = len(base["key"])
    extra = [s for s in states if s[1] >= n]
    if [s for s in states if s[1] < n] != original:
        raise ValueError("base state labels have changed")
    return base, data, original, extra, states, ix


def load_reference(path, data, states):
    labels = [f"{phase}-{data['key'][i]}" for phase, i in states]
    with np.load(path) as f:
        if set(scene_inputs(f)) != set(scene_inputs(data)):
            raise ValueError("reference has different geometry or instrument inputs")
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(f[k], v)
        response = pulse_areas()
        check_response(f, response)
        check_live_response(data, response)
    return read(path, labels, reference_seeds(data, states), EVENTS)


def placement_changes(rates, unplaced, direct_fit, scatter_fit):
    """All photons at the achieved poses, relative to leaving the plate parked."""
    parked = rates[:, unplaced, 1]
    a = rates[:, direct_fit, 1] - parked
    b = rates[:, scatter_fit, 1] - parked
    return {"direct_move": a, "scatter_move": b, "difference": b - a}


def report(directory, base, data, original, extra, states, ix, *, counting=False, placement=False):
    primary = "geant4_decision.npz" if placement else "geant4_live.npz"
    all_rates = load_reference(directory / primary, base, original)
    if counting:
        directory = directory / "counting"
    if extra:
        secondary = "geant4_placements.npz" if placement else "geant4_controls.npz"
        additional = load_reference(directory / secondary, data, extra)
        all_rates = np.concatenate([all_rates, additional], axis=1)
    order = original + extra
    all_rates = all_rates[:, [order.index(s) for s in states]]
    names = base["key"].tolist()
    results = []
    fit_effects = []
    protected = []
    for i in range(len(names), len(data["key"])):
        mode, key = data["key"][i].split("/", 1)
        if placement and mode != "direct_fit":
            continue
        if counting:
            full = "counting-multiple_scatter/" + key
            if mode != "counting-uncollided" or full not in data["key"]:
                continue
            j = data["key"].tolist().index(full)
        elif mode == "direct_fit":
            # Both halves use the integrated public response. Later
            # survey windows reflect the independently executed policies.
            other = "scatter_fit/" + key
            if other not in data["key"]:
                continue
            j = data["key"].tolist().index(other)
        else:
            j = names.index(key)
        q = 0 if not mode.startswith("pulse_") else 1 + EDGES[:-1].tolist().index(int(mode[6:]))
        reference_rates = all_rates[..., q]
        before, after = ix[:, i]
        start, end = ix[:, j]
        if start != before:
            raise ValueError(f"different initial states in {mode} and feedback reference for {key}")
        own = reference_rates[:, after] - reference_rates[:, before]
        paired = reference_rates[:, end] - reference_rates[:, start]
        # Contrast the full field of the scatter-guided robot with the full
        # field of this control. Use the same detector at both endpoints.
        physical = paired[:, 1] - own[:, 1]
        transport = own[:, 1] - own[:, 0]
        truth = reference_rates[:, [before, after], 1].mean(0)
        live = data["online"][i]
        result = dict(
            control=mode,
            case=key,
            same_final=bool(end == after),
            initial=before,
            control_final=after,
            scatter_final=end,
            plate_displacement_m=np.linalg.norm(data["pose"][i, :3] - data["pose"][j, :3]),
            extra_recovered_MBq=(data["final"][i] - data["final"][j]).sum() / 1e6,
            online_vs_all_pct=normalized_l1(live, truth),
        )
        if not q:
            result["scatter_online_vs_all_pct"] = normalized_l1(
                data["online"][j], reference_rates[:, [start, end], 1].mean(0)
            )
        effects = [
            ("control_full", own[:, 1]),
            ("control_direct", own[:, 0]),
            ("scatter_full", paired[:, 1]),
            ("transport", transport),
            ("trajectory", physical),
        ]
        if mode == "direct_fit":
            changes = {"difference": physical}
            if not placement:
                protected.append(np.column_stack((own[:, 1, 0], paired[:, 1, 0], physical[:, 0])))
            if placement:
                first = names.index("first-" + key.replace("-count_feedback-", "-open_loop-"))
                for k in ("final", "xyz", "extra"):
                    np.testing.assert_array_equal(data[k][i], base[k][first], err_msg=k)
                unplaced = ix[1, first]
                result["parked"] = unplaced
                changes = placement_changes(reference_rates, unplaced, after, end)
                for label in ("direct_move", "scatter_move"):
                    effects.append((label, changes[label]))
                np.testing.assert_allclose(changes["difference"], physical, atol=1e-10, rtol=0)
            fit_effects.append(changes)
        for name, measure in effects:
            for loc, z in (
                ("mean", measure.mean(1)),
                ("P", measure[:, 0]),
                ("R", measure[:, R]),
                ("W", measure[:, W]),
            ):
                center, width = interval(z)
                result[f"{name}_{loc}_cps"] = center
                result[f"{name}_{loc}_half95"] = width
        results.append(result)
    out = pd.DataFrame(results)
    if out.empty:
        raise ValueError("no completed pair of policies to compare")
    if protected:
        # One family for P: A vs initial, B vs initial, and B vs A.
        matched = out.control == "direct_fit"
        same = np.zeros((len(protected), 3), dtype=bool)
        same[:, 2] = out.loc[matched, "same_final"]
        adjusted = holm_changes(np.stack(protected, axis=1), identical=same)
        labels = ("control_full", "scatter_full", "trajectory")
        for column, values in zip(labels, adjusted.T, strict=True):
            out.loc[matched, f"{column}_P_holm"] = values
    table = "placement_effect.csv" if placement else "policy_outcomes.csv"
    out.to_csv(directory / table, index=False, float_format="%.10g")
    if fit_effects:
        # Keep the reused field in the same batch across all cases. The
        # intervals reflect transport sampling for this fixed set of cases.
        for label in fit_effects[0]:
            panel = np.mean([case[label] for case in fit_effects], axis=0)
            for station, delta in (("P", panel[:, 0]), ("survey", panel.mean(axis=1))):
                print(
                    "Case average", len(fit_effects), label, station, np.round(interval(delta), 6)
                )
    print("Reference states reused, additional", len(original), len(extra))
    for name, t in out.groupby("control", sort=False):
        d = t.loc[~t.same_final].drop_duplicates(["initial", "control_final", "scatter_final"])
        print(name, "pairs, same final, unique differences", len(t), sum(t.same_final), len(d))
        if len(d):
            cols = [
                "case",
                "plate_displacement_m",
                "extra_recovered_MBq",
                "trajectory_mean_cps",
                "trajectory_mean_half95",
                "trajectory_P_cps",
                "trajectory_P_half95",
            ]
            print(d[cols].round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--collect", type=Path, help="live work directory with per-trial runs")
    parser.add_argument("--controls", nargs="+", choices=CONTROLS, default=["uncollided"])
    parser.add_argument("--geant4", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--counting", action="store_true", help="fixed removal, six counting seeds")
    panel.add_argument(
        "--after-placement",
        action="store_true",
        help="compare achieved plate poses at the common first-wipe inventory",
    )
    args = parser.parse_args()
    directory = args.directory
    if len(set(args.controls)) != len(args.controls):
        parser.error("repeated control")
    options = {"counting": args.counting, "placement": args.after_placement}
    if args.collect:
        modes = ["multiple_scatter", "uncollided"] if args.counting else args.controls
        collect(args.collect, directory, FITS if args.after_placement else modes, **options)
    base, data, original, extra, states, ix = combine(directory, **options)
    print("Additional distinct reference states", len(extra), flush=True)
    if args.geant4 and extra:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            destination = directory / "counting" if args.counting else directory
            np.savez_compressed(work / "all.npz", **data)
            prepare(work / "all.npz", work, first_new=len(base["key"]))
            table = "geant4_placements.npz" if args.after_placement else "geant4_controls.npz"
            reference(data, extra, work, args.geant4, destination / table, args.workers)
    if not args.collect and not args.geant4:
        report(directory, base, data, original, extra, states, ix, **options)


if __name__ == "__main__":
    main()
