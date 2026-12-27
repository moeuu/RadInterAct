"""Equal-time, independent synthetic observations conditioned on saved states.

Use a two-sided 5% conditional test per comparison. Report three outcomes
instead of assigning an unresolved count difference to a sign.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from intervention_layouts import P, R, W
from intervention_summary import gross
from scipy.stats import binom, poisson, t

HERE = Path(__file__).resolve().parent
DURATIONS = (1, 5, 10, 20, 60, 120)


def probabilities(before, after, seconds):
    if not (min(before, after, seconds) > 0 and np.isfinite([before, after, seconds]).all()):
        raise ValueError("positive gross rates and live time required")
    mean = (before + after) * seconds
    n = np.arange(int(poisson.ppf(1e-14, mean)), int(poisson.isf(1e-14, mean)) + 1)
    weight = poisson.pmf(n, mean)
    # Conditional on N, the post count under H0 follows Bin(N,1/2).
    critical = binom.ppf(0.025, n, 0.5).astype(int)
    critical -= binom.cdf(critical, n, 0.5) > 0.025
    p = after / (before + after)
    lower = weight @ binom.cdf(critical, n, p)
    higher = weight @ binom.cdf(critical, n, 1 - p)
    np.testing.assert_allclose(weight.sum(), 1, atol=1e-9, rtol=0)
    return np.array([lower, higher, max(0.0, 1 - lower - higher)])


def compare(profile, before, after, duration, rng, n, **kwargs):
    dec, inc, amb = probabilities(before, after, duration)
    a, b = rng.poisson([duration * before, duration * after], (n, 2)).T
    total, inv = np.unique(a + b, return_inverse=True)
    critical = binom.ppf(0.025, total, 0.5).astype(int)
    critical -= binom.cdf(critical, total, 0.5) > 0.025
    limit = critical[inv]
    p_dec, p_inc = np.mean(b <= limit), np.mean(a <= limit)
    direction = np.sign(after - before)
    correct, wrong = (
        (dec, inc) if direction < 0 else ((inc, dec) if direction > 0 else (0.0, inc + dec))
    )
    return dict(
        profile=profile,
        **kwargs,
        seconds=duration,
        before_cps=before,
        after_cps=after,
        correct=correct,
        wrong=wrong,
        undecided=amb,
        mc_decrease=p_dec,
        mc_increase=p_inc,
        max_mc_difference=max(abs(p_dec - dec), abs(p_inc - inc)),
        raw_wrong=np.mean((b - a) * direction < 0),
        raw_tie=np.mean(a == b),
        trials=n,
    )


def run(directory, n=50000):
    tab = pd.read_csv(HERE / "live_transport.csv").drop_duplicates(["initial_state", "final_state"])
    with np.load(HERE / "geant4_live.npz") as g:
        x = gross(g["rates"][:, :, 1, :])
        labels = g["labels"]
    if x.shape != (6, 14, 18) or len(tab) != 12:
        raise ValueError("unexpected endpoint family")
    rng = np.random.default_rng(3295701)
    rows = []
    for item in tab.itertuples():
        i, j = item.initial_state, item.final_state
        if labels[j] != "final-" + item.case or not labels[i].startswith("initial-"):
            raise ValueError("wrong control state")
        rates = x[:, [i, j]]
        formula = {k: rates[:, :, v] for k, v in [("R", R), ("W", W), ("P", P)]}
        for share in (10, 30, 50):
            fraction = share / 100
            formula[f"W{share}"] = (1 - fraction) * formula["R"] + fraction * formula["W"]
        for key, v in formula.items():
            d = v[:, 1] - v[:, 0]
            half95 = t.ppf(0.975, 5) * np.std(d, ddof=1) / np.sqrt(6)
            for sec in DURATIONS:
                rows.append(
                    compare(
                        key,
                        *v.mean(0),
                        sec,
                        rng,
                        n,
                        case=item.case,
                        g4_half95=half95,
                        g4_resolved=bool(abs(d.mean()) > half95),
                    )
                )
    for rate in (2.0, 10.0, 40.0):
        for sec in DURATIONS:
            rows.append(
                compare(
                    "unchanged",
                    rate,
                    rate,
                    sec,
                    rng,
                    n,
                    case=f"null{rate}",
                    g4_half95=0.0,
                    g4_resolved=False,
                )
            )
    df = pd.DataFrame(rows)
    directory.mkdir(exist_ok=True, parents=True)
    df.to_csv(directory / "duration.csv", index=False, float_format="%.10g")
    print(
        df[df.seconds.isin((1, 20, 120))]
        .groupby(["profile", "seconds"])[["correct", "wrong", "undecided", "raw_wrong"]]
        .mean()
        .round(5)
    )
    print(
        "largest MC gap",
        df.max_mc_difference.max(),
        "maximum null rejection",
        df[df.profile == "unchanged"].wrong.max(),
    )
    print(df[df.seconds == 20].groupby("profile").g4_resolved.sum())


def distinguish_wipes(directory):
    """Compare the *two final* 20 MBq wipe scenes, not a before/after pair."""
    values = pd.read_csv(directory / "wipe_probes.csv").set_index(
        ["panel", "case", "seed", "probe"]
    )
    pairs = pd.read_csv(directory / "wipe_contrast.csv")
    rows = []
    for r in pairs.itertuples(index=False):
        first = "dense" if r.panel == "dense_adjust" else r.panel
        a, b = (
            values.loc[(panel, side, r.seed, r.probe), "g4_after"]
            for panel, side in [(first, "left"), (r.panel, "right")]
        )
        np.testing.assert_allclose(a - b, r.reference, atol=1e-6)
        for seconds in DURATIONS:
            lower, higher, ambiguous = probabilities(a, b, seconds)
            # a=left, b=right. These are conditional on the Geant4 means.
            correct, wrong = (lower, higher) if b < a else (higher, lower)
            rows.append(
                dict(
                    panel=r.panel,
                    seed=r.seed,
                    probe=r.probe,
                    where=r.where,
                    seconds=seconds,
                    left_cps=a,
                    right_cps=b,
                    g4_resolved=bool(abs(a - b) > r.half95),
                    correct=correct,
                    wrong=wrong,
                    undecided=ambiguous,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "wipe_detection.csv", index=False, float_format="%.10g")
    print(
        frame[frame.panel == "dense_adjust"]
        .groupby(["where", "seconds"])[["correct", "wrong", "undecided"]]
        .mean()
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--wipes",
        action="store_true",
        help="Compare final observations of the left and right wipes",
    )
    args = p.parse_args()
    if args.wipes:
        distinguish_wipes(args.output)
    else:
        run(args.output)
