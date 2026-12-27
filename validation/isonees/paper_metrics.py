"""Summarize net changes and paired contact effects from the multisite study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from multisite_analysis import halfwidth, reference_rates
from multisite_layout import MONITORS, SEEDS


def placement_contrast(path):
    """Placement after disturbed contact minus placement after nominal contact at P."""
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"].tolist()
        mean, batches = reference_rates(data)
    indices = [
        labels.index(f"{branch}/{stage}")
        for branch in ("contact", "nominal")
        for stage in ("shield", "stored")
    ]
    p = MONITORS.index("P")
    weights = np.array([1, -1, -1, 1])
    return mean[indices, p] @ weights, batches[:, indices, p] @ weights


def report(folder):
    net = pd.read_csv(folder / "summary.csv").query("comparison == 'net' and region == 'all'")
    net = net.set_index("site", verify_integrity=True).loc[list(SEEDS)]
    if not (net.mean_abs_g4 > 0).all():
        raise ValueError("net comparison requires a nonzero reference scale at each site")
    net["ratio_percent"] = 100 * net.mae / net.mean_abs_g4
    print(net[["n_exec", "mean_abs_g4", "mae", "ratio_percent"]].to_string())

    runs = pd.read_csv(folder / "executions.csv").set_index(
        ["site", "seed", "branch"], verify_integrity=True
    )
    changes = pd.read_csv(folder / "changes.csv").set_index(
        ["site", "seed", "branch", "comparison", "probe"], verify_integrity=True
    )
    pairs = [(site, seed) for site in ("A", "F") for seed in SEEDS[site]]
    print("\nFirst transfer (MBq) and changes (cps) in the four-room building")
    for branch in ("nominal", "contact"):
        keys = [(site, seed, branch) for site, seed in pairs]
        print(branch, "delivered", runs.loc[keys, "removed1_mbq"].mean())
        for operation, probe in (("wipe", "R"), ("wipe", "P"), ("screen", "P")):
            rows = changes.loc[[(*k, operation, probe) for k in keys], ["live", "geant4"]]
            if not np.isfinite(rows.to_numpy()).all():
                raise ValueError("missing or nonfinite rate in a matched pair")
            print(operation, probe, rows.mean().to_dict())

    for sites in ("AF", "B", "C"):
        diffs, batches = [], []
        for site in sites:
            for seed in SEEDS[site]:
                delta, batch = placement_contrast(folder / "reference" / f"{site}_{seed}.npz")
                keys = [(site, seed, b, "screen", "P") for b in ("contact", "nominal")]
                rows = changes.loc[keys, ["live", "geant4"]].to_numpy()
                diff = rows[0] - rows[1]
                if not np.isclose(diff[1], delta, atol=1e-7, rtol=0):
                    raise ValueError(f"reference and changes.csv disagree for {site}_{seed}")
                diffs.append(diff)
                batches.append(batch)
        estimates = np.array(diffs)
        widths = halfwidth(np.array(batches).T)
        resolved = np.count_nonzero(np.abs(estimates[:, 1]) > widths)
        print(
            sites,
            "P placement contrast (cps), RadInterAct and Geant4",
            estimates.mean(axis=0),
            "Geant4 95% half-width",
            halfwidth(np.mean(batches, axis=0)),
            "resolved",
            f"{resolved}/{len(diffs)}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
