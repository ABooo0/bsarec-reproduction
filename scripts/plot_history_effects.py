"""Plot paired changes in test NDCG@10 by history group on both datasets."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from run_experiments import DATASETS, ROOT, SEEDS


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
})

GROUPS = ("Short", "Medium", "Long")
TITLES = ("Amazon Grocery", "MovieLens-1M")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    audit = json.loads((args.results / "data_audit.json").read_text(encoding="utf-8"))
    effects = pd.read_csv(args.results / "paired_effects.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.205, 3.031), sharey=True, layout="constrained")  # 183 × 77 mm
    for panel, ax, dataset, title in zip("ab", axes, DATASETS, TITLES):
        subset = effects.loc[effects["dataset"].eq(dataset)]
        seed_values = subset.pivot(index="group", columns="seed", values="delta_NDCG@10").loc[list(GROUPS), list(SEEDS)]
        if seed_values.isna().any().any():
            raise ValueError(f"Missing seed values in {dataset}")
        seed_values = 100 * seed_values.to_numpy()
        means = seed_values.mean(axis=1)
        sds = seed_values.std(axis=1, ddof=1)
        x = np.arange(len(GROUPS))
        for index, offset in enumerate((-0.09, 0, 0.09)):
            ax.scatter(x + offset, seed_values[:, index], s=14, color="#85939C", alpha=0.65, zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="o", color="#176582", lw=1.2, ms=5, capsize=3, zorder=3)
        ax.axhline(0, color="#27343B", linestyle=(0, (3, 3)), linewidth=0.8)
        ax.grid(axis="y", color="#E2E8EB", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        short, medium = audit[dataset]["history_group_bounds"]
        intervals = (f"≤{short}", f"{short + 1}–{medium}", f"≥{medium + 1}")
        counts = subset.loc[subset["seed"].eq(SEEDS[0])].set_index("group").loc[list(GROUPS), "examples"]
        labels = [f"{group} ({interval})\nn = {count:,}" for group, interval, count in zip(GROUPS, intervals, counts)]
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.48, 2.48)
        ax.set_title(f"{panel}   {title}", loc="left", fontweight="bold", pad=7)
        ax.set_xlabel("Observed interactions before prediction", labelpad=7)

    axes[0].set_ylabel("Full − no frequency branch\nΔ NDCG@10 (percentage points)")
    outfile = args.results / "history_effects"
    fig.savefig(outfile.with_suffix(".svg"))
    fig.savefig(outfile.with_suffix(".pdf"))
    fig.savefig(outfile.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
