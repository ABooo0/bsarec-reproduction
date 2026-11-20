"""Verify the 24 formal runs and summarize paired frequency-branch effects."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from run_experiments import DATASETS, MODELS, ROOT, SEEDS


KEYS = ["user_id", "item_id", "time", "history_length"]
LABELS = (*MODELS, "BSARec-Off")
METRICS = ["HR@10", "NDCG@10"]


def read_result(directory, dataset, label, seed, dataset_audit, selected):
    run = directory / f"{dataset}-{label}-{seed}"
    command = json.loads((run / "command.json").read_text(encoding="utf-8"))
    split_hashes = {phase: details["file_sha256"] for phase, details in dataset_audit["phases"].items()}
    if command["data_sha256"] != split_hashes:
        raise ValueError(f"Data mismatch in {run.name}")
    model = "BSARec" if label == "BSARec-Off" else label
    required = {**selected[dataset][model], "model_name": model, "dataset": dataset, "random_seed": seed}
    if label == "BSARec-Off":
        required["alpha"] = 0.0
    if any(command["options"].get(key) != value for key, value in required.items()):
        raise ValueError(f"Options mismatch in {run.name}")

    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(run / "ranks.csv")
    if len(rows) != dataset_audit["phases"]["test"]["eligible_sequences"]:
        raise ValueError(f"Wrong number of predictions in {run.name}")
    if rows.duplicated(KEYS).any() or not rows["target_rank"].between(1, 100).all():
        raise ValueError(f"Nonunique examples or invalid ranks in {run.name}")
    rows["HR@10"] = (rows["target_rank"] <= 10).astype(float)
    rows["NDCG@10"] = rows["HR@10"] / np.log2(rows["target_rank"] + 1)
    for metric in METRICS:
        np.testing.assert_allclose(rows[metric].mean(), metrics["test"][metric], rtol=0, atol=1e-12)
    return rows, metrics


def build_results(directory, audit, selected):
    individual, group_rows = [], []
    for dataset in DATASETS:
        anchor = None
        bound_short, bound_medium = audit[dataset]["history_group_bounds"]
        for seed in SEEDS:
            by_model = {}
            for label in LABELS:
                rows, metrics = read_result(directory, dataset, label, seed, audit[dataset], selected)
                if anchor is None:
                    anchor = rows[KEYS]
                pd.testing.assert_frame_equal(anchor, rows[KEYS])
                by_model[label] = rows
                scores = {f"{phase}_{metric}": metrics[phase][metric] for phase in ("dev", "test") for metric in METRICS}
                individual.append({"dataset": dataset, "model": label, "seed": seed, **scores})

            full, off = by_model["BSARec"], by_model["BSARec-Off"]
            history = full["history_length"]
            groups = {
                "All": history > 0,
                "Short": history <= bound_short,
                "Medium": (history > bound_short) & (history <= bound_medium),
                "Long": history > bound_medium,
            }
            if sum(int(group.sum()) for name, group in groups.items() if name != "All") != len(full):
                raise ValueError(f"History groups fail to account for the data in {dataset}")
            for name, mask in groups.items():
                if not mask.any():
                    raise ValueError(f"Empty test group for {dataset}: {name}")
                group_rows.append({
                    "dataset": dataset, "group": name, "seed": seed,
                    "examples": int(mask.sum()), "users": int(full.loc[mask, "user_id"].nunique()),
                    "fraction_history_over_50": float((history[mask] > 50).mean()),
                    "delta_HR@10": (full.loc[mask, "HR@10"] - off.loc[mask, "HR@10"]).mean(),
                    "delta_NDCG@10": (full.loc[mask, "NDCG@10"] - off.loc[mask, "NDCG@10"]).mean(),
                })
    return pd.DataFrame(individual), pd.DataFrame(group_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "course_runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    audit_path = args.runs / "data_audit.json"
    config_path = args.runs / "selected_configs.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    selected = json.loads(config_path.read_text(encoding="utf-8"))
    runs, effects = build_results(args.runs / "final", audit, selected)
    args.output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output / "per_seed.csv", index=False)
    effects.to_csv(args.output / "paired_effects.csv", index=False)
    overall = runs.groupby(["dataset", "model"], sort=False).agg(
        seeds=("seed", "size"), hr_mean=("test_HR@10", "mean"), hr_sd=("test_HR@10", "std"),
        ndcg_mean=("test_NDCG@10", "mean"), ndcg_sd=("test_NDCG@10", "std"),
    )
    overall.to_csv(args.output / "overall.csv")
    grouped = effects.groupby(["dataset", "group"], sort=False).agg(
        examples=("examples", "first"), users=("users", "first"),
        fraction_history_over_50=("fraction_history_over_50", "first"),
        seeds=("seed", "size"), hr_mean=("delta_HR@10", "mean"), hr_sd=("delta_HR@10", "std"),
        ndcg_mean=("delta_NDCG@10", "mean"), ndcg_sd=("delta_NDCG@10", "std"),
    )
    grouped.to_csv(args.output / "group_effects.csv")
    copyfile(audit_path, args.output / "data_audit.json")
    copyfile(config_path, args.output / "selected_configs.json")
    print(overall.to_string())
    print(grouped.to_string())


if __name__ == "__main__":
    main()
