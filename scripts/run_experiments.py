"""Run the BSARec course experiments through ReChorus's normal entry point."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Grocery_TopK", "ML_1MTOPK")
MODELS = ("SASRec", "GRU4Rec", "BSARec")
SEEDS = (2026, 2027, 2028)
CONFIGS = {
    "SASRec": [dict(num_layers=1, num_heads=1, lr=rate, l2=1e-6) for rate in (1e-4, 1e-3)],
    "GRU4Rec": [dict(hidden_size=100, lr=rate, l2=1e-4) for rate in (1e-3, 5e-4)],
    "BSARec": [dict(num_layers=2, num_heads=4, lr=5e-4, l2=0, dropout=0.5, alpha=alpha)
               for alpha in (0.3, 0.7)],
}
MEASURED_ENTRY = (
    "import runpy, torch; runpy.run_path('main.py', run_name='__main__'); "
    "print('CUDA peak allocated MiB:', round(torch.cuda.max_memory_allocated() / 2**20, 1))"
)


def model_options(model, dataset, index=0):
    options = CONFIGS[model][index].copy()
    if model == "BSARec":
        options["cutoff"] = 5 if dataset == "Grocery_TopK" else 9
    return options


def execute(destination, dataset, model, seed, options, epochs, gpu, test):
    checkpoint = destination / "model.pt"
    metrics = destination / "metrics.json"
    ranks = destination / "ranks.csv"
    manifest = destination / "command.json"
    run_args = dict(
        dataset=dataset, model_name=model, path=(ROOT / "data").as_posix(), gpu=gpu,
        random_seed=seed, epoch=epochs, early_stop=5, batch_size=512, eval_batch_size=512,
        num_workers=0, buffer=0, emb_size=64, history_max=50, topk=10, main_metric="NDCG@10",
        save_final_results=0, eval_test=int(test), log_file=(destination / "framework.log").as_posix(),
        model_path=checkpoint.as_posix(), result_json=metrics.as_posix(), **options,
    )
    if test:
        run_args["test_rank_csv"] = ranks.as_posix()
    command = [sys.executable, "-X", "utf8", "-c", MEASURED_ENTRY]
    for key, value in run_args.items():
        command.extend((f"--{key}", str(value)))
    splits = {}
    for phase in ("train", "dev", "test"):
        with (ROOT / "data" / dataset / f"{phase}.csv").open("rb") as stream:
            splits[phase] = hashlib.file_digest(stream, "sha256").hexdigest()

    if manifest.exists() and metrics.exists() and checkpoint.exists() and (not test or ranks.exists()):
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["options"] != run_args or previous.get("data_sha256") != splits:
            raise ValueError(f"A finished run has different options or inputs in {destination}")
        print(f"Already finished: {destination.name}", flush=True)
        return json.loads(metrics.read_text(encoding="utf-8"))

    print(f"Running: {destination.name}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    for incomplete_output in (metrics, ranks):
        incomplete_output.unlink(missing_ok=True)
    details = {"cwd": str(ROOT / "src"), "command": command, "options": run_args, "data_sha256": splits}
    manifest.write_text(json.dumps(details, indent=2), encoding="utf-8")
    with (destination / "console.log").open("w", encoding="utf-8") as output:
        subprocess.run(command, cwd=ROOT / "src", stdout=output, stderr=subprocess.STDOUT, check=True)
    result = json.loads(metrics.read_text(encoding="utf-8"))
    print(f"Finished: {destination.name} {result}", flush=True)
    return result


def evaluate_dataset(output, dataset, seed, labels, selected, gpu):
    for label in labels:
        model = "BSARec" if label == "BSARec-Off" else label
        options = model_options(model, dataset) if selected is None else selected[dataset][model].copy()
        if label == "BSARec-Off":
            options["alpha"] = 0.0
        name = f"{dataset}-{label}-{seed}"
        execute(output / name, dataset, model, seed, options, 1 if selected is None else 25, gpu, test=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "tune", "final"))
    parser.add_argument("--runs", type=Path, default=ROOT / "course_runs")
    parser.add_argument("--gpu", default="0", help="CUDA device index, or an empty string for CPU")
    parser.add_argument("--dataset-jobs", type=int, choices=(1, 2),
                        help="Concurrent datasets per seed in smoke or final mode; defaults to two for formal CUDA runs")
    parser.add_argument("--dataset", choices=DATASETS, help="Run a single dataset in smoke mode")
    parser.add_argument("--model", choices=(*MODELS, "BSARec-Off"), help="Run one model in smoke mode")
    args = parser.parse_args()
    if args.phase != "smoke" and (args.dataset or args.model):
        parser.error("Dataset and model filters are only available in smoke mode")
    root = args.runs.resolve()
    output = root / args.phase
    selected_path = root / "selected_configs.json"

    if args.phase == "tune":
        selected = {}
        for dataset in DATASETS:
            selected[dataset] = {}
            for model in MODELS:
                trials = []
                for index in range(len(CONFIGS[model])):
                    options = model_options(model, dataset, index)
                    name = f"{dataset}-{model}-{index}"
                    metrics = execute(output / name, dataset, model, SEEDS[0], options, 8, args.gpu, test=False)
                    trials.append((metrics["dev"]["NDCG@10"], options))
                selected[dataset][model] = max(trials, key=lambda trial: trial[0])[1]
        selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
        return

    smoke = args.phase == "smoke"
    selected = None if smoke else json.loads(selected_path.read_text(encoding="utf-8"))
    datasets = (args.dataset,) if args.dataset else DATASETS
    labels = (args.model,) if args.model else (*MODELS, "BSARec-Off")
    workers = args.dataset_jobs or (2 if not smoke and args.gpu else 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for seed in SEEDS[:1] if smoke else SEEDS:
            tasks = [pool.submit(evaluate_dataset, output, dataset, seed, labels, selected, args.gpu) for dataset in datasets]
            for task in tasks:
                task.result()


if __name__ == "__main__":
    main()
