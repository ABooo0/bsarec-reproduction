"""Verify prepared Top-K data and record validation-derived history groups."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np

from run_experiments import DATASETS, ROOT

sys.path.insert(0, str(ROOT / "src"))
from helpers.SeqReader import SeqReader
from models.BaseModel import SequentialModel


def audit_dataset(name):
    corpus = SeqReader(SimpleNamespace(path=str(ROOT / "data"), dataset=name, sep="\t"))
    model = SimpleNamespace(buffer=0, history_max=50, test_all=False)
    catalog = set(corpus.all_df["item_id"])
    phases = {}
    for phase in ("train", "dev", "test"):
        frame = corpus.data_df[phase]
        path = ROOT / "data" / name / f"{phase}.csv"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if phase != "train":
            for user, negatives in zip(frame["user_id"], frame["neg_items"]):
                candidates = set(negatives)
                known = corpus.train_clicked_set[user] | corpus.residual_clicked_set[user]
                if len(negatives) != 99 or len(candidates) != 99 or candidates & known or candidates - catalog:
                    raise ValueError(f"Invalid candidates for {name}/{phase}, user {user}")

        dataset = SequentialModel.Dataset(model, corpus, phase)
        if phase == "train":
            dataset.data["neg_items"] = [[]] * len(dataset)
        indices = np.linspace(0, len(dataset) - 1, num=min(50, len(dataset)), dtype=int)
        for index in indices:
            feed = dataset[index]
            position = dataset.data["position"][index]
            timestamp = dataset.data["time"][index]
            history = corpus.user_his[feed["user_id"]]
            if history[position] != (feed["item_id"][0], timestamp):
                raise ValueError(f"Sequence position does not match the target in {name}/{phase}")
            expected_items = [item for item, _ in history[max(0, position - model.history_max):position]]
            if feed["history_items"].tolist() != expected_items or (feed["history_times"] > timestamp).any():
                raise ValueError(f"History contains unexpected interactions in {name}/{phase}")

        phases[phase] = {
            "interactions": len(frame), "eligible_sequences": len(dataset),
            "users": int(frame["user_id"].nunique()), "items": int(frame["item_id"].nunique()),
            "timestamp_min": int(frame["time"].min()), "timestamp_max": int(frame["time"].max()),
            "histories_checked": len(indices), "file_sha256": digest,
        }

    validation_lengths = corpus.data_df["dev"]["position"].loc[lambda values: values > 0]
    bounds = validation_lengths.quantile([1 / 3, 2 / 3], interpolation="nearest").astype(int).tolist()
    if bounds[0] >= bounds[1]:
        raise ValueError(f"Validation quantiles do not separate three groups for {name}")
    return {"users": int(corpus.n_users - 1), "items": int(corpus.n_items - 1), "phases": phases,
            "history_group_bounds": bounds}


def main():
    audit = {dataset: audit_dataset(dataset) for dataset in DATASETS}
    output = ROOT / "course_runs" / "data_audit.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
