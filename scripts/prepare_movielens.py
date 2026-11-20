"""Prepare MovieLens-1M sequential Top-K data using ReChorus's notebook protocol."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm import tqdm


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
ARCHIVE_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
INTERACTION_COLUMNS = ["user_id", "item_id", "time"]
NEGATIVE_COUNT = 99


def read_positives(archive):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Unexpected MovieLens-1M archive checksum: {archive}")
    with ZipFile(archive) as zipped, zipped.open("ml-1m/ratings.dat") as stream:
        ratings = pd.read_csv(
            stream, sep="::", engine="python", names=[*INTERACTION_COLUMNS[:2], "rating", "time"],
            dtype={"user_id": str, "item_id": str},
        )
    positive = ratings.loc[ratings["rating"] >= 4, INTERACTION_COLUMNS]
    while True:
        users = positive.groupby("user_id")["item_id"].transform("size")
        items = positive.groupby("item_id")["user_id"].transform("size")
        filtered = positive.loc[(users >= 5) & (items >= 5)]
        if len(filtered) == len(positive):
            return filtered
        positive = filtered


def split_ratings(positive):
    # Fix the notebook's local calendar day to the course's time zone.
    dates = pd.to_datetime(positive["time"], unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.normalize()
    day = (dates - dates.min()).dt.days
    train_cutoff = int(day.max() * 0.8)
    dev_cutoff = int(day.max() * 0.9)
    train = positive.loc[day <= train_cutoff].copy()
    in_catalog = positive["user_id"].isin(train["user_id"]) & positive["item_id"].isin(train["item_id"])
    holdout = positive.loc[day > train_cutoff].sort_values("time")
    holdout_days = day.loc[holdout.index]
    eligible = in_catalog.loc[holdout.index]
    dev = holdout.loc[(holdout_days <= dev_cutoff) & eligible].copy()
    test = holdout.loc[(holdout_days > dev_cutoff) & eligible].copy()
    splits = {"train": train, "dev": dev, "test": test}
    for column in ("user_id", "item_id"):
        ids = {original: new for new, original in enumerate(sorted(train[column].unique()), start=1)}
        for split in splits.values():
            split[column] = split[column].map(ids)
    return splits


def add_candidates(splits):
    all_interactions = pd.concat(splits.values(), ignore_index=True)
    catalog = all_interactions["item_id"].unique()
    positives = all_interactions.groupby("user_id")["item_id"].agg(set).to_dict()
    for phase, seed in (("dev", 1), ("test", 2)):
        split = splits[phase]
        rng = np.random.RandomState(seed)
        draws = rng.choice(catalog, size=(len(split), NEGATIVE_COUNT))
        for user, row in tqdm(zip(split["user_id"], draws), total=len(split), desc=phase):
            excluded = positives[user].copy()
            if len(catalog) - len(excluded) < NEGATIVE_COUNT:
                raise ValueError(f"User {user} has fewer than {NEGATIVE_COUNT} eligible negatives")
            for index, item in enumerate(row):
                while item in excluded:
                    item = rng.choice(catalog)
                row[index] = item
                excluded.add(item)
        split["neg_items"] = draws.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA_ROOT / "MovieLens_1M" / "ml-1m.zip")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "ML_1MTOPK")
    args = parser.parse_args()

    splits = split_ratings(read_positives(args.archive))
    add_candidates(splits)
    args.output.mkdir(parents=True, exist_ok=True)
    for phase, split in splits.items():
        temporary = args.output / f"{phase}.csv.tmp"
        split.to_csv(temporary, sep="\t", index=False)
        temporary.replace(args.output / f"{phase}.csv")
        print(f"{phase}: {len(split)} interactions, {split.user_id.nunique()} users, {split.item_id.nunique()} items")
    (args.output / "SeqReader.pkl").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
