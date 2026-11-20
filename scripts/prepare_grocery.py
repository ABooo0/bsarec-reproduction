"""Build a Grocery evaluation copy with 99 distinct negatives per interaction."""

import ast
import csv
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA_ROOT / "Grocery_and_Gourmet_Food"
OUTPUT = DATA_ROOT / "Grocery_TopK"


def main():
    known_items = defaultdict(set)
    catalog = set()
    for filename in ("train.csv", "dev.csv", "test.csv"):
        with (SOURCE / filename).open(newline="", encoding="utf-8") as source_file:
            for row in csv.DictReader(source_file, delimiter="\t"):
                item = int(row["item_id"])
                known_items[row["user_id"]].add(item)
                catalog.add(item)
    sorted_catalog = sorted(catalog)

    OUTPUT.mkdir(exist_ok=True)
    copyfile(SOURCE / "train.csv", OUTPUT / "train.csv.tmp")
    (OUTPUT / "train.csv.tmp").replace(OUTPUT / "train.csv")

    for phase, seed in (("dev", 10001), ("test", 10002)):
        rng = np.random.default_rng(seed)
        repaired_rows = 0
        temporary = OUTPUT / f"{phase}.csv.tmp"
        with (SOURCE / f"{phase}.csv").open(newline="", encoding="utf-8") as source_file, \
                temporary.open("w", newline="", encoding="utf-8") as target_file:
            rows = csv.DictReader(source_file, delimiter="\t")
            output = csv.DictWriter(target_file, rows.fieldnames, delimiter="\t", lineterminator="\n")
            output.writeheader()
            for row in rows:
                candidates = ast.literal_eval(row["neg_items"])
                distinct = list(dict.fromkeys(candidates))
                if len(distinct) < 99:
                    excluded = known_items[row["user_id"]] | set(distinct)
                    eligible = [item for item in sorted_catalog if item not in excluded]
                    replacement = rng.choice(eligible, size=99 - len(distinct), replace=False)
                    row["neg_items"] = str(distinct + replacement.tolist())
                    repaired_rows += 1
                output.writerow(row)
        temporary.replace(OUTPUT / f"{phase}.csv")
        print(f"{phase}: repaired {repaired_rows} rows")
    (OUTPUT / "SeqReader.pkl").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
