#!/usr/bin/env python3
"""Build the classifier sequence table without descriptors.

Positive rows are the unique SequenceCraft oligos with k_obs > 1e-7.
One thousand negatives are random DNA. Lengths are drawn with replacement
from the positive lengths, then each sequence is drawn uniformly from
A, T, C, G. Both draws use random.seed(42). The 80/20 split is stratified
with random_state=42.

The resulting rows match the sequence column and the target labels of
data/X_train.csv, data/X_test.csv, data/y_train.csv, and data/y_test.csv.
Those files also store DNABERT-2 embeddings; this script does not.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
SEQUENCECRAFT = REPO_ROOT / "Data" / "Sequence_Craft" / "SequenceCraft_dataset.csv"
DATA_DIR = BASE / "data"
N_NEGATIVES = 1000
SEED = 42
KOBS_MIN = 1e-7
ALPHABET = ["A", "T", "C", "G"]


def load_positives(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=["e", "kobs"])
    data = data.drop_duplicates(subset="e").dropna()
    data = data.rename(columns={"e": "sequence", "kobs": "target"})
    data["target"] = (data["target"] > KOBS_MIN).astype(int)
    data = data[data["target"] == 1].reset_index(drop=True)
    return data


def generate_negatives(positives: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    random.seed(seed)
    lengths = [len(sequence) for sequence in positives["sequence"]]
    sampled_lengths = random.choices(lengths, k=n)
    sequences = [
        "".join(random.choices(ALPHABET, k=length)) for length in sampled_lengths
    ]
    return pd.DataFrame({"sequence": sequences, "target": 0})


def main() -> None:
    positives = load_positives(SEQUENCECRAFT)
    negatives = generate_negatives(positives, N_NEGATIVES, SEED)
    sequences = pd.concat([positives, negatives], ignore_index=True)

    features = sequences.drop(columns="target")
    labels = sequences["target"]
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )
    train = train_x.copy()
    train["target"] = train_y.to_numpy()
    test = test_x.copy()
    test["target"] = test_y.to_numpy()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sequences.to_csv(DATA_DIR / "classifier_sequences.csv", index=False)
    train.to_csv(DATA_DIR / "classifier_sequences_train.csv", index=False)
    test.to_csv(DATA_DIR / "classifier_sequences_test.csv", index=False)
    print(
        f"positives {int((sequences.target == 1).sum())} "
        f"negatives {int((sequences.target == 0).sum())} "
        f"train {len(train)} test {len(test)}"
    )


if __name__ == "__main__":
    main()
