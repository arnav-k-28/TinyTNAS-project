import argparse
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from ModelBank import BuildModelwithSpecs, CheckFeasible, ModelTraning, has_valid_profile


CANDIDATES = ((8, 3), (10, 3), (12, 1))
HARDWARE_LIMITS = {"ram": 20 * 1024, "flash": 64 * 1024, "macc": 60_000}
EARLY_EPOCHS = 4
FULL_EPOCHS = 20


def evaluate_candidates(train_ds, seed):
    scores = {}
    skipped = {}
    for k, c in CANDIDATES:
        tf.keras.backend.clear_session()
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        print(f"\nEvaluating k={k}, c={c}, seed={seed}")
        model, ram, flash, macc = BuildModelwithSpecs(
            k=k, c=c, num_class=5, ds=train_ds,
            input_shape=train_ds[0].shape[1:], learning_rate=0.001, lossf=0,
            ram_limit=HARDWARE_LIMITS["ram"],
        )
        specs = {"ram": ram, "flash": flash, "macc": macc}
        if not has_valid_profile(specs):
            skipped[k, c] = f"Profile unavailable ({specs})"
            continue
        if not CheckFeasible(HARDWARE_LIMITS, specs):
            skipped[k, c] = f"Infeasible ({specs})"
            continue

        history = []
        full_peak = ModelTraning(
            model, train_ds, val_ds=None, epochs=FULL_EPOCHS,
            validation_history=history,
        )
        early_peak = np.around(np.amax(history[:EARLY_EPOCHS]), decimals=3)
        scores[k, c] = (early_peak, full_peak)
    return scores, skipped


def print_comparison(seed, scores, skipped):
    early_label = f"Peak through {EARLY_EPOCHS}"
    full_label = f"Peak through {FULL_EPOCHS}"
    print(f"\nCandidate comparison, seed {seed}")
    print(f"{'k':>4} {'c':>4} {early_label:>16} {'Rank':>5} {full_label:>16} {'Rank':>5}  Status")
    for k, c in CANDIDATES:
        if (k, c) in skipped:
            print(f"{k:>4} {c:>4} {'N/A':>16} {'-':>5} {'N/A':>16} {'-':>5}  {skipped[k, c]}")
            continue
        early_peak, full_peak = scores[k, c]
        early_rank = 1 + sum(other_early > early_peak for other_early, _ in scores.values())
        full_rank = 1 + sum(other_full > full_peak for _, other_full in scores.values())
        print(f"{k:>4} {c:>4} {early_peak:>16.2%} {early_rank:>5} {full_peak:>16.2%} {full_rank:>5}")


def main():
    parser = argparse.ArgumentParser(description="Compare MIT-BIH candidate rankings at 4 and 20 epochs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Random seeds to run (default: 0)")
    args = parser.parse_args()

    dataset_path = Path(__file__).resolve().parent / "all_datasets" / "train_data_mitbih.npz"
    with np.load(dataset_path) as data:
        train_ds = (data["features"], data["labels"])

    comparisons = [(seed, *evaluate_candidates(train_ds, seed)) for seed in args.seeds]
    for seed, scores, skipped in comparisons:
        print_comparison(seed, scores, skipped)


if __name__ == "__main__":
    main()
