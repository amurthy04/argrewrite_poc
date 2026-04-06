#!/usr/bin/env python3
"""Compute ground-truth fidelity vectors for all essay pairs and save to CSV."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.load_data import load_argrewrite
from src.metrics import compute_vector, POS_TAGS, NRC_CATEGORIES
from src.human_reference import compute_reference_distribution, print_summary


def main():
    parser = argparse.ArgumentParser(description="Compute ground-truth fidelity vectors")
    parser.add_argument("--data-dir", default="data/ArgRewrite-main/dataset")
    parser.add_argument("--output", default="outputs/ground_truth.csv")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / args.data_dir)
    output_path = str(project_root / args.output)

    print("Loading dataset...")
    df = load_argrewrite(data_dir)
    print(f"Loaded {len(df)} essay pairs.\n")

    print("Computing fidelity vectors for all pairs...")
    vectors_df, summary = compute_reference_distribution(df)

    # Save full vectors
    vectors_df.to_csv(output_path, index=False)
    print(f"\nSaved ground truth vectors to {output_path}")

    # Print summary
    print_summary(summary)

    # Sanity check: print overall statistics
    print("\n" + "=" * 80)
    print("SANITY CHECK — overall metric ranges")
    print("=" * 80)
    for col in ["embedding_distance", "jsd", "pos_delta_sum", "emotion_delta_sum"]:
        mean = vectors_df[col].mean()
        std = vectors_df[col].std()
        mn = vectors_df[col].min()
        mx = vectors_df[col].max()
        print(f"  {col}: mean={mean:.6f}, std={std:.6f}, min={mn:.6f}, max={mx:.6f}")


if __name__ == "__main__":
    main()
