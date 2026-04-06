#!/usr/bin/env python3
"""Load the ArgRewrite dataset and print summary statistics."""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.load_data import load_argrewrite


def main():
    parser = argparse.ArgumentParser(description="Load and inspect ArgRewrite dataset")
    parser.add_argument(
        "--data-dir",
        default="data/ArgRewrite-main/dataset",
        help="Path to ArgRewrite dataset directory",
    )
    args = parser.parse_args()

    data_dir = str(Path(__file__).resolve().parent.parent / args.data_dir)
    print(f"Loading data from: {data_dir}")

    df = load_argrewrite(data_dir)

    print(f"\n{'=' * 60}")
    print(f"DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total essays: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nEssays per condition (task_type):")
    print(df["task_type"].value_counts().sort_index().to_string())

    print(f"\nText length statistics (characters):")
    for col in ["d1_text", "d2_text"]:
        lengths = df[col].str.len()
        print(f"  {col}: mean={lengths.mean():.0f}, min={lengths.min()}, max={lengths.max()}")

    print(f"\nFeedback availability: {(df['feedback_text'].str.len() > 0).sum()}/{len(df)} essays")

    print(f"\nSample essay (ID={df.iloc[0]['essay_id']}):")
    print(f"  D1 preview: {df.iloc[0]['d1_text'][:200]}...")
    print(f"  D2 preview: {df.iloc[0]['d2_text'][:200]}...")
    if df.iloc[0]["feedback_text"]:
        print(f"  Feedback preview: {df.iloc[0]['feedback_text'][:200]}...")

    print(f"\nAll essay IDs: {sorted(df['essay_id'].tolist())}")


if __name__ == "__main__":
    main()
