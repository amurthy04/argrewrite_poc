#!/usr/bin/env python3
"""Run the LLM judge on all essay pairs and save predictions to CSV."""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.load_data import load_argrewrite
from src.judge import query_judge


def main():
    parser = argparse.ArgumentParser(description="Run LLM judge on essay pairs")
    parser.add_argument("--data-dir", default="data/ArgRewrite-main/dataset")
    parser.add_argument("--output", default="outputs/judge_predictions.csv")
    parser.add_argument("--model", default="claude-opus-4-6")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing partial output")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = str(project_root / args.data_dir)
    output_path = str(project_root / args.output)

    load_dotenv(project_root / ".env")
    client = anthropic.Anthropic()

    print("Loading dataset...")
    df = load_argrewrite(data_dir)
    print(f"Loaded {len(df)} essays.\n")

    # Skip essays with no feedback
    skipped = df[df["feedback_text"].str.len() == 0]["essay_id"].tolist()
    if skipped:
        print(f"WARNING: Skipping {len(skipped)} essays with empty feedback: {skipped}")
    eval_df = df[df["feedback_text"].str.len() > 0].reset_index(drop=True)
    print(f"Evaluating on {len(eval_df)} essays.\n")

    # Resume from partial output if requested
    done_ids: set = set()
    existing_records: list = []
    if args.resume and os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        done_ids = set(existing_df["essay_id"].tolist())
        existing_records = existing_df.to_dict("records")
        print(f"Resuming: {len(done_ids)} already completed.\n")

    records = list(existing_records)
    failures = 0

    for _, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc="Querying judge"):
        if row["essay_id"] in done_ids:
            continue

        try:
            result = query_judge(
                d1_text=row["d1_text"],
                feedback_text=row["feedback_text"],
                client=client,
                model=args.model,
            )
        except Exception as e:
            print(f"\n  Error on essay {row['essay_id']}: {e}")
            failures += 1
            time.sleep(2)
            continue

        if result is None:
            print(f"\n  Failed to parse response for essay {row['essay_id']}")
            failures += 1
            continue

        records.append({
            "essay_id": row["essay_id"],
            **result,
        })

        # Save incrementally every 10 essays
        if len(records) % 10 == 0:
            pd.DataFrame(records).to_csv(output_path, index=False)

    # Final save
    results_df = pd.DataFrame(records)
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved {len(results_df)} judge predictions to {output_path}")
    print(f"Failures: {failures}")


if __name__ == "__main__":
    main()
