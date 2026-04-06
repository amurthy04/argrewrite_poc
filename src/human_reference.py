"""Compute human reference distributions from the ArgRewrite dataset."""

import pandas as pd
from tqdm import tqdm

from src.metrics import compute_vector, POS_TAGS, NRC_CATEGORIES


def compute_reference_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute fidelity vectors for all rows and aggregate by task_type.

    Args:
        df: DataFrame from load_argrewrite() with d1_text, d2_text, task_type columns.

    Returns:
        DataFrame with per-task-type mean and std for each scalar metric,
        plus an 'all' row for the full dataset.
    """
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing fidelity vectors"):
        vec = compute_vector(row["d1_text"], row["d2_text"])
        rec = {
            "essay_id": row["essay_id"],
            "task_type": row["task_type"],
            "embedding_distance": vec["embedding_distance"],
            "jsd": vec["jsd"],
            "pos_delta_sum": vec["pos_delta_sum"],
            "emotion_delta_sum": vec["emotion_delta_sum"],
        }
        # Flatten POS deltas
        for tag in POS_TAGS:
            rec[f"pos_{tag}"] = vec["pos_deltas"].get(tag, 0.0)
        # Flatten emotion deltas
        for cat in NRC_CATEGORIES:
            rec[f"emo_{cat}"] = vec["emotion_deltas"].get(cat, 0.0)
        records.append(rec)

    vectors_df = pd.DataFrame(records)

    # Aggregate by task_type
    scalar_cols = ["embedding_distance", "jsd", "pos_delta_sum", "emotion_delta_sum"]
    agg_funcs = {col: ["mean", "std", "count"] for col in scalar_cols}

    grouped = vectors_df.groupby("task_type").agg(agg_funcs)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]

    # Add overall row
    overall = vectors_df[scalar_cols].agg(["mean", "std"]).T
    overall.columns = ["mean", "std"]
    overall["count"] = len(vectors_df)
    overall_row = {}
    for col in scalar_cols:
        overall_row[f"{col}_mean"] = overall.loc[col, "mean"]
        overall_row[f"{col}_std"] = overall.loc[col, "std"]
        overall_row[f"{col}_count"] = int(overall.loc[col, "count"])
    overall_df = pd.DataFrame([overall_row], index=["all"])
    overall_df.index.name = "task_type"

    summary = pd.concat([grouped, overall_df])

    return vectors_df, summary


def print_summary(summary: pd.DataFrame) -> None:
    """Print a readable summary table."""
    scalar_cols = ["embedding_distance", "jsd", "pos_delta_sum", "emotion_delta_sum"]
    print("\n" + "=" * 80)
    print("HUMAN REFERENCE DISTRIBUTION — Per Task Type")
    print("=" * 80)

    for metric in scalar_cols:
        print(f"\n--- {metric} ---")
        for idx in summary.index:
            mean = summary.loc[idx, f"{metric}_mean"]
            std = summary.loc[idx, f"{metric}_std"]
            count = summary.loc[idx, f"{metric}_count"]
            print(f"  {idx:>6s}:  mean={mean:.6f}  std={std:.6f}  (n={int(count)})")
    print()
