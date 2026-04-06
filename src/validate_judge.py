"""Compare judge predictions to ground truth fidelity vectors."""

import numpy as np
import pandas as pd
from scipy import stats


SCALAR_METRICS = ["embedding_distance", "jsd", "pos_delta_sum", "emotion_delta_sum"]


def compare(ground_truth_df: pd.DataFrame, judge_df: pd.DataFrame) -> dict:
    """Compare judge predictions to ground truth.

    Both DataFrames must have columns: essay_id and the four scalar metrics.

    Returns dict with overall per-metric MAE and Pearson r.
    """
    merged = ground_truth_df.merge(
        judge_df,
        on="essay_id",
        suffixes=("_gt", "_judge"),
    )

    results: dict = {"n_compared": len(merged), "per_metric": {}}

    for metric in SCALAR_METRICS:
        gt = merged[f"{metric}_gt"].values
        pred = merged[f"{metric}_judge"].values
        mae = float(np.mean(np.abs(gt - pred)))

        if len(gt) > 2 and np.std(gt) > 1e-12 and np.std(pred) > 1e-12:
            r, p = stats.pearsonr(gt, pred)
        else:
            r, p = 0.0, 1.0

        results["per_metric"][metric] = {
            "mae": mae,
            "pearson_r": float(r),
            "pearson_p": float(p),
            "gt_mean": float(np.mean(gt)),
            "gt_std": float(np.std(gt)),
            "judge_mean": float(np.mean(pred)),
            "judge_std": float(np.std(pred)),
        }

    return results


def format_report(results: dict) -> str:
    """Format comparison results as a readable text report."""
    lines = []
    lines.append("=" * 80)
    lines.append("JUDGE VALIDATION REPORT")
    lines.append("=" * 80)
    lines.append(f"\nTotal essay pairs compared: {results['n_compared']}\n")

    lines.append("-" * 80)
    lines.append(f"{'Metric':<25s} {'MAE':>10s} {'Pearson r':>10s} {'p-value':>10s} "
                 f"{'GT mean':>10s} {'GT std':>10s} {'Judge mean':>12s} {'Judge std':>11s}")
    lines.append("-" * 80)
    for metric, vals in results["per_metric"].items():
        lines.append(
            f"{metric:<25s} {vals['mae']:>10.6f} {vals['pearson_r']:>10.4f} "
            f"{vals['pearson_p']:>10.4f} {vals['gt_mean']:>10.6f} {vals['gt_std']:>10.6f} "
            f"{vals['judge_mean']:>12.6f} {vals['judge_std']:>11.6f}"
        )

    lines.append("")
    return "\n".join(lines)
