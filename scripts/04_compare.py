#!/usr/bin/env python3
"""Compare judge predictions to ground truth and produce a validation report."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validate_judge import compare, format_report, SCALAR_METRICS


def main():
    parser = argparse.ArgumentParser(description="Compare judge predictions to ground truth")
    parser.add_argument("--ground-truth", default="outputs/ground_truth.csv")
    parser.add_argument("--predictions", default="outputs/judge_predictions.csv")
    parser.add_argument("--output", default="outputs/validation_report.txt")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    gt_path = str(project_root / args.ground_truth)
    pred_path = str(project_root / args.predictions)
    output_path = str(project_root / args.output)

    print("Loading ground truth and judge predictions...")
    gt_df = pd.read_csv(gt_path)
    pred_df = pd.read_csv(pred_path)

    # Only compare essays present in both
    common_ids = set(gt_df["essay_id"]) & set(pred_df["essay_id"])
    print(f"Ground truth: {len(gt_df)} essays")
    print(f"Judge predictions: {len(pred_df)} essays")
    print(f"Common essays for comparison: {len(common_ids)}\n")

    gt_df = gt_df[gt_df["essay_id"].isin(common_ids)]
    pred_df = pred_df[pred_df["essay_id"].isin(common_ids)]

    results = compare(gt_df, pred_df)
    report = format_report(results)

    findings = generate_findings(results)
    full_report = report + "\n" + findings

    print(full_report)

    with open(output_path, "w") as f:
        f.write(full_report)
    print(f"\nReport saved to {output_path}")


def generate_findings(results: dict) -> str:
    """Generate an interpretive findings section based on the results."""
    lines = []
    lines.append("=" * 80)
    lines.append("FINDINGS")
    lines.append("=" * 80)
    lines.append("")

    metrics = results["per_metric"]

    by_corr = sorted(metrics.items(), key=lambda x: abs(x[1]["pearson_r"]), reverse=True)
    best = by_corr[0]
    worst = by_corr[-1]

    lines.append("1. OVERALL CALIBRATION (judge mean / ground truth mean)")
    lines.append("")
    for name, vals in metrics.items():
        ratio = vals["judge_mean"] / vals["gt_mean"] if vals["gt_mean"] > 0 else float("inf")
        direction = "overestimates" if ratio > 1.2 else "underestimates" if ratio < 0.8 else "roughly matches"
        lines.append(f"   {name}: judge {direction} ground truth "
                     f"(judge={vals['judge_mean']:.4f}, gt={vals['gt_mean']:.4f}, ratio={ratio:.2f})")
    lines.append("")

    lines.append("2. CORRELATION ANALYSIS")
    lines.append("")
    lines.append(f"   Best tracked metric:  {best[0]} (r={best[1]['pearson_r']:.4f}, p={best[1]['pearson_p']:.4f})")
    lines.append(f"   Worst tracked metric: {worst[0]} (r={worst[1]['pearson_r']:.4f}, p={worst[1]['pearson_p']:.4f})")
    lines.append("")

    sig_count = sum(1 for _, v in metrics.items() if v["pearson_p"] < 0.05)
    lines.append(f"   Metrics with significant correlation (p<0.05): {sig_count}/4")
    lines.append("")

    lines.append("3. VARIANCE ANALYSIS")
    lines.append("")
    for name, vals in metrics.items():
        std_ratio = vals["judge_std"] / vals["gt_std"] if vals["gt_std"] > 0 else float("inf")
        lines.append(f"   {name}: judge_std={vals['judge_std']:.4f}, gt_std={vals['gt_std']:.4f} "
                     f"(ratio={std_ratio:.2f})")
    lines.append("")

    lines.append("4. INTERPRETATION")
    lines.append("")

    avg_r = sum(abs(v["pearson_r"]) for v in metrics.values()) / len(metrics)
    avg_mae_ratio = sum(
        v["mae"] / v["gt_mean"] if v["gt_mean"] > 0 else 0
        for v in metrics.values()
    ) / len(metrics)

    if avg_r > 0.5:
        lines.append("   The judge shows moderate-to-strong correlation with ground truth,")
        lines.append("   suggesting it can meaningfully track human revision patterns from")
        lines.append("   the draft and feedback alone.")
    elif avg_r > 0.2:
        lines.append("   The judge shows weak-to-moderate correlation with ground truth.")
        lines.append("   It captures some signal about per-essay variation but is not yet")
        lines.append("   reliable for fine-grained prediction.")
    else:
        lines.append("   The judge shows weak correlation with ground truth. It struggles to")
        lines.append("   predict per-essay variation in revision metrics from the draft and")
        lines.append("   feedback alone.")

    lines.append("")
    lines.append(f"   Average |r| across metrics: {avg_r:.4f}")
    lines.append(f"   Average MAE/mean ratio:     {avg_mae_ratio:.4f}")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
