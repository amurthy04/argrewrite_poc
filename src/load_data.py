"""Load the ArgRewrite-v2 dataset into a pandas DataFrame."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd


def _build_condition_map(annotations_dir: str) -> dict[int, str]:
    """Map essay IDs to experimental conditions (A/B/C/D) by scanning annotation directories."""
    mapping: dict[int, str] = {}
    for cond in ["A", "B", "C", "D"]:
        d12 = os.path.join(annotations_dir, cond, "12")
        if not os.path.isdir(d12):
            continue
        for fname in os.listdir(d12):
            if fname.startswith("~$"):
                continue
            m = re.search(r"argrewrite_(\d+)", fname)
            if m:
                mapping[int(m.group(1))] = cond
    return mapping


def _read_essay(path: str) -> str:
    """Read an essay text file and strip trailing whitespace/blank lines."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def _read_feedback(path: str) -> str:
    """Read expert feedback from a .docx file. Returns empty string on failure."""
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs).strip()
    except Exception:
        return ""


def load_argrewrite(data_dir: str) -> pd.DataFrame:
    """Load ArgRewrite-v2 into a DataFrame.

    Args:
        data_dir: Path to the ArgRewrite-main/dataset directory.

    Returns:
        DataFrame with columns: essay_id, task_type, d1_text, d2_text, feedback_text
    """
    essays_dir = os.path.join(data_dir, "essays")
    annotations_dir = os.path.join(data_dir, "annotations")
    feedback_dir = os.path.join(data_dir, "meta-data", "ExpertFeedback")

    d1_dir = os.path.join(essays_dir, "Draft1")
    d2_dir = os.path.join(essays_dir, "Draft2")

    condition_map = _build_condition_map(annotations_dir)

    rows = []
    for fname in sorted(os.listdir(d1_dir)):
        m = re.search(r"argrewrite_(\d+)\.txt", fname)
        if not m:
            continue
        eid = int(m.group(1))

        d1_path = os.path.join(d1_dir, f"draft1_2018argrewrite_{eid}.txt")
        d2_path = os.path.join(d2_dir, f"draft2_2018argrewrite_{eid}.txt")

        if not os.path.exists(d2_path):
            continue

        fb_path = os.path.join(feedback_dir, f"feedback_{eid}.docx")
        feedback = _read_feedback(fb_path) if os.path.exists(fb_path) else ""

        rows.append({
            "essay_id": eid,
            "task_type": condition_map.get(eid, "unknown"),
            "d1_text": _read_essay(d1_path),
            "d2_text": _read_essay(d2_path),
            "feedback_text": feedback,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("essay_id").reset_index(drop=True)
    return df
