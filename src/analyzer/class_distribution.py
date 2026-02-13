"""Analyze class distribution in a YOLO-format dataset."""

from pathlib import Path
from typing import Dict

from src.analyzer.dataset_stats import compute_dataset_stats


def analyze_class_distribution(dataset_path: str) -> Dict[str, float]:
    """Return the proportion each class represents in the dataset.

    Args:
        dataset_path: Root directory containing ``images/`` and ``labels/``.

    Returns:
        Dictionary mapping class ID strings to their proportion (0.0–1.0).
    """
    counts = compute_dataset_stats(dataset_path)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {cid: round(cnt / total, 4) for cid, cnt in counts.items()}