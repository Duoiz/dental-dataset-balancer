"""Compute statistics for a YOLO-format dataset."""

import os
from collections import Counter
from pathlib import Path
from typing import Dict


def compute_dataset_stats(dataset_path: str) -> Dict[str, int]:
    """Compute per-class sample counts from a YOLO-format dataset.

    Reads every ``.txt`` file in ``<dataset_path>/labels/`` and counts
    samples by the *primary* class (first annotation line).

    Args:
        dataset_path: Root directory containing ``images/`` and ``labels/``.

    Returns:
        Dictionary mapping class ID strings to their sample counts.

    Raises:
        FileNotFoundError: If the labels directory does not exist.
    """
    labels_dir = Path(dataset_path) / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    class_counts: Counter = Counter()
    for label_file in labels_dir.glob("*.txt"):
        with open(label_file, "r") as f:
            first_line = f.readline().strip().split()
            if first_line:
                class_counts[first_line[0]] += 1

    return dict(class_counts)


def display_stats(class_counts: Dict[str, int]) -> None:
    """Pretty-print class distribution."""
    total = sum(class_counts.values())
    print("Dataset Statistics:")
    print(f"  Total samples: {total}")
    for class_id, count in sorted(class_counts.items()):
        pct = count / total * 100 if total else 0
        print(f"  Class {class_id}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "input"
    stats = compute_dataset_stats(path)
    display_stats(stats)