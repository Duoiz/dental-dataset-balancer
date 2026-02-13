"""Validate a balanced YOLO-format dataset output."""

import argparse
import json
import os
import sys
from pathlib import Path

from src.analyzer.dataset_stats import compute_dataset_stats


def validate_output(output_dir: str) -> dict:
    """Validate a YOLO-format output directory.

    Checks that ``images/`` and ``labels/`` exist, every image has a
    matching label, and returns per-class counts.

    Returns:
        A summary dict with keys: total_images, class_counts, orphan_images,
        orphan_labels, status.
    """
    images_dir = Path(output_dir) / "images"
    labels_dir = Path(output_dir) / "labels"

    summary = {
        "total_images": 0,
        "class_counts": {},
        "orphan_images": [],
        "orphan_labels": [],
        "status": "valid",
    }

    if not images_dir.exists() or not labels_dir.exists():
        summary["status"] = "invalid"
        summary["error"] = "Missing images/ or labels/ directory"
        return summary

    img_stems = {p.stem for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    lbl_stems = {p.stem for p in labels_dir.glob("*.txt")}

    summary["total_images"] = len(img_stems)
    summary["orphan_images"] = sorted(img_stems - lbl_stems)
    summary["orphan_labels"] = sorted(lbl_stems - img_stems)

    if summary["orphan_images"] or summary["orphan_labels"]:
        summary["status"] = "warning"

    summary["class_counts"] = compute_dataset_stats(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Validate balanced dataset output")
    parser.add_argument("--output", default="output", help="Output directory to validate")
    args = parser.parse_args()

    if not os.path.isdir(args.output):
        print(f"Error: directory not found: {args.output}")
        sys.exit(1)

    result = validate_output(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()