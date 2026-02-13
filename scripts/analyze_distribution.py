"""Script to analyze and visualize class distribution in a YOLO dataset."""

import argparse
import os
import sys

from src.analyzer.dataset_stats import compute_dataset_stats, display_stats


def main():
    parser = argparse.ArgumentParser(description="Analyze YOLO dataset class distribution")
    parser.add_argument("--input", required=True, help="Dataset directory")
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"Error: directory not found: {args.input}")
        sys.exit(1)

    stats = compute_dataset_stats(args.input)
    display_stats(stats)

    try:
        from src.utils.visualization import visualize_class_distribution
        visualize_class_distribution(stats, title="Class Distribution")
    except ImportError:
        pass  # matplotlib not installed — skip visualization


if __name__ == "__main__":
    main()