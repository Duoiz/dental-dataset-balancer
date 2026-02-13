"""Script to generate augmented images for underrepresented classes."""

import argparse
import os
import sys

from src.balancer.augmentation import augment_images
from src.analyzer.dataset_stats import compute_dataset_stats


def main():
    parser = argparse.ArgumentParser(description="Generate augmented dental images")
    parser.add_argument("--input", required=True, help="Input dataset directory")
    parser.add_argument("--output", required=True, help="Output dataset directory")
    parser.add_argument("--target", type=int, required=True, help="Target count per class")
    parser.add_argument(
        "--types", nargs="+",
        default=["flip", "brightness", "contrast"],
        help="Augmentation types (flip, rotate, brightness, blur, contrast)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"Error: input directory not found: {args.input}")
        sys.exit(1)
    os.makedirs(args.output, exist_ok=True)

    print("Before:", compute_dataset_stats(args.input))

    count = augment_images(
        input_path=args.input,
        output_path=args.output,
        target_count=args.target,
        augmentation_types=args.types,
    )

    print(f"Generated {count} augmented images")
    print("After:", compute_dataset_stats(args.output))


if __name__ == "__main__":
    main()