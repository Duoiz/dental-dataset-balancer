"""Script to balance a YOLO-format dental dataset."""

import argparse
import os
import sys

from src.balancer.undersampler import Undersampler
from src.balancer.oversampler import Oversampler
from src.analyzer.dataset_stats import compute_dataset_stats


def main():
    parser = argparse.ArgumentParser(description="Balance a YOLO dataset")
    parser.add_argument("--input", required=True, help="Input dataset directory")
    parser.add_argument("--output", required=True, help="Output dataset directory")
    parser.add_argument("--target", type=int, default=None, help="Target count per class")
    parser.add_argument(
        "--mode", choices=["undersample", "oversample", "both"], default="both",
        help="Balancing mode",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"Error: input directory not found: {args.input}")
        sys.exit(1)
    os.makedirs(args.output, exist_ok=True)

    print("Before:", compute_dataset_stats(args.input))

    if args.mode in ("undersample", "both"):
        us = Undersampler(target_count=args.target, strategy="random")
        us.analyze(args.input)
        result = us.undersample(args.input, args.output)
        print("After undersample:", result)

    if args.mode in ("oversample", "both"):
        src = args.output if args.mode == "both" else args.input
        os_ = Oversampler(target_count=args.target, strategy="duplicate")
        os_.analyze(src)
        result = os_.oversample(src, args.output)
        print("After oversample:", result)

    print("Done. Output at:", args.output)


if __name__ == "__main__":
    main()