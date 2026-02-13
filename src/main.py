"""Main entry point for the dental dataset balancer pipeline."""

import argparse
import os
import sys

from src.balancer.undersampler import Undersampler
from src.balancer.oversampler import Oversampler
from src.balancer.augmentation import augment_images
from src.analyzer.dataset_stats import compute_dataset_stats
from src.analyzer.class_distribution import analyze_class_distribution
from src.config import Config


def main():
    parser = argparse.ArgumentParser(
        description="Dental Dataset Balancer — balance YOLO-format datasets"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a YAML config file (optional)",
    )
    parser.add_argument("--input", type=str, default=None, help="Input dataset directory")
    parser.add_argument("--output", type=str, default=None, help="Output dataset directory")
    parser.add_argument("--target", type=int, default=None, help="Target count per class")
    parser.add_argument(
        "--mode",
        choices=["undersample", "oversample", "augment", "full"],
        default="full",
        help="Balancing mode (default: full pipeline)",
    )
    args = parser.parse_args()

    # Build config
    if args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()

    # CLI overrides
    if args.input:
        cfg.input_dir = os.path.abspath(args.input)
    if args.output:
        cfg.output_dir = os.path.abspath(args.output)
    if args.target:
        cfg.target_count = args.target
        cfg.undersample_target = args.target
        cfg.oversample_target = args.target
        cfg.augmentation_target = args.target

    # Validate input exists
    if not os.path.isdir(cfg.input_dir):
        print(f"Error: Input directory does not exist: {cfg.input_dir}")
        sys.exit(1)

    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"Input:  {cfg.input_dir}")
    print(f"Output: {cfg.output_dir}")
    print(f"Mode:   {args.mode}")
    print()

    # Analyze current distribution
    stats = compute_dataset_stats(cfg.input_dir)
    print("Current dataset statistics:")
    for class_id, count in sorted(stats.items()):
        label = cfg.class_names.get(int(class_id), f"class_{class_id}")
        print(f"  {label} (id={class_id}): {count} samples")
    print()

    # Execute selected mode
    if args.mode == "undersample":
        us = Undersampler(target_count=cfg.undersample_target, strategy=cfg.undersample_strategy)
        us.analyze(cfg.input_dir)
        new_dist = us.undersample(cfg.input_dir, cfg.output_dir)
        print("After undersampling:", dict(new_dist))

    elif args.mode == "oversample":
        os_ = Oversampler(target_count=cfg.oversample_target, strategy=cfg.oversample_strategy)
        os_.analyze(cfg.input_dir)
        new_dist = os_.oversample(cfg.input_dir, cfg.output_dir)
        print("After oversampling:", dict(new_dist))

    elif args.mode == "augment":
        count = augment_images(
            input_path=cfg.input_dir,
            output_path=cfg.output_dir,
            target_count=cfg.augmentation_target or 100,
            augmentation_types=cfg.augmentation_types,
        )
        print(f"Generated {count} augmented images")

    elif args.mode == "full":
        # Step 1: Undersample overrepresented classes
        mid_dir = os.path.join(cfg.output_dir, "_intermediate")
        os.makedirs(mid_dir, exist_ok=True)

        if cfg.undersample_target:
            us = Undersampler(target_count=cfg.undersample_target, strategy=cfg.undersample_strategy)
            us.analyze(cfg.input_dir)
            us.undersample(cfg.input_dir, mid_dir)
            print("Step 1 — Undersampled to", cfg.undersample_target)
        else:
            # Copy input as-is into mid_dir for next step
            import shutil
            for sub in ["images", "labels"]:
                src = os.path.join(cfg.input_dir, sub)
                dst = os.path.join(mid_dir, sub)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
            print("Step 1 — Skipped undersampling (no target set)")

        # Step 2: Augment to fill gaps
        target = cfg.augmentation_target or cfg.oversample_target or 100
        count = augment_images(
            input_path=mid_dir,
            output_path=cfg.output_dir,
            target_count=target,
            augmentation_types=cfg.augmentation_types,
        )
        print(f"Step 2 — Generated {count} augmented images (target={target})")

        # Clean up intermediate
        import shutil
        shutil.rmtree(mid_dir, ignore_errors=True)

    # Final distribution
    final_stats = compute_dataset_stats(cfg.output_dir)
    print("\nFinal dataset statistics:")
    for class_id, count in sorted(final_stats.items()):
        label = cfg.class_names.get(int(class_id), f"class_{class_id}")
        print(f"  {label} (id={class_id}): {count} samples")

    print("\nDone.")


if __name__ == "__main__":
    main()