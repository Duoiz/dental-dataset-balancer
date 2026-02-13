"""Dataset augmentation module for generating synthetic training samples."""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageEnhance, ImageFilter
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import random


def augment_images(
    input_path: str,
    output_path: str,
    target_count: int,
    augmentation_types: Optional[List[str]] = None
) -> int:
    """
    Augment images to reach a target count per class.

    Args:
        input_path: Path to the input dataset directory (with images/ and labels/ subdirs).
        output_path: Path to the output directory for augmented dataset.
        target_count: Target number of images per class.
        augmentation_types: List of augmentation types to apply.
            Options: 'flip', 'rotate', 'brightness', 'blur', 'contrast'.
            If None, uses all.

    Returns:
        Total number of augmented images generated.
    """
    if augmentation_types is None:
        augmentation_types = ["flip", "brightness", "contrast"]

    src_images = Path(input_path) / "images"
    src_labels = Path(input_path) / "labels"
    dst_images = Path(output_path) / "images"
    dst_labels = Path(output_path) / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    # Group files by primary class
    class_files: Dict[str, List[str]] = {}
    for label_file in src_labels.glob("*.txt"):
        with open(label_file, "r") as f:
            first_line = f.readline().strip().split()
            if first_line:
                class_id = first_line[0]
                if class_id not in class_files:
                    class_files[class_id] = []
                class_files[class_id].append(label_file.stem)

    # Copy all originals first
    total_augmented = 0
    for label_file in src_labels.glob("*.txt"):
        shutil.copy2(label_file, dst_labels / label_file.name)
    for img_file in src_images.iterdir():
        if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            shutil.copy2(img_file, dst_images / img_file.name)

    # Augment underrepresented classes
    for class_id, files in class_files.items():
        needed = target_count - len(files)
        if needed <= 0:
            continue

        aug_index = 0
        while aug_index < needed:
            src_stem = files[aug_index % len(files)]
            aug_type = random.choice(augmentation_types)
            new_stem = f"{src_stem}_aug_{aug_type}_{aug_index}"

            # Find and augment image
            augmented = False
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                src_image_path = src_images / f"{src_stem}{ext}"
                if src_image_path.exists():
                    if HAS_PIL:
                        img = Image.open(src_image_path)
                        img = _apply_augmentation(img, aug_type)
                        img.save(dst_images / f"{new_stem}{ext}")
                    else:
                        shutil.copy2(src_image_path, dst_images / f"{new_stem}{ext}")
                    augmented = True
                    break

            # Copy label file (same annotations)
            src_label_path = src_labels / f"{src_stem}.txt"
            if src_label_path.exists() and augmented:
                shutil.copy2(src_label_path, dst_labels / f"{new_stem}.txt")
                total_augmented += 1

            aug_index += 1

    return total_augmented


def _apply_augmentation(img: "Image.Image", aug_type: str) -> "Image.Image":
    """Apply a single augmentation to a PIL Image."""
    if aug_type == "flip":
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    elif aug_type == "brightness":
        factor = random.uniform(0.7, 1.3)
        return ImageEnhance.Brightness(img).enhance(factor)
    elif aug_type == "contrast":
        factor = random.uniform(0.7, 1.3)
        return ImageEnhance.Contrast(img).enhance(factor)
    elif aug_type == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
    elif aug_type == "rotate":
        angle = random.uniform(-15, 15)
        return img.rotate(angle, fillcolor=(0, 0, 0))
    return img