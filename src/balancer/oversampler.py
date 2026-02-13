"""Dataset oversampling module for augmenting underrepresented classes."""

import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from collections import Counter


class Oversampler:
    """Increases underrepresented classes to achieve balanced distribution."""

    def __init__(self, target_count: Optional[int] = None, strategy: str = "duplicate"):
        """
        Initialize the Oversampler.

        Args:
            target_count: Target number of samples per class. If None, uses the
                         count of the largest class.
            strategy: Oversampling strategy - 'duplicate' or 'augment'.
        """
        self.target_count = target_count
        self.strategy = strategy
        self._class_distribution: Dict[str, int] = {}
        self._class_files: Dict[str, List[str]] = {}

    def analyze(self, dataset_path: str) -> Dict[str, int]:
        """
        Analyze the current class distribution in the dataset.

        Args:
            dataset_path: Path to the dataset directory with YOLO-format labels.

        Returns:
            Dictionary mapping class IDs to their counts.
        """
        labels_path = Path(dataset_path) / "labels"
        self._class_distribution = Counter()
        self._class_files = {}

        if not labels_path.exists():
            raise FileNotFoundError(f"Labels directory not found: {labels_path}")

        for label_file in labels_path.glob("*.txt"):
            with open(label_file, "r") as f:
                first_line = f.readline().strip().split()
                if first_line:
                    class_id = first_line[0]
                    self._class_distribution[class_id] += 1
                    if class_id not in self._class_files:
                        self._class_files[class_id] = []
                    self._class_files[class_id].append(label_file.stem)

        return dict(self._class_distribution)

    def oversample(self, dataset_path: str, output_path: str) -> Dict[str, int]:
        """
        Oversample the dataset to balance class distribution.

        Args:
            dataset_path: Path to the input dataset directory.
            output_path: Path to the output directory for the balanced dataset.

        Returns:
            Dictionary with the new class distribution after oversampling.
        """
        if not self._class_distribution:
            self.analyze(dataset_path)

        target = self.target_count
        if target is None:
            target = max(self._class_distribution.values())

        src_images = Path(dataset_path) / "images"
        src_labels = Path(dataset_path) / "labels"
        dst_images = Path(output_path) / "images"
        dst_labels = Path(output_path) / "labels"

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        new_distribution = {}
        for class_id, files in self._class_files.items():
            # First copy all originals
            for stem in files:
                src_label = src_labels / f"{stem}.txt"
                if src_label.exists():
                    shutil.copy2(src_label, dst_labels / f"{stem}.txt")
                for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                    src_image = src_images / f"{stem}{ext}"
                    if src_image.exists():
                        shutil.copy2(src_image, dst_images / f"{stem}{ext}")
                        break

            # Then duplicate to reach target
            current_count = len(files)
            dup_index = 0
            while current_count < target:
                src_stem = files[dup_index % len(files)]
                new_stem = f"{src_stem}_dup{dup_index}"

                # Copy label
                src_label = src_labels / f"{src_stem}.txt"
                if src_label.exists():
                    shutil.copy2(src_label, dst_labels / f"{new_stem}.txt")

                # Copy image
                for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                    src_image = src_images / f"{src_stem}{ext}"
                    if src_image.exists():
                        shutil.copy2(src_image, dst_images / f"{new_stem}{ext}")
                        break

                current_count += 1
                dup_index += 1

            new_distribution[class_id] = current_count

        return new_distribution