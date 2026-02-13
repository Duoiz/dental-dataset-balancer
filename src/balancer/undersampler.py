"""Dataset undersampling module for reducing overrepresented classes."""

import os
import random
import shutil
from pathlib import Path
from typing import Dict, Optional
from collections import Counter


class Undersampler:
    """Reduces overrepresented classes to achieve balanced distribution."""

    def __init__(self, target_count: Optional[int] = None, strategy: str = "random"):
        """
        Initialize the Undersampler.

        Args:
            target_count: Target number of samples per class. If None, uses the
                         count of the smallest class.
            strategy: Undersampling strategy - 'random' or 'cluster_centroids'.
        """
        self.target_count = target_count
        self.strategy = strategy
        self._class_distribution: Dict[str, int] = {}

    def analyze(self, dataset_path: str) -> Dict[str, int]:
        """
        Analyze the current class distribution in the dataset.

        Args:
            dataset_path: Path to the dataset directory with YOLO-format labels.

        Returns:
            Dictionary mapping class names/IDs to their counts.
        """
        labels_path = Path(dataset_path) / "labels"
        self._class_distribution = Counter()

        if not labels_path.exists():
            raise FileNotFoundError(f"Labels directory not found: {labels_path}")

        for label_file in labels_path.glob("*.txt"):
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = parts[0]
                        self._class_distribution[class_id] += 1

        return dict(self._class_distribution)

    def undersample(self, dataset_path: str, output_path: str) -> Dict[str, int]:
        """
        Undersample the dataset to balance class distribution.

        Args:
            dataset_path: Path to the input dataset directory.
            output_path: Path to the output directory for the balanced dataset.

        Returns:
            Dictionary with the new class distribution after undersampling.
        """
        if not self._class_distribution:
            self.analyze(dataset_path)

        target = self.target_count
        if target is None:
            target = min(self._class_distribution.values())

        src_images = Path(dataset_path) / "images"
        src_labels = Path(dataset_path) / "labels"
        dst_images = Path(output_path) / "images"
        dst_labels = Path(output_path) / "labels"

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        # Group files by their primary class (first annotation)
        class_files: Dict[str, list] = {}
        for label_file in src_labels.glob("*.txt"):
            with open(label_file, "r") as f:
                first_line = f.readline().strip().split()
                if first_line:
                    class_id = first_line[0]
                    if class_id not in class_files:
                        class_files[class_id] = []
                    class_files[class_id].append(label_file.stem)

        # Undersample each class
        new_distribution = {}
        for class_id, files in class_files.items():
            if len(files) > target:
                if self.strategy == "random":
                    selected = random.sample(files, target)
                else:
                    selected = files[:target]
            else:
                selected = files

            new_distribution[class_id] = len(selected)

            for stem in selected:
                # Copy label file
                src_label = src_labels / f"{stem}.txt"
                if src_label.exists():
                    shutil.copy2(src_label, dst_labels / f"{stem}.txt")

                # Copy image file (try common extensions)
                for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                    src_image = src_images / f"{stem}{ext}"
                    if src_image.exists():
                        shutil.copy2(src_image, dst_images / f"{stem}{ext}")
                        break

        return new_distribution