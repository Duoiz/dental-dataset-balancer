"""Tests for the dataset balancer module."""

import os
import pytest
import shutil
import tempfile
from pathlib import Path
from PIL import Image

from src.balancer.undersampler import Undersampler
from src.balancer.oversampler import Oversampler
from src.balancer.augmentation import augment_images


def _create_test_image(path: Path):
    """Create a small valid JPEG image for testing."""
    img = Image.new("RGB", (32, 32), color=(128, 128, 128))
    img.save(path, format="JPEG")


@pytest.fixture
def sample_dataset(tmp_path):
    """Create a sample YOLO-format dataset for testing."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    # Class 0: 10 samples (overrepresented)
    for i in range(10):
        _create_test_image(images_dir / f"class0_img{i}.jpg")
        label_file = labels_dir / f"class0_img{i}.txt"
        label_file.write_text(f"0 0.5 0.5 0.3 0.3\n")

    # Class 1: 5 samples (medium)
    for i in range(5):
        _create_test_image(images_dir / f"class1_img{i}.jpg")
        label_file = labels_dir / f"class1_img{i}.txt"
        label_file.write_text(f"1 0.5 0.5 0.2 0.2\n")

    # Class 2: 2 samples (underrepresented)
    for i in range(2):
        _create_test_image(images_dir / f"class2_img{i}.jpg")
        label_file = labels_dir / f"class2_img{i}.txt"
        label_file.write_text(f"2 0.5 0.5 0.4 0.4\n")

    return tmp_path


@pytest.fixture
def output_dir(tmp_path):
    """Create a temporary output directory."""
    out = tmp_path / "output"
    out.mkdir()
    return out


# ==================== Undersampler Tests ====================

class TestUndersampler:
    def test_init_default(self):
        """Test Undersampler initializes with default parameters."""
        us = Undersampler()
        assert us.target_count is None
        assert us.strategy == "random"

    def test_init_custom(self):
        """Test Undersampler initializes with custom parameters."""
        us = Undersampler(target_count=5, strategy="random")
        assert us.target_count == 5
        assert us.strategy == "random"

    def test_analyze(self, sample_dataset):
        """Test analyze returns correct class distribution."""
        us = Undersampler()
        distribution = us.analyze(str(sample_dataset))

        assert distribution["0"] == 10
        assert distribution["1"] == 5
        assert distribution["2"] == 2

    def test_analyze_missing_labels_dir(self, tmp_path):
        """Test analyze raises error when labels directory is missing."""
        us = Undersampler()
        with pytest.raises(FileNotFoundError):
            us.analyze(str(tmp_path / "nonexistent"))

    def test_undersample_default_target(self, sample_dataset, output_dir):
        """Test undersampling to smallest class count when no target specified."""
        us = Undersampler()
        us.analyze(str(sample_dataset))
        new_dist = us.undersample(str(sample_dataset), str(output_dir))

        # Should reduce all classes to 2 (smallest class count)
        for class_id, count in new_dist.items():
            assert count <= 2

    def test_undersample_custom_target(self, sample_dataset, output_dir):
        """Test undersampling to a specific target count."""
        us = Undersampler(target_count=4)
        us.analyze(str(sample_dataset))
        new_dist = us.undersample(str(sample_dataset), str(output_dir))

        # Classes with more than 4 should be reduced; class 2 stays at 2
        assert new_dist["0"] == 4
        assert new_dist["1"] == 4
        assert new_dist["2"] == 2  # Only has 2, can't undersample further

    def test_undersample_creates_files(self, sample_dataset, output_dir):
        """Test that undersampling actually creates image and label files."""
        us = Undersampler(target_count=3)
        us.analyze(str(sample_dataset))
        us.undersample(str(sample_dataset), str(output_dir))

        output_images = list((output_dir / "images").glob("*"))
        output_labels = list((output_dir / "labels").glob("*"))

        assert len(output_images) > 0
        assert len(output_labels) > 0
        assert len(output_images) == len(output_labels)

    def test_undersample_without_analyze(self, sample_dataset, output_dir):
        """Test that undersample auto-analyzes if analyze wasn't called first."""
        us = Undersampler(target_count=3)
        new_dist = us.undersample(str(sample_dataset), str(output_dir))

        assert len(new_dist) > 0


# ==================== Oversampler Tests ====================

class TestOversampler:
    def test_init_default(self):
        """Test Oversampler initializes with default parameters."""
        os_ = Oversampler()
        assert os_.target_count is None
        assert os_.strategy == "duplicate"

    def test_init_custom(self):
        """Test Oversampler initializes with custom parameters."""
        os_ = Oversampler(target_count=15, strategy="augment")
        assert os_.target_count == 15
        assert os_.strategy == "augment"

    def test_analyze(self, sample_dataset):
        """Test analyze returns correct class distribution."""
        os_ = Oversampler()
        distribution = os_.analyze(str(sample_dataset))

        assert distribution["0"] == 10
        assert distribution["1"] == 5
        assert distribution["2"] == 2

    def test_analyze_missing_labels_dir(self, tmp_path):
        """Test analyze raises error when labels directory is missing."""
        os_ = Oversampler()
        with pytest.raises(FileNotFoundError):
            os_.analyze(str(tmp_path / "nonexistent"))

    def test_oversample_default_target(self, sample_dataset, output_dir):
        """Test oversampling to largest class count when no target specified."""
        os_ = Oversampler()
        os_.analyze(str(sample_dataset))
        new_dist = os_.oversample(str(sample_dataset), str(output_dir))

        # All classes should be brought up to 10 (largest class count)
        for class_id, count in new_dist.items():
            assert count == 10

    def test_oversample_custom_target(self, sample_dataset, output_dir):
        """Test oversampling to a specific target count."""
        os_ = Oversampler(target_count=8)
        os_.analyze(str(sample_dataset))
        new_dist = os_.oversample(str(sample_dataset), str(output_dir))

        # Class 0 already has 10, stays at 10
        assert new_dist["0"] == 10
        # Others should be brought up to 8
        assert new_dist["1"] == 8
        assert new_dist["2"] == 8

    def test_oversample_creates_files(self, sample_dataset, output_dir):
        """Test that oversampling actually creates image and label files."""
        os_ = Oversampler(target_count=8)
        os_.analyze(str(sample_dataset))
        os_.oversample(str(sample_dataset), str(output_dir))

        output_images = list((output_dir / "images").glob("*"))
        output_labels = list((output_dir / "labels").glob("*"))

        assert len(output_images) > 0
        assert len(output_labels) > 0
        assert len(output_images) == len(output_labels)

    def test_oversample_without_analyze(self, sample_dataset, output_dir):
        """Test that oversample auto-analyzes if analyze wasn't called first."""
        os_ = Oversampler(target_count=8)
        new_dist = os_.oversample(str(sample_dataset), str(output_dir))

        assert len(new_dist) > 0

    def test_oversample_duplicated_files_exist(self, sample_dataset, output_dir):
        """Test that duplicated files are actually created with _dup suffix."""
        os_ = Oversampler(target_count=5)
        os_.analyze(str(sample_dataset))
        os_.oversample(str(sample_dataset), str(output_dir))

        output_labels = [f.stem for f in (output_dir / "labels").glob("*.txt")]
        dup_labels = [f for f in output_labels if "_dup" in f]

        # Class 2 had 2 samples, needs 3 duplicates to reach 5
        assert len(dup_labels) >= 3


# ==================== Augmentation Tests ====================

class TestAugmentation:
    def test_augment_images_returns_count(self, sample_dataset, output_dir):
        """Test that augment_images returns the number of augmented images."""
        count = augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=10,
            augmentation_types=["flip", "brightness"]
        )

        assert isinstance(count, int)
        assert count > 0

    def test_augment_images_creates_files(self, sample_dataset, output_dir):
        """Test that augmented files are created in output directory."""
        augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=10,
            augmentation_types=["flip"]
        )

        output_images = list((output_dir / "images").glob("*"))
        output_labels = list((output_dir / "labels").glob("*"))

        # Should have originals + augmented
        assert len(output_images) >= 17  # 10 + 5 + 2 originals
        assert len(output_labels) >= 17

    def test_augment_images_no_augmentation_needed(self, sample_dataset, output_dir):
        """Test with target_count smaller than all classes."""
        count = augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=1,
            augmentation_types=["flip"]
        )

        # No augmentation needed since all classes already exceed target
        assert count == 0

    def test_augment_images_default_types(self, sample_dataset, output_dir):
        """Test augment_images works with default augmentation types."""
        count = augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=10
        )

        assert count > 0

    def test_augment_images_preserves_labels(self, sample_dataset, output_dir):
        """Test that augmented images have corresponding label files."""
        augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=10,
            augmentation_types=["flip"]
        )

        output_images = {f.stem for f in (output_dir / "images").glob("*")}
        output_labels = {f.stem for f in (output_dir / "labels").glob("*")}

        # Every image should have a matching label
        for img_stem in output_images:
            assert img_stem in output_labels, f"Missing label for {img_stem}"


# ==================== Integration Tests ====================

class TestIntegration:
    def test_undersample_then_oversample(self, sample_dataset, tmp_path):
        """Test pipeline: undersample first, then oversample."""
        mid_dir = tmp_path / "mid"
        final_dir = tmp_path / "final"
        mid_dir.mkdir()
        final_dir.mkdir()

        # Undersample to 5
        us = Undersampler(target_count=5)
        us.analyze(str(sample_dataset))
        us.undersample(str(sample_dataset), str(mid_dir))

        # Oversample back to 5
        os_ = Oversampler(target_count=5)
        os_.analyze(str(mid_dir))
        new_dist = os_.oversample(str(mid_dir), str(final_dir))

        for class_id, count in new_dist.items():
            assert count == 5

    def test_augment_then_verify_balance(self, sample_dataset, output_dir):
        """Test that augmentation actually balances the dataset."""
        augment_images(
            input_path=str(sample_dataset),
            output_path=str(output_dir),
            target_count=10,
            augmentation_types=["flip", "brightness", "contrast"]
        )

        # Verify by counting labels in output
        class_counts = {}
        for label_file in (output_dir / "labels").glob("*.txt"):
            with open(label_file) as f:
                first_line = f.readline().strip().split()
                if first_line:
                    cid = first_line[0]
                    class_counts[cid] = class_counts.get(cid, 0) + 1

        # All classes should have at least 10 (augmented) or their original count
        assert class_counts.get("0", 0) >= 10
        assert class_counts.get("1", 0) >= 10
        assert class_counts.get("2", 0) >= 10