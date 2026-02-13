"""Tests for the analyzer modules."""

import pytest
from pathlib import Path
from PIL import Image

from src.analyzer.dataset_stats import compute_dataset_stats, display_stats
from src.analyzer.class_distribution import analyze_class_distribution


def _create_test_image(path: Path):
    """Create a small valid JPEG image for testing."""
    img = Image.new("RGB", (32, 32), color=(128, 128, 128))
    img.save(path, format="JPEG")


@pytest.fixture
def sample_dataset(tmp_path):
    """Create a YOLO-format dataset for testing."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    # Class 0: 3 samples
    for i in range(3):
        _create_test_image(images_dir / f"a{i}.jpg")
        (labels_dir / f"a{i}.txt").write_text("0 0.5 0.5 0.3 0.3\n")

    # Class 1: 2 samples
    for i in range(2):
        _create_test_image(images_dir / f"b{i}.jpg")
        (labels_dir / f"b{i}.txt").write_text("1 0.5 0.5 0.2 0.2\n")

    # Class 2: 1 sample
    _create_test_image(images_dir / "c0.jpg")
    (labels_dir / "c0.txt").write_text("2 0.5 0.5 0.4 0.4\n")

    return tmp_path


class TestComputeDatasetStats:
    def test_returns_correct_counts(self, sample_dataset):
        stats = compute_dataset_stats(str(sample_dataset))
        assert stats["0"] == 3
        assert stats["1"] == 2
        assert stats["2"] == 1

    def test_total_is_sum(self, sample_dataset):
        stats = compute_dataset_stats(str(sample_dataset))
        assert sum(stats.values()) == 6

    def test_missing_labels_dir(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            compute_dataset_stats(str(tmp_path / "nonexistent"))

    def test_empty_labels_dir(self, tmp_path):
        (tmp_path / "labels").mkdir()
        stats = compute_dataset_stats(str(tmp_path))
        assert stats == {}

    def test_display_stats(self, sample_dataset, capsys):
        stats = compute_dataset_stats(str(sample_dataset))
        display_stats(stats)
        captured = capsys.readouterr()
        assert "Total samples: 6" in captured.out


class TestAnalyzeClassDistribution:
    def test_returns_proportions(self, sample_dataset):
        dist = analyze_class_distribution(str(sample_dataset))
        assert dist["0"] == 0.5  # 3/6
        assert dist["1"] == round(2 / 6, 4)
        assert dist["2"] == round(1 / 6, 4)

    def test_proportions_sum_to_one(self, sample_dataset):
        dist = analyze_class_distribution(str(sample_dataset))
        assert abs(sum(dist.values()) - 1.0) < 0.01

    def test_empty_dataset(self, tmp_path):
        (tmp_path / "labels").mkdir()
        dist = analyze_class_distribution(str(tmp_path))
        assert dist == {}