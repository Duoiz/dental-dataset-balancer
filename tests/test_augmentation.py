"""Tests for the augmentation modules."""

import pytest
from PIL import Image

from src.augmentation.transforms import (
    rotate_image,
    flip_image,
    scale_image,
    adjust_brightness,
    adjust_contrast,
    apply_augmentations,
)
from src.augmentation.dental_specific import augment_dental_image, augment_dataset


@pytest.fixture
def sample_image():
    """Create a 64x64 test image."""
    return Image.new("RGB", (64, 64), color=(100, 150, 200))


class TestTransforms:
    def test_rotate_image(self, sample_image):
        rotated = rotate_image(sample_image, angle=45)
        assert isinstance(rotated, Image.Image)
        assert rotated.size == sample_image.size

    def test_rotate_image_random(self, sample_image):
        rotated = rotate_image(sample_image)
        assert isinstance(rotated, Image.Image)

    def test_flip_image(self, sample_image):
        flipped = flip_image(sample_image)
        assert isinstance(flipped, Image.Image)
        assert flipped.size == sample_image.size

    def test_scale_image(self, sample_image):
        scaled = scale_image(sample_image, scale=1.5)
        assert isinstance(scaled, Image.Image)
        assert scaled.size == (96, 96)  # 64 * 1.5

    def test_scale_image_random(self, sample_image):
        scaled = scale_image(sample_image)
        assert isinstance(scaled, Image.Image)

    def test_adjust_brightness(self, sample_image):
        bright = adjust_brightness(sample_image, factor=1.5)
        assert isinstance(bright, Image.Image)

    def test_adjust_contrast(self, sample_image):
        contrasted = adjust_contrast(sample_image, factor=0.8)
        assert isinstance(contrasted, Image.Image)

    def test_apply_augmentations(self, sample_image):
        aug = apply_augmentations(sample_image)
        assert isinstance(aug, Image.Image)


class TestDentalSpecific:
    def test_augment_dental_image(self, sample_image):
        augmented = augment_dental_image(sample_image)
        assert isinstance(augmented, Image.Image)
        assert augmented.size == sample_image.size

    def test_augment_dataset(self, sample_image):
        images = [sample_image.copy() for _ in range(3)]
        result = augment_dataset(images)
        assert len(result) == 3
        assert all(isinstance(img, Image.Image) for img in result)