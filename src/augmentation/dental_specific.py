"""Dental-image-specific augmentation pipeline (PIL only)."""

import random
from PIL import Image, ImageEnhance

from src.augmentation.transforms import (
    rotate_image,
    flip_image,
    adjust_brightness,
    adjust_contrast,
)


def augment_dental_image(image: Image.Image) -> Image.Image:
    """Apply dental-specific augmentations to a single PIL image.

    Randomly applies rotation, flipping, brightness and contrast jitter
    tuned for intraoral / dental X-ray images.
    """
    image = rotate_image(image, angle=random.uniform(-15, 15))
    if random.random() > 0.5:
        image = flip_image(image)
    image = adjust_brightness(image, factor=random.uniform(0.8, 1.2))
    image = adjust_contrast(image, factor=random.uniform(0.8, 1.2))
    return image


def augment_dataset(images: list) -> list:
    """Apply dental augmentations to a list of PIL images."""
    return [augment_dental_image(img) for img in images]