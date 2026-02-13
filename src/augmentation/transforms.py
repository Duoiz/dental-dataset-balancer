"""Image transformation utilities using PIL (no torchvision dependency)."""

import random
from PIL import Image, ImageEnhance, ImageFilter


def rotate_image(image: Image.Image, angle: float = None) -> Image.Image:
    """Rotate an image by *angle* degrees (random if not specified)."""
    if angle is None:
        angle = random.uniform(-30, 30)
    return image.rotate(angle, resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def flip_image(image: Image.Image) -> Image.Image:
    """Flip an image horizontally."""
    return image.transpose(Image.FLIP_LEFT_RIGHT)


def scale_image(image: Image.Image, scale: float = None) -> Image.Image:
    """Resize an image by a scale factor (random 0.8–1.2 if not specified)."""
    if scale is None:
        scale = random.uniform(0.8, 1.2)
    new_size = (int(image.width * scale), int(image.height * scale))
    return image.resize(new_size, Image.LANCZOS)


def adjust_brightness(image: Image.Image, factor: float = None) -> Image.Image:
    """Adjust brightness by *factor* (random 0.7–1.3 if not specified)."""
    if factor is None:
        factor = random.uniform(0.7, 1.3)
    return ImageEnhance.Brightness(image).enhance(factor)


def adjust_contrast(image: Image.Image, factor: float = None) -> Image.Image:
    """Adjust contrast by *factor* (random 0.7–1.3 if not specified)."""
    if factor is None:
        factor = random.uniform(0.7, 1.3)
    return ImageEnhance.Contrast(image).enhance(factor)


def apply_blur(image: Image.Image, radius: float = None) -> Image.Image:
    """Apply Gaussian blur (random radius 0.5–1.5 if not specified)."""
    if radius is None:
        radius = random.uniform(0.5, 1.5)
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_augmentations(image: Image.Image) -> Image.Image:
    """Apply a random chain of augmentations to an image."""
    if random.random() > 0.5:
        image = flip_image(image)
    image = rotate_image(image)
    image = adjust_brightness(image)
    return image


# Alias so generate_augmented.py can import either name
apply_transformations = apply_augmentations