from torchvision import transforms
import random
from PIL import Image

def random_rotation(image):
    angle = random.randint(-30, 30)  # Random rotation between -30 and 30 degrees
    return image.rotate(angle)

def random_flip(image):
    if random.random() > 0.5:  # 50% chance to flip
        return image.transpose(Image.FLIP_LEFT_RIGHT)
    return image

def random_color_jitter(image):
    color_transform = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
    return color_transform(image)

def dental_specific_augmentations(image):
    image = random_rotation(image)
    image = random_flip(image)
    image = random_color_jitter(image)
    return image

def augment_dataset(images):
    augmented_images = []
    for img in images:
        augmented_image = dental_specific_augmentations(img)
        augmented_images.append(augmented_image)
    return augmented_images