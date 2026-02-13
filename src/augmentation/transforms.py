from torchvision import transforms
from PIL import Image
import random

def random_rotation(image):
    angle = random.randint(0, 360)
    return image.rotate(angle)

def random_flip(image):
    if random.random() > 0.5:
        return image.transpose(Image.FLIP_LEFT_RIGHT)
    return image

def random_scaling(image, scale_range=(0.8, 1.2)):
    scale = random.uniform(*scale_range)
    new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
    return image.resize(new_size, Image.ANTIALIAS)

def apply_augmentations(image):
    image = random_rotation(image)
    image = random_flip(image)
    image = random_scaling(image)
    return image

def normalize(image):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image)