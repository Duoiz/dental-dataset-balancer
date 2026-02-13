import os
import cv2
import yaml
import numpy as np
from src.augmentation.transforms import apply_transformations
from src.utils.file_utils import save_image

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def generate_augmented_images(input_dir, output_dir, augmentations, num_augmented_per_image=5):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            image_path = os.path.join(input_dir, filename)
            image = cv2.imread(image_path)

            for i in range(num_augmented_per_image):
                augmented_image = apply_transformations(image, augmentations)
                augmented_filename = f"{os.path.splitext(filename)[0]}_aug_{i}{os.path.splitext(filename)[1]}"
                save_image(os.path.join(output_dir, augmented_filename), augmented_image)

if __name__ == "__main__":
    config = load_config('../configs/augmentation_config.yaml')
    input_directory = config['input_directory']
    output_directory = config['output_directory']
    augmentations = config['augmentations']

    generate_augmented_images(input_directory, output_directory, augmentations)