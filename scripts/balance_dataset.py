import os
import yaml
from src.balancer.oversampler import Oversampler
from src.balancer.undersampler import Undersampler
from src.utils.file_utils import load_images_and_labels, save_balanced_dataset

def balance_dataset(input_dir, output_dir, balance_config):
    # Load images and labels from the input directory
    images, labels = load_images_and_labels(input_dir)

    # Initialize oversampler and undersampler
    oversampler = Oversampler(balance_config['oversampling'])
    undersampler = Undersampler(balance_config['undersampling'])

    # Analyze current class distribution
    class_distribution = {label: labels.count(label) for label in set(labels)}
    print("Current class distribution:", class_distribution)

    # Apply oversampling and undersampling
    balanced_images, balanced_labels = oversampler.sample(images, labels)
    balanced_images, balanced_labels = undersampler.sample(balanced_images, balanced_labels)

    # Save the balanced dataset to the output directory
    save_balanced_dataset(output_dir, balanced_images, balanced_labels)
    print(f"Balanced dataset saved to: {output_dir}")

if __name__ == "__main__":
    # Load configuration
    with open('configs/balance_config.yaml', 'r') as file:
        balance_config = yaml.safe_load(file)

    input_directory = balance_config['input_directory']
    output_directory = balance_config['output_directory']

    # Ensure output directory exists
    os.makedirs(output_directory, exist_ok=True)

    # Balance the dataset
    balance_dataset(input_directory, output_directory, balance_config)