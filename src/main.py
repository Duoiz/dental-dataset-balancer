import os
import yaml
from src.analyzer.dataset_stats import compute_dataset_stats
from src.analyzer.class_distribution import analyze_class_distribution
from src.balancer.oversampler import Oversampler
from src.balancer.undersampler import Undersampler
from src.balancer.augmentation import apply_augmentations
from src.utils.file_utils import load_images, save_images
from src.config import CONFIG

def main():
    # Load configurations
    with open(CONFIG['balance_config'], 'r') as file:
        balance_config = yaml.safe_load(file)

    with open(CONFIG['augmentation_config'], 'r') as file:
        augmentation_config = yaml.safe_load(file)

    # Load images and labels
    images, labels = load_images(CONFIG['input_dir'])

    # Analyze class distribution
    analyze_class_distribution(labels)

    # Compute dataset statistics
    compute_dataset_stats(images, labels)

    # Balance dataset
    oversampler = Oversampler(balance_config)
    undersampler = Undersampler(balance_config)

    balanced_images, balanced_labels = oversampler.balance(images, labels)
    balanced_images, balanced_labels = undersampler.balance(balanced_images, balanced_labels)

    # Apply augmentations
    augmented_images, augmented_labels = apply_augmentations(balanced_images, balanced_labels, augmentation_config)

    # Save balanced and augmented dataset
    save_images(augmented_images, augmented_labels, CONFIG['output_dir'])

if __name__ == "__main__":
    main()