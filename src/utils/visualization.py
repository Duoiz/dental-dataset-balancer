from matplotlib import pyplot as plt
import numpy as np
import os

def visualize_class_distribution(class_counts, title='Class Distribution'):
    plt.figure(figsize=(10, 6))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    plt.bar(classes, counts, color='skyblue')
    plt.xlabel('Classes')
    plt.ylabel('Number of Images')
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def visualize_sample_images(image_paths, n=5, title='Sample Images'):
    plt.figure(figsize=(15, 8))
    for i, image_path in enumerate(image_paths[:n]):
        img = plt.imread(image_path)
        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(image_path))
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()