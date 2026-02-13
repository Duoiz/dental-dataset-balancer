def compute_dataset_stats(dataset_path):
    import os
    from collections import defaultdict

    class_counts = defaultdict(int)
    total_images = 0

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                total_images += 1
                class_name = os.path.basename(root)  # Assuming class folders are structured
                class_counts[class_name] += 1

    return class_counts, total_images


def display_stats(class_counts, total_images):
    print("Dataset Statistics:")
    print(f"Total Images: {total_images}")
    for class_name, count in class_counts.items():
        print(f"Class '{class_name}': {count} images")


if __name__ == "__main__":
    dataset_path = "path/to/your/dataset"  # Update this path
    class_counts, total_images = compute_dataset_stats(dataset_path)
    display_stats(class_counts, total_images)