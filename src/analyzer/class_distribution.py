def analyze_class_distribution(dataset):
    import os
    import matplotlib.pyplot as plt
    from collections import Counter
    from PIL import Image

    # Initialize a counter for class distribution
    class_counter = Counter()

    # Iterate through the dataset directory
    for class_name in os.listdir(dataset):
        class_dir = os.path.join(dataset, class_name)
        if os.path.isdir(class_dir):
            # Count images in each class directory
            class_counter[class_name] = len([f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png'))])

    # Plotting the class distribution
    classes = list(class_counter.keys())
    counts = list(class_counter.values())

    plt.figure(figsize=(10, 6))
    plt.bar(classes, counts, color='skyblue')
    plt.xlabel('Classes')
    plt.ylabel('Number of Images')
    plt.title('Class Distribution in Dataset')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return class_counter