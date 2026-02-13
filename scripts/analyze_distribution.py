import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def analyze_class_distribution(dataset_path):
    """
    Analyzes the class distribution in the dataset and visualizes it.

    Args:
        dataset_path (str): Path to the dataset directory containing images and labels.
    """
    class_counts = {}
    
    # Iterate through the dataset directory to count images per class
    for class_name in os.listdir(dataset_path):
        class_dir = os.path.join(dataset_path, class_name)
        if os.path.isdir(class_dir):
            class_counts[class_name] = len(os.listdir(class_dir))

    # Convert counts to a DataFrame for easier plotting
    df = pd.DataFrame(list(class_counts.items()), columns=['Class', 'Count'])
    
    # Plotting the class distribution
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Class', y='Count', data=df, palette='viridis')
    plt.title('Class Distribution in Dataset')
    plt.xlabel('Class')
    plt.ylabel('Number of Images')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Print the class distribution
    print("Class Distribution:")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} images")

if __name__ == "__main__":
    # Example usage
    dataset_path = "path/to/your/dataset"  # Update this path to your dataset
    analyze_class_distribution(dataset_path)