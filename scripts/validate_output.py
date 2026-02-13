import os
import json

def validate_output(output_dir, expected_classes):
    """
    Validate the output dataset to ensure that the balancing and augmentation processes were successful.

    Args:
        output_dir (str): Path to the output directory containing the balanced dataset.
        expected_classes (list): List of expected class names in the dataset.

    Returns:
        dict: A summary of validation results including counts of images per class and overall status.
    """
    validation_summary = {
        "total_images": 0,
        "class_counts": {cls: 0 for cls in expected_classes},
        "missing_classes": [],
        "status": "valid"
    }

    # Check if output directory exists
    if not os.path.exists(output_dir):
        raise FileNotFoundError(f"Output directory '{output_dir}' does not exist.")

    # Iterate through images in the output directory
    for class_name in expected_classes:
        class_dir = os.path.join(output_dir, class_name)
        if os.path.exists(class_dir):
            image_files = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
            validation_summary["class_counts"][class_name] = len(image_files)
            validation_summary["total_images"] += len(image_files)
        else:
            validation_summary["missing_classes"].append(class_name)

    # Check for missing classes
    if validation_summary["missing_classes"]:
        validation_summary["status"] = "invalid"

    return validation_summary

if __name__ == "__main__":
    output_directory = "output"  # Update with your output directory path
    expected_classes = ["healthy", "caries", "cavity", "crack"]  # Update with your expected classes

    result = validate_output(output_directory, expected_classes)
    print(json.dumps(result, indent=4))