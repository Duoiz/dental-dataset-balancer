def validate_labels(labels, expected_classes):
    """
    Validate the integrity of labels in the dataset.

    Args:
        labels (list): A list of label entries to validate.
        expected_classes (set): A set of expected class names.

    Returns:
        bool: True if all labels are valid, False otherwise.
        list: A list of invalid labels found during validation.
    """
    invalid_labels = []

    for label in labels:
        if label not in expected_classes:
            invalid_labels.append(label)

    return len(invalid_labels) == 0, invalid_labels


def check_label_format(label):
    """
    Check if the label format is valid.

    Args:
        label (str): The label to check.

    Returns:
        bool: True if the label format is valid, False otherwise.
    """
    # Example format check: labels should be lowercase and contain no spaces
    return label.islower() and ' ' not in label


def validate_dataset_labels(dataset_labels, expected_classes):
    """
    Validate all labels in the dataset.

    Args:
        dataset_labels (dict): A dictionary mapping image filenames to their labels.
        expected_classes (set): A set of expected class names.

    Returns:
        dict: A summary of validation results, including counts of valid and invalid labels.
    """
    validation_summary = {
        'valid_labels': 0,
        'invalid_labels': 0,
        'invalid_entries': []
    }

    for filename, labels in dataset_labels.items():
        is_valid, invalid_labels = validate_labels(labels, expected_classes)
        if is_valid:
            validation_summary['valid_labels'] += 1
        else:
            validation_summary['invalid_labels'] += 1
            validation_summary['invalid_entries'].append({
                'filename': filename,
                'invalid_labels': invalid_labels
            })

    return validation_summary