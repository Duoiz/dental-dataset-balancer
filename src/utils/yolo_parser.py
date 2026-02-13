def parse_yolo_annotations(yolo_file_path):
    """
    Parses YOLO format annotations from a given file.

    Args:
        yolo_file_path (str): Path to the YOLO annotation file.

    Returns:
        list: A list of dictionaries containing parsed annotation data.
    """
    annotations = []
    with open(yolo_file_path, 'r') as file:
        for line in file.readlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue  # Skip invalid lines

            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            annotations.append({
                'class_id': class_id,
                'x_center': x_center,
                'y_center': y_center,
                'width': width,
                'height': height
            })
    return annotations


def convert_annotations_to_yolo_format(annotations, image_width, image_height):
    """
    Converts annotations to YOLO format.

    Args:
        annotations (list): List of annotations to convert.
        image_width (int): Width of the image.
        image_height (int): Height of the image.

    Returns:
        list: A list of strings in YOLO format.
    """
    yolo_lines = []
    for annotation in annotations:
        class_id = annotation['class_id']
        x_center = annotation['x_center'] / image_width
        y_center = annotation['y_center'] / image_height
        width = annotation['width'] / image_width
        height = annotation['height'] / image_height

        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines


def save_yolo_annotations(yolo_lines, output_file_path):
    """
    Saves YOLO format annotations to a file.

    Args:
        yolo_lines (list): List of YOLO formatted strings.
        output_file_path (str): Path to save the annotations.
    """
    with open(output_file_path, 'w') as file:
        file.write("\n".join(yolo_lines))