def read_image(file_path):
    """Read an image from the specified file path."""
    from PIL import Image
    return Image.open(file_path)

def write_image(image, file_path):
    """Write an image to the specified file path."""
    image.save(file_path)

def read_annotations(file_path):
    """Read annotations from a file."""
    with open(file_path, 'r') as file:
        return file.readlines()

def write_annotations(annotations, file_path):
    """Write annotations to a file."""
    with open(file_path, 'w') as file:
        file.writelines(annotations)

def list_files(directory, extension):
    """List all files in a directory with the specified extension."""
    import os
    return [f for f in os.listdir(directory) if f.endswith(extension)]