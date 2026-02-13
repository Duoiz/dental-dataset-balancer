# dental-dataset-balancer/dental-dataset-balancer/src/config.py

import os

class Config:
    def __init__(self):
        # Input and output directories
        self.input_dir = os.path.join(os.getcwd(), 'input')
        self.output_dir = os.path.join(os.getcwd(), 'output')

        # Balancing parameters
        self.target_distribution = {
            'healthy': 1000,  # Target number of healthy teeth images
            'caries': 800,    # Target number of caries images
            'cavity': 800,    # Target number of cavity images
            'crack': 800      # Target number of crack images
        }
        
        # Augmentation parameters
        self.augmentation_params = {
            'rotation_range': 15,  # Degrees
            'width_shift_range': 0.1,  # Fraction of total width
            'height_shift_range': 0.1,  # Fraction of total height
            'shear_range': 0.1,  # Shear intensity
            'zoom_range': 0.1,   # Zoom range
            'horizontal_flip': True,  # Randomly flip images
            'fill_mode': 'nearest'  # Fill mode for new pixels
        }