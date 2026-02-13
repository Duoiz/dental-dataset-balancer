# Dental Dataset Balancer

This project aims to balance a dental dataset for training a detection model that identifies both healthy and damaged teeth. The dataset includes various classes of teeth and damage types, ensuring a comprehensive training set for improved model performance.

## Project Structure

```
dental-dataset-balancer
├── src
│   ├── main.py
│   ├── config.py
│   ├── analyzer
│   │   ├── __init__.py
│   │   ├── dataset_stats.py
│   │   └── class_distribution.py
│   ├── balancer
│   │   ├── __init__.py
│   │   ├── oversampler.py
│   │   ├── undersampler.py
│   │   └── augmentation.py
│   ├── augmentation
│   │   ├── __init__.py
│   │   ├── transforms.py
│   │   └── dental_specific.py
│   ├── utils
│   │   ├── __init__.py
│   │   ├── yolo_parser.py
│   │   ├── file_utils.py
│   │   └── visualization.py
│   └── validators
│       ├── __init__.py
│       └── label_validator.py
├── configs
│   ├── balance_config.yaml
│   └── augmentation_config.yaml
├── scripts
│   ├── analyze_distribution.py
│   ├── balance_dataset.py
│   ├── generate_augmented.py
│   └── validate_output.py
├── notebooks
│   └── exploration.ipynb
├── tests
│   ├── __init__.py
│   ├── test_analyzer.py
│   ├── test_balancer.py
│   └── test_augmentation.py
├── input
│   └── .gitkeep
├── output
│   └── .gitkeep
├── requirements.txt
├── setup.py
├── .gitignore
└── README.md
```

## Features

- **Dataset Analysis**: Analyze the distribution of classes within the dataset to identify imbalances.
- **Balancing Techniques**: Implement oversampling and undersampling methods to ensure a balanced dataset.
- **Data Augmentation**: Apply various augmentation techniques to enhance the diversity of the dataset.
- **Validation**: Validate the integrity of the dataset and the success of the balancing and augmentation processes.

## Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd dental-dataset-balancer
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. **Analyze Class Distribution**:
   Run the analysis script to visualize the class distribution:
   ```
   python scripts/analyze_distribution.py
   ```

2. **Balance the Dataset**:
   Execute the balancing script to adjust the dataset:
   ```
   python scripts/balance_dataset.py
   ```

3. **Generate Augmented Images**:
   Create augmented images based on the original dataset:
   ```
   python scripts/generate_augmented.py
   ```

4. **Validate Output**:
   Ensure the output dataset is correctly balanced and augmented:
   ```
   python scripts/validate_output.py
   ```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.