from setuptools import setup, find_packages

setup(
    name="dental-dataset-balancer",
    version="0.1.0",
    author="Kyler Lee Perez",
    author_email="Duoisarfolsio@gmail.com",
    description="A tool for balancing dental datasets, incorporating healthy and damaged teeth.",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "opencv-python",
        "Pillow",
        "PyYAML",
        "matplotlib",
        "scikit-learn",
        "imbalanced-learn",
    ],
    entry_points={
        "console_scripts": [
            "analyze_distribution=scripts.analyze_distribution:main",
            "balance_dataset=scripts.balance_dataset:main",
            "generate_augmented=scripts.generate_augmented:main",
            "validate_output=scripts.validate_output:main",
        ],
    },
)