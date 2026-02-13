from setuptools import setup, find_packages

setup(
    name="dental-dataset-balancer",
    version="0.1.0",
    author="Kyler Lee Perez",
    author_email="Duoisarfolsio@gmail.com",
    description="A tool for balancing dental datasets in YOLO format.",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "Pillow",
        "PyYAML",
        "matplotlib",
    ],
    extras_require={
        "dev": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "dental-balance=src.main:main",
        ],
    },
)