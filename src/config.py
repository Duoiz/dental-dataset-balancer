"""Configuration module for the dental dataset balancer."""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any


class Config:
    """Configuration for the dental dataset balancer pipeline."""

    def __init__(
        self,
        input_dir: str = "input",
        output_dir: str = "output",
        target_count: Optional[int] = None,
        undersample_target: Optional[int] = None,
        oversample_target: Optional[int] = None,
        undersample_strategy: str = "random",
        oversample_strategy: str = "duplicate",
        augmentation_types: Optional[List[str]] = None,
        augmentation_target: Optional[int] = None,
        class_names: Optional[Dict[int, str]] = None,
    ):
        self.input_dir = os.path.abspath(input_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.target_count = target_count
        self.undersample_target = undersample_target or target_count
        self.oversample_target = oversample_target or target_count
        self.undersample_strategy = undersample_strategy
        self.oversample_strategy = oversample_strategy
        self.augmentation_types = augmentation_types or [
            "flip", "brightness", "contrast"
        ]
        self.augmentation_target = augmentation_target or target_count
        self.class_names = class_names or {}

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from a YAML file.

        Args:
            yaml_path: Path to the YAML configuration file.

        Returns:
            Config instance populated from the YAML file.
        """
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f) or {}

        balance = data.get("balance", {})
        augmentation = data.get("augmentation", {})
        paths = data.get("paths", {})

        return cls(
            input_dir=paths.get("input_dir", "input"),
            output_dir=paths.get("output_dir", "output"),
            target_count=balance.get("target_count"),
            undersample_target=balance.get("undersample_target"),
            oversample_target=balance.get("oversample_target"),
            undersample_strategy=balance.get("undersample_strategy", "random"),
            oversample_strategy=balance.get("oversample_strategy", "duplicate"),
            augmentation_types=augmentation.get("types", ["flip", "brightness", "contrast"]),
            augmentation_target=augmentation.get("target_count"),
            class_names=data.get("class_names", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config to a dictionary."""
        return {
            "paths": {
                "input_dir": self.input_dir,
                "output_dir": self.output_dir,
            },
            "balance": {
                "target_count": self.target_count,
                "undersample_target": self.undersample_target,
                "oversample_target": self.oversample_target,
                "undersample_strategy": self.undersample_strategy,
                "oversample_strategy": self.oversample_strategy,
            },
            "augmentation": {
                "types": self.augmentation_types,
                "target_count": self.augmentation_target,
            },
            "class_names": self.class_names,
        }