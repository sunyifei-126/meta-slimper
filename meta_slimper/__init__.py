"""A PyTorch research implementation of SlimPer personalized ranking."""

from .config import FeatureSchema, SlimPerConfig, SparseFeature
from .data import JsonlDataset, RequestCollator, make_loader
from .model import SlimPer
from .training import Trainer

__all__ = [
    "FeatureSchema",
    "SlimPerConfig",
    "SparseFeature",
    "JsonlDataset",
    "RequestCollator",
    "make_loader",
    "SlimPer",
    "Trainer",
]
__version__ = "0.1.0"
