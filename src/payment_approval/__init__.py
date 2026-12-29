"""Payment approval model: synthetic card-authorization data + baseline model."""

from .data import FEATURE_NAMES, Dataset, generate
from .model import LogisticApprovalModel, auc_score, threshold_metrics, train_test_split

__all__ = [
    "FEATURE_NAMES",
    "Dataset",
    "generate",
    "LogisticApprovalModel",
    "auc_score",
    "threshold_metrics",
    "train_test_split",
]
