"""Payment approval model: synthetic card-authorization data + baseline model."""

from .cost import best_threshold, evaluate_threshold, threshold_sweep
from .data import FEATURE_NAMES, Dataset, generate
from .explain import explain_gbm, explain_logistic, mean_abs_contributions, top_drivers
from .gbm import GradientBoostedApprovalModel
from .model import LogisticApprovalModel, auc_score, threshold_metrics, train_test_split

__all__ = [
    "FEATURE_NAMES",
    "Dataset",
    "generate",
    "GradientBoostedApprovalModel",
    "LogisticApprovalModel",
    "auc_score",
    "threshold_metrics",
    "train_test_split",
    "evaluate_threshold",
    "threshold_sweep",
    "best_threshold",
    "explain_logistic",
    "explain_gbm",
    "mean_abs_contributions",
    "top_drivers",
]
