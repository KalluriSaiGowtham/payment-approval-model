"""Synthetic card-authorization data generator.

Generates fully synthetic authorization attempts (no real cardholder data).
Each record describes one authorization attempt with features a real issuer
model would see, plus a binary ``approved`` label produced by a documented
stochastic rule, so the dataset is reproducible from a seed and the label
process is transparent rather than invented.

Label rule (logit of approval probability):
    base 2.2
    - 1.1 * amount_ratio_z      (amount far above the card's typical spend)
    - 0.9 * high_risk_merchant  (merchant category flagged high risk)
    - 0.8 * foreign             (cross-border transaction)
    - 0.6 * night               (00:00-05:00 local)
    - 0.35 * velocity_1h        (attempts in the last hour, capped effect)
    - 1.3 * card_present=0 and amount > 500 (large card-not-present)
    + 0.5 * chip                (chip-present transactions approve more)
    + noise (standard normal * 0.4)

The label is then sampled Bernoulli(sigmoid(logit)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = [
    "amount",
    "amount_ratio",
    "velocity_1h",
    "merchant_risk",
    "foreign",
    "night",
    "card_present",
    "chip",
]

MERCHANT_CATEGORIES = [
    ("grocery", 0.05),
    ("fuel", 0.05),
    ("restaurant", 0.10),
    ("retail", 0.15),
    ("online_retail", 0.35),
    ("travel", 0.45),
    ("digital_goods", 0.65),
    ("cash_like", 0.85),
]


@dataclass
class Dataset:
    X: np.ndarray  # shape (n, len(FEATURE_NAMES)), float
    y: np.ndarray  # shape (n,), 0/1 approved
    feature_names: list[str]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = 5000, seed: int = 42) -> Dataset:
    """Generate ``n`` synthetic authorization attempts."""
    rng = np.random.default_rng(seed)

    # Cardholder typical spend (lognormal), then this attempt's amount.
    typical = rng.lognormal(mean=3.6, sigma=0.7, size=n)  # ~ $37 median
    amount_ratio = rng.lognormal(mean=0.0, sigma=0.8, size=n)
    amount = typical * amount_ratio

    velocity_1h = rng.poisson(lam=0.6, size=n).astype(float)
    cat_idx = rng.integers(0, len(MERCHANT_CATEGORIES), size=n)
    merchant_risk = np.array([MERCHANT_CATEGORIES[i][1] for i in cat_idx])
    high_risk = (merchant_risk >= 0.6).astype(float)

    foreign = rng.binomial(1, 0.06, size=n).astype(float)
    hour = rng.integers(0, 24, size=n)
    night = ((hour >= 0) & (hour < 5)).astype(float)
    card_present = rng.binomial(1, 0.72, size=n).astype(float)
    chip = card_present * rng.binomial(1, 0.85, size=n)

    amount_ratio_z = np.log1p(amount_ratio)
    large_cnp = ((card_present == 0) & (amount > 500)).astype(float)

    logit = (
        2.2
        - 1.1 * amount_ratio_z
        - 0.9 * high_risk
        - 0.8 * foreign
        - 0.6 * night
        - 0.35 * np.minimum(velocity_1h, 4)
        - 1.3 * large_cnp
        + 0.5 * chip
        + rng.normal(0.0, 0.4, size=n)
    )
    y = rng.binomial(1, _sigmoid(logit)).astype(int)

    X = np.column_stack(
        [
            amount,
            amount_ratio,
            velocity_1h,
            merchant_risk,
            foreign,
            night,
            card_present,
            chip,
        ]
    ).astype(float)
    return Dataset(X=X, y=y, feature_names=list(FEATURE_NAMES))


def approval_rate(y: np.ndarray) -> float:
    return float(np.mean(y)) if len(y) else math.nan
