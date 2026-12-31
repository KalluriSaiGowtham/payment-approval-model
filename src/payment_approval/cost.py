"""Cost-based threshold analysis for authorization decisions.

A probability threshold is a business decision, not just a modeling one:
approving earns interchange on good transactions but creates expected
losses on bad ones, while declining avoids the loss but forfeits the
revenue. This module makes that trade-off explicit with two documented,
illustrative assumptions (they are parameters, not measured values):

- ``interchange_rate`` (default 0.015): the issuer earns 1.5% of the
  amount on an approved transaction that is truly good (label 1).
- ``expected_loss_rate`` (default 0.05): an approved transaction that is
  truly bad (label 0) costs, in expectation, 5% of its amount. This
  folds together the probability that a bad approval becomes a
  chargeback/fraud loss and the share of the amount that is lost when
  it does — most bad approvals never become losses, and losses are
  often partial, but the rate is still several times the interchange
  rate, which is why the value-maximizing threshold sits above 0.5.
  At a much higher assumed loss rate (0.25) the sweep's optimum is to
  decline everything, i.e. this model would not be worth deploying
  under those economics; the analysis script reports that sensitivity.

Net value of a threshold on a labeled set is therefore::

    sum(amount * interchange_rate   for approved label-1 rows)
    - sum(amount * expected_loss_rate for approved label-0 rows)

Declined rows contribute 0 (their forfeited interchange shows up as a
smaller first term, not as a separate cost). All amounts come from the
synthetic generator's ``amount`` feature (column 0), so every number
this module produces is reproducible from the committed data code.
"""

from __future__ import annotations

import numpy as np

from .model import threshold_metrics

AMOUNT_COLUMN = 0


def evaluate_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    interchange_rate: float = 0.015,
    expected_loss_rate: float = 0.05,
) -> dict:
    """Net value and decision metrics at one approval threshold."""
    approve = proba >= threshold
    good_approved = approve & (y_true == 1)
    bad_approved = approve & (y_true == 0)
    revenue = float(np.sum(amounts[good_approved]) * interchange_rate)
    loss = float(np.sum(amounts[bad_approved]) * expected_loss_rate)
    n = len(y_true)
    metrics = threshold_metrics(y_true, proba, threshold)
    return {
        "threshold": float(threshold),
        "net_value": revenue - loss,
        "net_value_per_1000": (revenue - loss) / n * 1000 if n else 0.0,
        "interchange_revenue": revenue,
        "expected_loss": loss,
        "n_approved": int(approve.sum()),
        "n_good_approved": int(good_approved.sum()),
        "n_bad_approved": int(bad_approved.sum()),
        **{k: v for k, v in metrics.items() if k != "threshold"},
    }


def threshold_sweep(
    y_true: np.ndarray,
    proba: np.ndarray,
    amounts: np.ndarray,
    thresholds=None,
    interchange_rate: float = 0.015,
    expected_loss_rate: float = 0.05,
) -> list[dict]:
    """Evaluate every threshold in ``thresholds`` (default 0.05..0.95)."""
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
    return [
        evaluate_threshold(
            y_true, proba, amounts, t, interchange_rate, expected_loss_rate
        )
        for t in thresholds
    ]


def best_threshold(sweep: list[dict]) -> dict:
    """Return the sweep row with the highest net value."""
    if not sweep:
        raise ValueError("empty sweep")
    return max(sweep, key=lambda row: row["net_value"])
