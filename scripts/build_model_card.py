"""Build MODEL_CARD.md and results/experiment_log.json from the committed results.

Run from the repo root:
    PYTHONPATH=src python scripts/build_model_card.py

Fails (non-zero exit, nothing written) if the four result files under
results/ are inconsistent with each other — see
payment_approval.card.validate_consistency.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.card import render_all

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out = render_all(ROOT / "results", ROOT)
    print(f"wrote {out['model_card']}")
    print(f"wrote {out['experiment_log']} ({out['entries']} experiments)")


if __name__ == "__main__":
    main()
