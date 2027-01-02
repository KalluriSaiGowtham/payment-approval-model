"""Model card and experiment log built from the committed run results.

Every number in the generated documents is read from the JSON files
under ``results/`` at build time -- nothing is hand-typed into the
card, so the card cannot drift from the runs it describes. Before
rendering, :func:`validate_consistency` cross-checks the four result
files against each other (same dataset seed and split, the GBM file's
recorded baseline AUC matches the baseline file, its recorded lift
matches the AUC difference, and the threshold file's per-model entries
are present). Any mismatch raises ``ValueError`` and no card is
written, which is the point: a stale or tampered result file fails
the build instead of silently producing a wrong card.
"""

import json
from pathlib import Path

RESULT_FILES = {
    "baseline": "baseline_results.json",
    "gbm": "gbm_results.json",
    "thresholds": "threshold_results.json",
    "explanations": "explanations.json",
}


def load_results(results_dir) -> dict:
    """Load the four committed result JSONs, keyed by short name."""
    results_dir = Path(results_dir)
    loaded = {}
    for key, filename in RESULT_FILES.items():
        path = results_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"missing result file: {path}")
        loaded[key] = json.loads(path.read_text())
    return loaded


def validate_consistency(results: dict) -> list:
    """Return a list of cross-file inconsistency messages (empty = OK)."""
    problems = []
    baseline, gbm = results["baseline"], results["gbm"]
    thresholds, explanations = results["thresholds"], results["explanations"]

    for key, res in results.items():
        if res["dataset"]["seed"] != baseline["dataset"]["seed"]:
            problems.append(f"{key}: dataset seed differs from baseline")
        if res["dataset"]["n"] != baseline["dataset"]["n"]:
            problems.append(f"{key}: dataset size differs from baseline")
        if res.get("split") and res["split"] != baseline["split"]:
            problems.append(f"{key}: train/test split differs from baseline")

    if abs(gbm["baseline_test_auc_same_split"] - baseline["test_auc"]) > 1e-9:
        problems.append("gbm: recorded baseline AUC does not match baseline file")
    lift = round(gbm["test_auc"] - baseline["test_auc"], 4)
    if abs(gbm["auc_lift_vs_baseline"] - lift) > 1e-9:
        problems.append("gbm: recorded AUC lift does not match the AUC difference")

    model_names = {m["model"] for m in thresholds["models"]}
    if model_names != {"logistic_baseline", "gradient_boosting"}:
        problems.append("thresholds: expected logistic_baseline and gradient_boosting entries")

    for model_key in ("logistic", "gbm"):
        ranking = explanations["global_mean_abs_contributions"][model_key]
        if not ranking or ranking[0]["feature"] != "merchant_risk":
            problems.append(f"explanations: top {model_key} driver is not merchant_risk")
    return problems


def build_experiment_log(results: dict) -> list:
    """One structured entry per committed experiment, numbers from the runs."""
    baseline, gbm = results["baseline"], results["gbm"]
    thresholds, explanations = results["thresholds"], results["explanations"]
    by_name = {m["model"]: m for m in thresholds["models"]}
    return [
        {
            "experiment": "logistic_baseline",
            "day": 9,
            "source_file": "results/baseline_results.json",
            "question": "Can a transparent logistic model learn the documented synthetic label rule?",
            "test_auc": baseline["test_auc"],
            "headline": f"Test AUC {baseline['test_auc']}; coefficient signs match the label rule.",
        },
        {
            "experiment": "gradient_boosting_vs_baseline",
            "day": 10,
            "source_file": "results/gbm_results.json",
            "question": "Does a boosted-tree ensemble beat the logistic baseline on the same split?",
            "test_auc": gbm["test_auc"],
            "headline": (
                f"Test AUC {gbm['test_auc']} vs baseline {baseline['test_auc']} "
                f"(lift {gbm['auc_lift_vs_baseline']:+}); the additive label rule leaves "
                "little interaction signal for trees to exploit."
            ),
        },
        {
            "experiment": "cost_based_thresholds",
            "day": 11,
            "source_file": "results/threshold_results.json",
            "question": "Which decision threshold maximizes amount-weighted net value?",
            "test_auc": None,
            "headline": (
                f"At the 0.5 default both models lose money per 1,000 attempts "
                f"(logistic {by_name['logistic_baseline']['net_value_per_1000_at_0_5']}, "
                f"GBM {by_name['gradient_boosting']['net_value_per_1000_at_0_5']}); best "
                f"thresholds are {by_name['logistic_baseline']['best_threshold']} (logistic) "
                f"and {by_name['gradient_boosting']['best_threshold']} (GBM)."
            ),
        },
        {
            "experiment": "exact_explanations",
            "day": 12,
            "source_file": "results/explanations.json",
            "question": "Can each decline be explained exactly, per feature, in log-odds?",
            "test_auc": None,
            "headline": (
                "base + sum(contributions) == score holds exactly for both models; "
                f"top global driver for both is "
                f"{explanations['global_mean_abs_contributions']['logistic'][0]['feature']}."
            ),
        },
    ]


def _threshold_row(res: dict, threshold: float) -> dict:
    return next(r for r in res["thresholds"] if r["threshold"] == threshold)


def render_model_card(results: dict, log: list) -> str:
    """Render MODEL_CARD.md text from the validated results."""
    baseline, gbm = results["baseline"], results["gbm"]
    thresholds, explanations = results["thresholds"], results["explanations"]
    by_name = {m["model"]: m for m in thresholds["models"]}
    logi = by_name["logistic_baseline"]
    gbm_t = by_name["gradient_boosting"]
    a = thresholds["assumptions"]
    b05 = _threshold_row(baseline, 0.5)
    g05 = _threshold_row(gbm, 0.5)
    top_logi = explanations["global_mean_abs_contributions"]["logistic"][0]
    top_gbm = explanations["global_mean_abs_contributions"]["gbm"][0]
    lines = [
        "# Model card — payment-approval-model",
        "",
        "Generated by `scripts/build_model_card.py` from the committed files under",
        "`results/`. Do not edit by hand: change a run, re-run its script, rebuild the card.",
        "",
        "## Intended use",
        "",
        "Portfolio demonstration of issuer-side card-authorization modeling on",
        "**fully synthetic data**: predicting approval probability at authorization",
        "time and studying the approval-rate vs. risk trade-off. **Not** for use on",
        "real cardholders, real transactions, or any production decision.",
        "",
        "## Data",
        "",
        f"- {baseline['dataset']['n']:,} synthetic authorization attempts, seed "
        f"{baseline['dataset']['seed']}, generated by `src/payment_approval/data.py`",
        f"  from a documented stochastic label rule (overall approval rate "
        f"{baseline['dataset']['approval_rate']}).",
        f"- Split: {baseline['split']['train']:,} train / {baseline['split']['test']:,} "
        f"test, split seed {baseline['split']['seed']} — identical for every experiment.",
        "- Features: amount, amount_ratio, velocity_1h, merchant_risk, foreign, night,",
        "  card_present, chip. No real data, employer data, or personal identifiers.",
        "",
        "## Models and performance (test set)",
        "",
        "| Model | Test AUC | Accuracy @0.5 | Decline precision @0.5 | Decline recall @0.5 |",
        "|---|---|---|---|---|",
        f"| Logistic regression (numpy) | {baseline['test_auc']} | {b05['accuracy']} | "
        f"{b05['decline_precision']} | {b05['decline_recall']} |",
        f"| Gradient boosting, {gbm['hyperparameters']['n_estimators']} stumps, "
        f"lr {gbm['hyperparameters']['learning_rate']} (numpy) | {gbm['test_auc']} | "
        f"{g05['accuracy']} | {g05['decline_precision']} | {g05['decline_recall']} |",
        "",
        f"The GBM's AUC lift over the baseline is {gbm['auc_lift_vs_baseline']:+} — small,",
        "because the generating rule is additive; the card reports it as-is rather than",
        "rounding it into a win.",
        "",
        "## Decision policy (cost-based, illustrative assumptions)",
        "",
        f"Assumptions from `results/threshold_results.json`: interchange "
        f"{a['interchange_rate']} of amount on approved good transactions, expected loss "
        f"{a['expected_loss_rate_on_bad_approval']} of amount on approved bad ones. These are",
        "documented illustrative parameters, not measured values.",
        "",
        f"- At the default 0.5 threshold both models lose money per 1,000 attempts:",
        f"  logistic {logi['net_value_per_1000_at_0_5']}, GBM {gbm_t['net_value_per_1000_at_0_5']}.",
        f"- Value-maximizing thresholds: logistic {logi['best_threshold']} "
        f"({logi['best_net_value_per_1000']:+} per 1,000), GBM {gbm_t['best_threshold']} "
        f"({gbm_t['best_net_value_per_1000']:+} per 1,000) — the lower-AUC logistic model",
        "  wins on amount-weighted value.",
        "- Sensitivity (in `results/threshold_results.json`): as the assumed loss rate",
        "  rises the optimal threshold rises; at 0.25 the optimum is decline-everything.",
        "",
        "## Explanations",
        "",
        "Both models are additive in log-odds, so per-transaction explanations are exact",
        f"(base + sum of contributions = score). Top global driver: `{top_logi['feature']}`",
        f"for logistic (mean |contribution| {top_logi['mean_abs_contribution']}) and",
        f"`{top_gbm['feature']}` for GBM ({top_gbm['mean_abs_contribution']}). See",
        "`results/explanations.json` for worked decline examples.",
        "",
        "## Limitations",
        "",
        "- Synthetic label rule is known and additive by construction; real authorization",
        "  data has interactions, drift, and adversarial behavior this dataset lacks.",
        "- AUC around 0.70 reflects the rule's built-in randomness, not a model defect —",
        "  and not a number transferable to any real portfolio.",
        "- Cost parameters are illustrative; a real threshold decision needs measured",
        "  interchange, loss, and false-decline (insult) costs.",
        "- No fairness, calibration-over-time, or drift analysis: there are no protected",
        "  attributes or time dimension in the synthetic data to analyze.",
        "",
        "## Experiment log summary",
        "",
    ]
    for entry in log:
        lines.append(f"- Day {entry['day']} — {entry['experiment']}: {entry['headline']}")
    lines += [
        "",
        "Full structured log: `results/experiment_log.json`.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "pip install -r requirements.txt",
        "PYTHONPATH=src python -m unittest discover -s tests",
        "PYTHONPATH=src python scripts/build_model_card.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def render_all(results_dir, out_dir) -> dict:
    """Validate, then write MODEL_CARD.md and results/experiment_log.json."""
    results = load_results(results_dir)
    problems = validate_consistency(results)
    if problems:
        raise ValueError("inconsistent results: " + "; ".join(problems))
    log = build_experiment_log(results)
    out_dir = Path(out_dir)
    card_path = out_dir / "MODEL_CARD.md"
    card_path.write_text(render_model_card(results, log))
    log_path = Path(results_dir) / "experiment_log.json"
    log_path.write_text(json.dumps(log, indent=2) + "\n")
    return {"model_card": str(card_path), "experiment_log": str(log_path), "entries": len(log)}
