#!/usr/bin/env python
"""Log the existing Stage 2 evaluation results to MLflow without reevaluating."""

import json
import sys
from pathlib import Path

# Add project root to sys.path so this script also runs from another directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.tracking import MLflowTracker
from src.utils.path_helpers import resolve_path


RUN_NAME = "stage2_mobilenetv2_evaluation"
MODEL_FILENAME = "vehicle_mobilenetv2_stage2.keras"
METRICS_PATH = Path("outputs/evaluation/final_stage2/metrics.json")
CONFUSION_MATRIX_PATH = Path("outputs/evaluation/final_stage2/confusion_matrix.png")


def main() -> int:
    """Log the saved metrics and artifacts as one evaluation-only run."""
    metrics_path = resolve_path(METRICS_PATH)
    confusion_matrix_path = resolve_path(CONFUSION_MATRIX_PATH)
    for path in (metrics_path, confusion_matrix_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation artifact not found: {path}")

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = metrics_data["classification_report"]
    metrics = {
        "eval_accuracy": float(metrics_data["accuracy"]),
        "eval_macro_f1": float(report["macro avg"]["f1-score"]),
        "eval_weighted_f1": float(report["weighted avg"]["f1-score"]),
    }

    tracker = MLflowTracker(config=load_config().tracking)
    if not tracker.is_enabled:
        raise RuntimeError("MLflow tracking is disabled in the project configuration.")

    tracker.setup_experiment()
    tracker.start_run(
        run_name=RUN_NAME,
        tags={"run_type": "evaluation_only"},
    )
    try:
        tracker.log_params({"model_filename": MODEL_FILENAME})
        tracker.log_metrics(metrics)
        tracker.log_artifact(metrics_path, artifact_path="evaluation")
        tracker.log_artifact(confusion_matrix_path, artifact_path="evaluation")
    except Exception:
        tracker.end_run(status="FAILED")
        raise
    else:
        run_id = tracker.active_run.info.run_id
        tracker.end_run()

    print(f"Logged existing Stage 2 evaluation to MLflow run {run_id} ({RUN_NAME}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
