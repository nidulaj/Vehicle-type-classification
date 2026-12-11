
import sys
import hashlib
import json
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.tracking import MLflowTracker


def main():
    cfg = load_config()

    model_path = Path("models/vehicle_classifier_best.keras")
    metrics_path = Path("outputs/evaluation/metrics.json")

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    tracker = MLflowTracker(cfg.tracking)
    tracker.start_run(
        run_name="baseline_mobilenetv2_v1",
        tags={
            "run_type": "baseline_registration",
            "pretrained_source": "notebook_03",
            "validated_phase": "phase7",
        },
    )

    with tracker:
        run_id = tracker.active_run.info.run_id

        tracker.log_params({
            "model_architecture": "MobileNetV2",
            "num_classes": cfg.classifier.num_classes,
            "checkpoint_file": str(model_path),
            "checkpoint_sha256": sha256,
            "val_samples": int(
                metrics_data["classification_report"]["macro avg"]["support"]
            ),
        })

        report = metrics_data["classification_report"]

        tracker.log_metrics({
            "eval_accuracy": metrics_data["accuracy"],
            "eval_macro_f1": report["macro avg"]["f1-score"],
            "eval_weighted_f1": report["weighted avg"]["f1-score"],
        })

        tracker.log_artifact(
            str(metrics_path),
            artifact_path="evaluation",
        )

        tracker.log_artifact(
            "outputs/evaluation/confusion_matrix.png",
            artifact_path="evaluation",
        )

        tracker.log_model_checkpoint(
            model_path,
            artifact_path="model_checkpoint",
        )

        registered_version = tracker.register_model(
            model_uri=f"runs:/{run_id}/model_checkpoint/vehicle_classifier_best.keras",
            model_name="vehicle-classifier",
            tags={
                "eval_accuracy": f"{metrics_data['accuracy']:.4f}",
                "run_type": "baseline_registration",
            },
        )

        print(
            f"Registered '{registered_version.name}' "
            f"version {registered_version.version} "
            f"from run {run_id}"
        )


if __name__ == "__main__":
    main()
