"""Tests for logging the saved Stage 2 evaluation without reevaluating it."""

import json
from types import SimpleNamespace

from scripts import log_stage2_evaluation as logging_script


def test_logs_saved_metrics_and_artifacts_in_one_evaluation_only_run(monkeypatch, tmp_path):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({
        "accuracy": 0.95,
        "classification_report": {
            "macro avg": {"f1-score": 0.94},
            "weighted avg": {"f1-score": 0.949},
        },
    }), encoding="utf-8")
    confusion_path = tmp_path / "confusion_matrix.png"
    confusion_path.write_bytes(b"existing plot")

    def fake_resolve(path):
        return metrics_path if path == logging_script.METRICS_PATH else confusion_path

    class FakeTracker:
        is_enabled = True

        def __init__(self, config):
            self.config = config
            self.active_run = None
            self.started_runs = []
            self.params = []
            self.metrics = []
            self.artifacts = []
            self.end_statuses = []
            tracker_instances.append(self)

        def setup_experiment(self):
            return "experiment-id"

        def start_run(self, run_name, tags):
            self.started_runs.append((run_name, tags))
            self.active_run = SimpleNamespace(info=SimpleNamespace(run_id="run-id"))

        def log_params(self, params):
            self.params.append(params)

        def log_metrics(self, metrics):
            self.metrics.append(metrics)

        def log_artifact(self, local_path, artifact_path):
            self.artifacts.append((local_path, artifact_path))

        def end_run(self, status="FINISHED"):
            self.end_statuses.append(status)
            self.active_run = None

    tracker_instances = []
    monkeypatch.setattr(logging_script, "resolve_path", fake_resolve)
    monkeypatch.setattr(logging_script, "load_config", lambda: SimpleNamespace(tracking="tracking-config"))
    monkeypatch.setattr(logging_script, "MLflowTracker", FakeTracker)

    assert logging_script.main() == 0

    tracker = tracker_instances[0]
    assert len(tracker.started_runs) == 1
    assert tracker.started_runs == [
        ("stage2_mobilenetv2_evaluation", {"run_type": "evaluation_only"})
    ]
    assert tracker.params == [{"model_filename": "vehicle_mobilenetv2_stage2.keras"}]
    assert tracker.metrics == [{
        "eval_accuracy": 0.95,
        "eval_macro_f1": 0.94,
        "eval_weighted_f1": 0.949,
    }]
    assert tracker.artifacts == [
        (metrics_path, "evaluation"),
        (confusion_path, "evaluation"),
    ]
    assert tracker.end_statuses == ["FINISHED"]
