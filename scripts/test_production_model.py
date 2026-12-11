"""Test loading the MLflow production model and making one prediction."""

import sys
from pathlib import Path

import cv2
import mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier import VehicleClassifier
from src.tracking import MLflowTracker


def main():
    # 1. Find the model assigned to the production alias
    tracker = MLflowTracker()
    mv = tracker.get_model_by_alias(alias="production")

    print(f"Model: {mv.name}")
    print(f"Version: {mv.version}")

    # 2. Download the registered model artifact using the production alias
    model_uri = "models:/vehicle-classifier@production"

    local_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri,
            tracking_uri=tracker.config.tracking_uri,
        )
    )

    if local_path.is_dir():
        keras_files = list(local_path.glob("*.keras"))
        if not keras_files:
            raise FileNotFoundError("No .keras model found in downloaded artifact.")
        local_path = keras_files[0]

    print(f"Downloaded model: {local_path}")

    # 3. Load through the existing classifier
    classifier = VehicleClassifier(model_path=local_path)

    # 4. Read the same existing Car image used by the staging check
    image_path = (
        PROJECT_ROOT
        / "data"
        / "classification-dataset"
        / "Car"
        / "Image_1.jpg"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # 5. Predict
    predicted_class, confidence = classifier.predict(image)

    print("\nPrediction result")
    print("-----------------")
    print(f"Image: {image_path.name}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
