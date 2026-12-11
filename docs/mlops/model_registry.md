# MLflow Model Registry and Release Management

This guide describes the model registry workflow implemented in this project. Run the PowerShell commands from the repository root; they use the project virtual environment and the tracking settings in `configs/config.yaml` (`vehicle-type-classification`, `sqlite:///mlflow.db`).

The registered model is **`vehicle-classifier`**.

## Baseline registration

The existing baseline checkpoint, `models/vehicle_classifier_best.keras`, was registered as Version 1 by `scripts/register_baseline.py`. The script logs its evaluation metrics and artifacts, logs the checkpoint as a run artifact, and registers that artifact as a model version.

```powershell
.\venv\Scripts\python.exe scripts/register_baseline.py
```

This is a registration operation. Do not rerun it to inspect the registry; each successful execution registers another version.

## List registered versions

`MLflowTracker.list_model_versions()` returns the versions for the configured model:

```powershell
.\venv\Scripts\python.exe -c "from src.tracking import MLflowTracker; [print(f'{version.name} version {version.version}') for version in MLflowTracker().list_model_versions()]"
```

## Test the staging alias

The staging test retrieves the `staging` alias, downloads its registered model artifact, loads it through `VehicleClassifier`, and predicts on `data/classification-dataset/Car/Image_1.jpg`:

```powershell
.\venv\Scripts\python.exe scripts/test_staging_model.py
```

## Assign and test production

Assign a chosen registered version to the `production` alias with the tracker's existing `set_model_alias()` method. This example assigns Version 1; use the version you intend to promote:

```powershell
.\venv\Scripts\python.exe -c "from src.tracking import MLflowTracker; MLflowTracker().set_model_alias(alias='production', version=1)"
```

The production test retrieves the production alias, downloads the model, loads it through `VehicleClassifier`, and predicts on the same Car image:

```powershell
.\venv\Scripts\python.exe scripts/test_production_model.py
```

To roll back production, assign the alias to a previous registered version using the same command and that version number. For example, to point production back to Version 1:

```powershell
.\venv\Scripts\python.exe -c "from src.tracking import MLflowTracker; MLflowTracker().set_model_alias(alias='production', version=1)"
```

Assigning the production alias changes which registered model version the alias resolves to. It does **not** deploy a live application or start a serving endpoint.

## Optional registration during future training

By default, `scripts/train.py` does not register a model. Add `--register-model` to a future training command to register the best trained checkpoint:

```powershell
.\venv\Scripts\python.exe scripts/train.py --register-model
```

This command runs training and registers the resulting best checkpoint; it does not promote the model to production.

Add `--assign-staging-alias` together with `--register-model` to assign the newly registered version to staging:

```powershell
.\venv\Scripts\python.exe scripts/train.py --register-model --assign-staging-alias
```

`--assign-staging-alias` has an effect only with `--register-model`. The training CLI does not assign the production alias automatically.
