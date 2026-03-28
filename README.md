# ml-training-pipeline-poc

A Python simulation of an end-to-end ML platform — covering feature engineering, model training with cross-validation, hyperparameter optimisation, model registry with lifecycle staging, and production drift monitoring.

## Overview

This POC demonstrates core Machine Learning Engineering capabilities without requiring GPU or cloud infrastructure. It is structured as three independent engines with a comprehensive test suite.

## Modules

### `ml_training_pipeline.py`
Feature engineering and model training simulation:
- `FeatureEngineer` — scaling, imputation, polynomial expansion, interaction features
- `MLTrainer` — train with simulated metrics (classification/regression), cross-validation, fold tracking
- `HyperparamOptimiser` — random search over parameter grids, best trial selection (supports RMSE minimisation)
- Models: `GRADIENT_BOOSTING`, `RANDOM_FOREST`, `LOGISTIC_REGRESSION`, `NEURAL_NETWORK`

### `model_registry.py`
Model versioning and lifecycle management:
- `ModelRegistry` — log model versions, stage transitions with auto-archiving of superseded production versions
- `ModelVersion` — version number, stage, metrics, params, tags, parent version tracking
- Stages: `EXPERIMENTAL` → `STAGING` → `PRODUCTION` → `ARCHIVED`
- `get_lineage()` — full lineage report: promoted/archived versions, transition count, production version
- `compare_versions()` — metric delta between any two versions

### `drift_monitor.py`
Production model monitoring and alerting:
- `DriftMonitor` — feature drift detection (PSI-based), prediction distribution drift
- `FeatureStats` — reference statistics for baseline comparison
- Drift classification: `NO_DRIFT` / `MINOR_DRIFT` / `SIGNIFICANT_DRIFT` / `SEVERE_DRIFT`
- `generate_report()` — full monitoring report with health status and performance degradation %
- Alert lifecycle: raise critical/warning alerts, resolve by ID

## Test Suite

```bash
pytest test_ml_platform.py -v
```

39 tests — 100% pass rate:
- `TestFeatureEngineer` (6 tests) — polynomial expansion, interaction features, scaler storage
- `TestMLTrainer` (11 tests) — training metrics, regression/classification, cross-validation, MTTR
- `TestHyperparamOptimiser` (3 tests) — random search, best trial selection, RMSE minimisation
- `TestModelRegistry` (10 tests) — versioning, staging, production promotion, auto-archiving, lineage
- `TestDriftMonitor` (9 tests) — no-drift baseline, mean shift detection, prediction drift, alerts, resolve

## Setup

```bash
pip install -r requirements.txt
pytest test_ml_platform.py -v
```

## Architecture

```
ml-training-pipeline-poc/
├── ml_training_pipeline.py   # Feature engineering + training + hyperopt
├── model_registry.py         # Model versioning + lifecycle staging
├── drift_monitor.py          # Drift detection + monitoring alerts
└── test_ml_platform.py       # 39-test pytest suite
```

## Key Concepts Demonstrated

| Concept | Module | Detail |
|---|---|---|
| Feature engineering | `FeatureEngineer` | Polynomial expansion, interaction terms, scaling, imputation |
| Cross-validation | `MLTrainer.cross_validate()` | N-fold CV with mean/std metrics, best fold tracking |
| Hyperparameter search | `HyperparamOptimiser` | Random search, supports both maximisation (accuracy) and minimisation (RMSE) |
| Model versioning | `ModelRegistry` | Semantic versioning, metric comparison, parent-version lineage |
| Stage promotion | `transition_stage()` | EXPERIMENTAL → STAGING → PRODUCTION with auto-archive of prior prod |
| PSI drift detection | `DriftMonitor` | Mean/std shift scoring → NO/MINOR/SIGNIFICANT/SEVERE classification |
| Performance monitoring | `generate_report()` | Degradation %, health status, critical/warning alerts |
