"""
ML training pipeline: feature engineering, experiment tracking, cross-validation.
"""

from __future__ import annotations
import random
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ModelType(Enum):
    GRADIENT_BOOSTING = "gradient_boosting"
    RANDOM_FOREST = "random_forest"
    LOGISTIC_REGRESSION = "logistic_regression"
    NEURAL_NETWORK = "neural_network"


class MetricName(Enum):
    ACCURACY = "accuracy"
    F1_SCORE = "f1_score"
    AUC_ROC = "auc_roc"
    PRECISION = "precision"
    RECALL = "recall"
    RMSE = "rmse"
    MAE = "mae"


@dataclass
class Dataset:
    name: str
    n_samples: int
    n_features: int
    task: str          # "classification" | "regression"
    features: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.features:
            self.features = [f"feature_{i}" for i in range(self.n_features)]


@dataclass
class FeatureSet:
    dataset_name: str
    features_used: list[str]
    engineered_features: list[str]
    scaler: str           # "standard" | "minmax" | "robust" | "none"
    imputation: str       # "mean" | "median" | "knn" | "none"
    n_total_features: int


@dataclass
class TrainingRun:
    run_id: str
    model_type: ModelType
    hyperparams: dict
    train_metrics: dict[str, float]
    val_metrics: dict[str, float]
    feature_set: FeatureSet
    duration_seconds: float
    fold: Optional[int] = None


@dataclass
class CrossValidationResult:
    run_ids: list[str]
    n_folds: int
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]
    best_fold: int
    best_val_score: float
    metric_name: str


class FeatureEngineer:
    """Simulates feature engineering: scaling, imputation, feature creation."""

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def fit_transform(
        self,
        dataset: Dataset,
        scaler: str = "standard",
        imputation: str = "mean",
        poly_degree: int = 1,
        interaction_features: bool = False,
    ) -> FeatureSet:
        engineered = []

        if poly_degree >= 2:
            for f in dataset.features[:3]:  # limit poly expansion
                engineered.append(f"{f}_squared")

        if interaction_features and len(dataset.features) >= 2:
            engineered.append(f"{dataset.features[0]}_x_{dataset.features[1]}")
            engineered.append(f"{dataset.features[0]}_x_{dataset.features[2]}" if len(dataset.features) > 2 else f"{dataset.features[0]}_x_{dataset.features[1]}_2")

        return FeatureSet(
            dataset_name=dataset.name,
            features_used=dataset.features[:],
            engineered_features=engineered,
            scaler=scaler,
            imputation=imputation,
            n_total_features=len(dataset.features) + len(engineered),
        )


class MLTrainer:
    """Simulates ML model training with experiment tracking."""

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._run_counter = 0

    def _generate_run_id(self) -> str:
        self._run_counter += 1
        return f"run_{self._run_counter:04d}_{self._rng.randint(1000, 9999)}"

    def _simulate_metrics(
        self, model_type: ModelType, hyperparams: dict, task: str
    ) -> tuple[dict[str, float], dict[str, float]]:
        base = {
            ModelType.GRADIENT_BOOSTING: 0.88,
            ModelType.RANDOM_FOREST: 0.85,
            ModelType.LOGISTIC_REGRESSION: 0.78,
            ModelType.NEURAL_NETWORK: 0.87,
        }[model_type]

        # Hyperparameter influence
        n_estimators = hyperparams.get("n_estimators", 100)
        lr = hyperparams.get("learning_rate", 0.1)
        hp_boost = min(0.05, (n_estimators / 2000) + (lr * 0.5))
        score = min(0.98, base + hp_boost + self._rng.uniform(-0.02, 0.02))

        if task == "classification":
            train_m = {
                MetricName.ACCURACY.value: min(0.99, score + 0.02),
                MetricName.F1_SCORE.value: min(0.99, score + 0.01),
                MetricName.AUC_ROC.value: min(0.999, score + 0.03),
            }
            val_m = {
                MetricName.ACCURACY.value: score,
                MetricName.F1_SCORE.value: max(0.5, score - 0.02),
                MetricName.AUC_ROC.value: min(0.99, score + 0.01),
            }
        else:
            rmse = max(0.01, 1.0 - score + self._rng.uniform(0, 0.05))
            train_m = {MetricName.RMSE.value: rmse * 0.9, MetricName.MAE.value: rmse * 0.7}
            val_m = {MetricName.RMSE.value: rmse, MetricName.MAE.value: rmse * 0.75}

        return train_m, val_m

    def train(
        self,
        model_type: ModelType,
        feature_set: FeatureSet,
        hyperparams: dict,
        task: str = "classification",
        fold: Optional[int] = None,
    ) -> TrainingRun:
        run_id = self._generate_run_id()
        train_m, val_m = self._simulate_metrics(model_type, hyperparams, task)
        duration = self._rng.uniform(2.5, 45.0)

        return TrainingRun(
            run_id=run_id,
            model_type=model_type,
            hyperparams=hyperparams,
            train_metrics=train_m,
            val_metrics=val_m,
            feature_set=feature_set,
            duration_seconds=duration,
            fold=fold,
        )

    def cross_validate(
        self,
        model_type: ModelType,
        feature_set: FeatureSet,
        hyperparams: dict,
        n_folds: int = 5,
        task: str = "classification",
        primary_metric: str = "accuracy",
    ) -> CrossValidationResult:
        runs = []
        for fold in range(n_folds):
            run = self.train(model_type, feature_set, hyperparams, task=task, fold=fold)
            runs.append(run)

        all_metrics = list(runs[0].val_metrics.keys())
        mean_metrics = {}
        std_metrics = {}

        for metric in all_metrics:
            vals = [r.val_metrics[metric] for r in runs]
            mean_metrics[metric] = sum(vals) / len(vals)
            variance = sum((v - mean_metrics[metric]) ** 2 for v in vals) / len(vals)
            std_metrics[metric] = math.sqrt(variance)

        primary = primary_metric if primary_metric in mean_metrics else list(mean_metrics.keys())[0]
        scores_by_fold = [(r.val_metrics.get(primary, 0.0), i) for i, r in enumerate(runs)]

        # For classification metrics higher is better; for RMSE/MAE lower is better
        if primary in (MetricName.RMSE.value, MetricName.MAE.value):
            best_score, best_fold = min(scores_by_fold)
        else:
            best_score, best_fold = max(scores_by_fold)

        return CrossValidationResult(
            run_ids=[r.run_id for r in runs],
            n_folds=n_folds,
            mean_metrics=mean_metrics,
            std_metrics=std_metrics,
            best_fold=best_fold,
            best_val_score=best_score,
            metric_name=primary,
        )


class HyperparamOptimiser:
    """Grid/random search over hyperparameter space."""

    def __init__(self, seed: int = 42):
        self._trainer = MLTrainer(seed=seed)

    def random_search(
        self,
        model_type: ModelType,
        feature_set: FeatureSet,
        param_grid: dict[str, list],
        n_trials: int = 10,
        task: str = "classification",
        primary_metric: str = "accuracy",
        n_folds: int = 3,
    ) -> list[tuple[dict, CrossValidationResult]]:
        rng = random.Random(99)
        results = []

        for _ in range(n_trials):
            params = {k: rng.choice(v) for k, v in param_grid.items()}
            cv = self._trainer.cross_validate(
                model_type, feature_set, params,
                n_folds=n_folds, task=task, primary_metric=primary_metric,
            )
            results.append((params, cv))

        return results

    def best_trial(
        self,
        results: list[tuple[dict, CrossValidationResult]],
        primary_metric: str = "accuracy",
    ) -> tuple[dict, CrossValidationResult]:
        is_lower_better = primary_metric in (MetricName.RMSE.value, MetricName.MAE.value)

        def score(item):
            cv = item[1]
            return cv.mean_metrics.get(primary_metric, 0.0)

        return min(results, key=score) if is_lower_better else max(results, key=score)
