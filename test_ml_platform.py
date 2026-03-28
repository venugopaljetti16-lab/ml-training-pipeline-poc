"""
Test suite for the ML Training Pipeline POC.
"""

import pytest

from ml_training_pipeline import (
    CrossValidationResult,
    Dataset,
    FeatureEngineer,
    HyperparamOptimiser,
    MetricName,
    MLTrainer,
    ModelType,
    TrainingRun,
)
from model_registry import (
    ModelRegistry,
    ModelStage,
    ModelVersion,
    TransitionReason,
)
from drift_monitor import (
    AlertSeverity,
    DriftMonitor,
    DriftStatus,
    DriftType,
    FeatureStats,
)


# ===========================================================================
# TestFeatureEngineer
# ===========================================================================

class TestFeatureEngineer:

    def _make_dataset(self, n_features: int = 10) -> Dataset:
        return Dataset("test_ds", n_samples=1000, n_features=n_features, task="classification")

    def test_feature_set_has_correct_base_features(self):
        fe = FeatureEngineer()
        ds = self._make_dataset()
        fs = fe.fit_transform(ds)
        assert len(fs.features_used) == 10

    def test_poly_degree_2_adds_engineered_features(self):
        fe = FeatureEngineer()
        ds = self._make_dataset()
        fs = fe.fit_transform(ds, poly_degree=2)
        assert len(fs.engineered_features) > 0
        assert any("_squared" in f for f in fs.engineered_features)

    def test_interaction_features_added(self):
        fe = FeatureEngineer()
        ds = self._make_dataset(n_features=5)
        fs = fe.fit_transform(ds, interaction_features=True)
        assert any("_x_" in f for f in fs.engineered_features)

    def test_total_feature_count_includes_engineered(self):
        fe = FeatureEngineer()
        ds = self._make_dataset()
        fs = fe.fit_transform(ds, poly_degree=2)
        assert fs.n_total_features == len(fs.features_used) + len(fs.engineered_features)

    def test_no_engineering_returns_base_features_only(self):
        fe = FeatureEngineer()
        ds = self._make_dataset(n_features=8)
        fs = fe.fit_transform(ds)
        assert fs.n_total_features == 8
        assert fs.engineered_features == []

    def test_scaler_stored_correctly(self):
        fe = FeatureEngineer()
        ds = self._make_dataset()
        fs = fe.fit_transform(ds, scaler="robust")
        assert fs.scaler == "robust"


# ===========================================================================
# TestMLTrainer
# ===========================================================================

class TestMLTrainer:

    def _make_feature_set(self):
        fe = FeatureEngineer()
        ds = Dataset("ds", n_samples=5000, n_features=20, task="classification")
        return fe.fit_transform(ds)

    def test_train_returns_run_with_id(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        run = trainer.train(ModelType.GRADIENT_BOOSTING, fs, {"n_estimators": 100})
        assert run.run_id is not None
        assert len(run.run_id) > 0

    def test_train_metrics_present_for_classification(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        run = trainer.train(ModelType.RANDOM_FOREST, fs, {})
        assert MetricName.ACCURACY.value in run.val_metrics
        assert MetricName.AUC_ROC.value in run.val_metrics

    def test_train_metrics_present_for_regression(self):
        trainer = MLTrainer()
        ds = Dataset("reg", 1000, 10, task="regression")
        fe = FeatureEngineer()
        fs = fe.fit_transform(ds)
        run = trainer.train(ModelType.GRADIENT_BOOSTING, fs, {}, task="regression")
        assert MetricName.RMSE.value in run.val_metrics
        assert MetricName.MAE.value in run.val_metrics

    def test_train_metrics_in_valid_range(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        run = trainer.train(ModelType.NEURAL_NETWORK, fs, {"learning_rate": 0.01})
        for v in run.val_metrics.values():
            assert 0.0 <= v <= 1.0

    def test_train_accuracy_greater_than_threshold(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        run = trainer.train(ModelType.GRADIENT_BOOSTING, fs, {"n_estimators": 500})
        assert run.val_metrics[MetricName.ACCURACY.value] > 0.7

    def test_fold_stored_on_run(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        run = trainer.train(ModelType.LOGISTIC_REGRESSION, fs, {}, fold=2)
        assert run.fold == 2

    def test_cross_validate_returns_correct_n_folds(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        cv = trainer.cross_validate(ModelType.GRADIENT_BOOSTING, fs, {}, n_folds=5)
        assert cv.n_folds == 5
        assert len(cv.run_ids) == 5

    def test_cross_validate_mean_metrics_bounded(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        cv = trainer.cross_validate(ModelType.RANDOM_FOREST, fs, {}, n_folds=3)
        for v in cv.mean_metrics.values():
            assert 0.0 <= v <= 1.0

    def test_cross_validate_std_nonnegative(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        cv = trainer.cross_validate(ModelType.GRADIENT_BOOSTING, fs, {}, n_folds=4)
        for v in cv.std_metrics.values():
            assert v >= 0.0

    def test_cross_validate_best_fold_in_range(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        cv = trainer.cross_validate(ModelType.NEURAL_NETWORK, fs, {}, n_folds=5)
        assert 0 <= cv.best_fold < 5

    def test_run_ids_unique(self):
        trainer = MLTrainer()
        fs = self._make_feature_set()
        cv = trainer.cross_validate(ModelType.GRADIENT_BOOSTING, fs, {}, n_folds=5)
        assert len(set(cv.run_ids)) == 5


# ===========================================================================
# TestHyperparamOptimiser
# ===========================================================================

class TestHyperparamOptimiser:

    def _make_feature_set(self):
        fe = FeatureEngineer()
        ds = Dataset("opt_ds", 3000, 15, task="classification")
        return fe.fit_transform(ds)

    def test_random_search_returns_correct_n_trials(self):
        opt = HyperparamOptimiser()
        fs = self._make_feature_set()
        results = opt.random_search(
            ModelType.GRADIENT_BOOSTING, fs,
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
            n_trials=5,
        )
        assert len(results) == 5

    def test_best_trial_returns_highest_scoring(self):
        opt = HyperparamOptimiser()
        fs = self._make_feature_set()
        results = opt.random_search(
            ModelType.GRADIENT_BOOSTING, fs,
            {"n_estimators": [50, 100, 300]},
            n_trials=6,
        )
        best_params, best_cv = opt.best_trial(results, primary_metric="accuracy")
        all_scores = [r[1].mean_metrics.get("accuracy", 0.0) for r in results]
        assert best_cv.mean_metrics.get("accuracy", 0.0) == max(all_scores)

    def test_best_trial_rmse_returns_lowest(self):
        opt = HyperparamOptimiser()
        fe = FeatureEngineer()
        ds = Dataset("reg_ds", 2000, 10, task="regression")
        fs = fe.fit_transform(ds)
        results = opt.random_search(
            ModelType.GRADIENT_BOOSTING, fs,
            {"n_estimators": [100, 200]},
            n_trials=4, task="regression", primary_metric="rmse", n_folds=2,
        )
        _, best_cv = opt.best_trial(results, primary_metric="rmse")
        all_scores = [r[1].mean_metrics.get("rmse", 999.0) for r in results]
        assert best_cv.mean_metrics.get("rmse", 999.0) == min(all_scores)


# ===========================================================================
# TestModelRegistry
# ===========================================================================

class TestModelRegistry:

    def test_log_model_returns_version_1(self):
        reg = ModelRegistry()
        mv = reg.log_model("churn_model", "run_001", {"accuracy": 0.89}, {})
        assert mv.version == 1
        assert mv.stage == ModelStage.EXPERIMENTAL

    def test_log_model_increments_version(self):
        reg = ModelRegistry()
        reg.log_model("model", "run_001", {"accuracy": 0.85}, {})
        mv2 = reg.log_model("model", "run_002", {"accuracy": 0.88}, {})
        assert mv2.version == 2

    def test_transition_to_staging(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {}, {})
        t = reg.transition_stage("m", 1, ModelStage.STAGING)
        assert t.to_stage == ModelStage.STAGING
        assert reg.get_version("m", 1).stage == ModelStage.STAGING

    def test_transition_to_production(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {}, {})
        reg.transition_stage("m", 1, ModelStage.STAGING)
        reg.transition_stage("m", 1, ModelStage.PRODUCTION)
        assert reg.get_production_version("m").version == 1

    def test_promoting_new_version_archives_old(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {}, {})
        reg.log_model("m", "r2", {}, {})
        reg.transition_stage("m", 1, ModelStage.PRODUCTION)
        reg.transition_stage("m", 2, ModelStage.PRODUCTION)
        assert reg.get_version("m", 1).stage == ModelStage.ARCHIVED
        assert reg.get_production_version("m").version == 2

    def test_list_versions_by_stage(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {}, {})
        reg.log_model("m", "r2", {}, {})
        reg.transition_stage("m", 2, ModelStage.STAGING)
        staging = reg.list_versions("m", stage=ModelStage.STAGING)
        assert len(staging) == 1
        assert staging[0].version == 2

    def test_compare_versions_returns_better(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {"accuracy": 0.82}, {})
        reg.log_model("m", "r2", {"accuracy": 0.90}, {})
        result = reg.compare_versions("m", 1, 2, "accuracy")
        assert result["better_version"] == 2

    def test_lineage_tracks_production(self):
        reg = ModelRegistry()
        reg.log_model("m", "r1", {}, {})
        reg.transition_stage("m", 1, ModelStage.PRODUCTION)
        lineage = reg.get_lineage("m")
        assert lineage.production_version == 1
        assert 1 in lineage.versions

    def test_model_uri_format(self):
        reg = ModelRegistry()
        mv = reg.log_model("churn", "r1", {}, {})
        assert mv.model_uri == "models:/churn/1"

    def test_is_production_flag(self):
        reg = ModelRegistry()
        mv = reg.log_model("m", "r1", {}, {})
        assert not mv.is_production
        reg.transition_stage("m", 1, ModelStage.PRODUCTION)
        assert reg.get_version("m", 1).is_production


# ===========================================================================
# TestDriftMonitor
# ===========================================================================

class TestDriftMonitor:

    def _make_stats(self, name: str, mean: float, std: float, null_rate: float = 0.0) -> FeatureStats:
        return FeatureStats(name, mean=mean, std=std, min_val=mean-3*std,
                            max_val=mean+3*std, null_rate=null_rate, n_samples=1000)

    def test_no_drift_when_stats_identical(self):
        monitor = DriftMonitor()
        ref = [self._make_stats("age", 35.0, 8.0)]
        monitor.set_reference(ref)
        results = monitor.detect_feature_drift([self._make_stats("age", 35.0, 8.0)])
        assert results[0].status == DriftStatus.NO_DRIFT

    def test_drift_detected_on_large_mean_shift(self):
        monitor = DriftMonitor()
        ref = [self._make_stats("income", 50000.0, 10000.0)]
        monitor.set_reference(ref)
        # Shift mean by 3 standard deviations
        results = monitor.detect_feature_drift([self._make_stats("income", 80000.0, 10000.0)])
        assert results[0].is_drifted

    def test_prediction_drift_detected_on_large_rate_shift(self):
        monitor = DriftMonitor()
        result = monitor.detect_prediction_drift(0.1, 0.6, "churn_model", 1)
        assert result.is_drifted
        assert result.drift_type == DriftType.PREDICTION_DRIFT

    def test_prediction_no_drift_on_small_shift(self):
        monitor = DriftMonitor()
        result = monitor.detect_prediction_drift(0.30, 0.31, "model", 1)
        assert result.status == DriftStatus.NO_DRIFT

    def test_report_healthy_when_no_drift(self):
        monitor = DriftMonitor()
        ref = [self._make_stats("f1", 10.0, 2.0), self._make_stats("f2", 5.0, 1.0)]
        monitor.set_reference(ref)
        current = [self._make_stats("f1", 10.0, 2.0), self._make_stats("f2", 5.0, 1.0)]
        report = monitor.generate_report("m", 1, current, 0.3, 0.3, 0.90, 0.90)
        assert report.overall_health == "healthy"
        assert not report.has_drift

    def test_report_critical_on_performance_degradation(self):
        monitor = DriftMonitor()
        monitor.set_reference([])
        report = monitor.generate_report("m", 1, [], 0.3, 0.3, 0.70, 0.90)
        assert report.overall_health == "critical"
        assert report.performance_degradation_pct > 10.0

    def test_critical_alert_generated_on_severe_drift(self):
        monitor = DriftMonitor()
        ref = [self._make_stats("age", 35.0, 5.0)]
        monitor.set_reference(ref)
        # Very large shift to trigger SEVERE_DRIFT
        current = [self._make_stats("age", 100.0, 5.0)]
        report = monitor.generate_report("m", 1, current, 0.3, 0.3, 0.88, 0.90)
        critical = [a for a in report.alerts if a.severity == AlertSeverity.CRITICAL]
        assert len(critical) > 0

    def test_resolve_alert(self):
        monitor = DriftMonitor()
        ref = [self._make_stats("x", 10.0, 2.0)]
        monitor.set_reference(ref)
        current = [self._make_stats("x", 60.0, 2.0)]
        report = monitor.generate_report("m", 1, current, 0.3, 0.3, 0.88, 0.90)
        if report.alerts:
            aid = report.alerts[0].alert_id
            assert monitor.resolve_alert(aid)
            open_alerts = monitor.get_open_alerts()
            assert all(a.alert_id != aid for a in open_alerts)

    def test_n_features_monitored_in_report(self):
        monitor = DriftMonitor()
        features = [self._make_stats(f"f{i}", float(i), 1.0) for i in range(5)]
        monitor.set_reference(features)
        same = [self._make_stats(f"f{i}", float(i), 1.0) for i in range(5)]
        report = monitor.generate_report("m", 1, same, 0.3, 0.3, 0.88, 0.88)
        assert report.n_features_monitored == 5
