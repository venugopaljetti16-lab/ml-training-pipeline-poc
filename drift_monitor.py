"""
Model monitoring: prediction drift, data drift, and alert management.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DriftType(Enum):
    PREDICTION_DRIFT = "prediction_drift"
    DATA_DRIFT = "data_drift"
    CONCEPT_DRIFT = "concept_drift"
    LABEL_DRIFT = "label_drift"


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class DriftStatus(Enum):
    NO_DRIFT = "no_drift"
    MINOR_DRIFT = "minor_drift"
    SIGNIFICANT_DRIFT = "significant_drift"
    SEVERE_DRIFT = "severe_drift"


@dataclass
class FeatureStats:
    feature_name: str
    mean: float
    std: float
    min_val: float
    max_val: float
    null_rate: float
    n_samples: int


@dataclass
class DriftResult:
    feature_name: str
    drift_type: DriftType
    drift_score: float          # 0.0 = no drift, 1.0 = complete drift
    p_value: float              # simulated statistical test p-value
    status: DriftStatus
    reference_stats: Optional[FeatureStats] = None
    current_stats: Optional[FeatureStats] = None

    @property
    def is_drifted(self) -> bool:
        return self.status != DriftStatus.NO_DRIFT


@dataclass
class MonitoringAlert:
    alert_id: str
    model_name: str
    drift_type: DriftType
    severity: AlertSeverity
    feature: str
    drift_score: float
    message: str
    resolved: bool = False


@dataclass
class MonitoringReport:
    model_name: str
    model_version: int
    n_features_monitored: int
    drifted_features: list[str]
    drift_results: list[DriftResult]
    alerts: list[MonitoringAlert]
    overall_health: str         # "healthy" | "degraded" | "critical"
    performance_degradation_pct: float

    @property
    def has_drift(self) -> bool:
        return len(self.drifted_features) > 0


class DriftMonitor:
    """Detects feature drift and generates monitoring alerts."""

    DRIFT_THRESHOLDS = {
        DriftStatus.NO_DRIFT: 0.1,
        DriftStatus.MINOR_DRIFT: 0.25,
        DriftStatus.SIGNIFICANT_DRIFT: 0.5,
        DriftStatus.SEVERE_DRIFT: 1.0,
    }

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._reference_stats: dict[str, FeatureStats] = {}
        self._alerts: list[MonitoringAlert] = []
        self._alert_counter = 0

    def set_reference(self, stats: list[FeatureStats]) -> None:
        for s in stats:
            self._reference_stats[s.feature_name] = s

    def _classify_drift(self, score: float) -> DriftStatus:
        if score < self.DRIFT_THRESHOLDS[DriftStatus.NO_DRIFT]:
            return DriftStatus.NO_DRIFT
        elif score < self.DRIFT_THRESHOLDS[DriftStatus.MINOR_DRIFT]:
            return DriftStatus.MINOR_DRIFT
        elif score < self.DRIFT_THRESHOLDS[DriftStatus.SIGNIFICANT_DRIFT]:
            return DriftStatus.SIGNIFICANT_DRIFT
        else:
            return DriftStatus.SEVERE_DRIFT

    def detect_feature_drift(
        self, current_stats: list[FeatureStats]
    ) -> list[DriftResult]:
        results = []
        for cs in current_stats:
            ref = self._reference_stats.get(cs.feature_name)
            if not ref:
                continue

            # Simulate PSI (Population Stability Index) calculation
            mean_shift = abs(cs.mean - ref.mean) / (ref.std + 1e-8)
            std_shift = abs(cs.std - ref.std) / (ref.std + 1e-8)
            null_shift = abs(cs.null_rate - ref.null_rate)

            drift_score = min(1.0, (mean_shift * 0.5 + std_shift * 0.3 + null_shift * 0.2))
            p_value = max(0.001, 1.0 - drift_score + self._rng.uniform(-0.05, 0.05))

            status = self._classify_drift(drift_score)
            results.append(DriftResult(
                feature_name=cs.feature_name,
                drift_type=DriftType.DATA_DRIFT,
                drift_score=drift_score,
                p_value=p_value,
                status=status,
                reference_stats=ref,
                current_stats=cs,
            ))
        return results

    def detect_prediction_drift(
        self,
        reference_positive_rate: float,
        current_positive_rate: float,
        model_name: str,
        model_version: int,
    ) -> DriftResult:
        drift_score = abs(reference_positive_rate - current_positive_rate)
        status = self._classify_drift(drift_score)
        p_value = max(0.001, 1.0 - drift_score * 2)

        return DriftResult(
            feature_name="prediction_distribution",
            drift_type=DriftType.PREDICTION_DRIFT,
            drift_score=drift_score,
            p_value=p_value,
            status=status,
        )

    def generate_report(
        self,
        model_name: str,
        model_version: int,
        current_stats: list[FeatureStats],
        reference_positive_rate: float,
        current_positive_rate: float,
        current_performance: float,
        baseline_performance: float,
    ) -> MonitoringReport:
        feature_drifts = self.detect_feature_drift(current_stats)
        pred_drift = self.detect_prediction_drift(
            reference_positive_rate, current_positive_rate, model_name, model_version
        )
        all_drifts = feature_drifts + [pred_drift]

        drifted_features = [d.feature_name for d in all_drifts if d.is_drifted]
        alerts = []

        for dr in all_drifts:
            if dr.status == DriftStatus.SEVERE_DRIFT:
                self._alert_counter += 1
                alerts.append(MonitoringAlert(
                    alert_id=f"alert_{self._alert_counter:04d}",
                    model_name=model_name,
                    drift_type=dr.drift_type,
                    severity=AlertSeverity.CRITICAL,
                    feature=dr.feature_name,
                    drift_score=dr.drift_score,
                    message=f"CRITICAL: Severe drift detected in {dr.feature_name} (score={dr.drift_score:.3f})",
                ))
            elif dr.status == DriftStatus.SIGNIFICANT_DRIFT:
                self._alert_counter += 1
                alerts.append(MonitoringAlert(
                    alert_id=f"alert_{self._alert_counter:04d}",
                    model_name=model_name,
                    drift_type=dr.drift_type,
                    severity=AlertSeverity.WARNING,
                    feature=dr.feature_name,
                    drift_score=dr.drift_score,
                    message=f"WARNING: Significant drift in {dr.feature_name} (score={dr.drift_score:.3f})",
                ))

        perf_degradation = max(0.0, (baseline_performance - current_performance) / baseline_performance)

        critical_alerts = [a for a in alerts if a.severity == AlertSeverity.CRITICAL]
        warning_alerts = [a for a in alerts if a.severity == AlertSeverity.WARNING]

        if critical_alerts or perf_degradation > 0.1:
            health = "critical"
        elif warning_alerts or perf_degradation > 0.05:
            health = "degraded"
        else:
            health = "healthy"

        self._alerts.extend(alerts)

        return MonitoringReport(
            model_name=model_name,
            model_version=model_version,
            n_features_monitored=len(current_stats),
            drifted_features=drifted_features,
            drift_results=all_drifts,
            alerts=alerts,
            overall_health=health,
            performance_degradation_pct=perf_degradation * 100,
        )

    def get_open_alerts(self) -> list[MonitoringAlert]:
        return [a for a in self._alerts if not a.resolved]

    def resolve_alert(self, alert_id: str) -> bool:
        for alert in self._alerts:
            if alert.alert_id == alert_id:
                alert.resolved = True
                return True
        return False
