"""
Model registry: versioning, staging, promotion, and lineage tracking.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ModelStage(Enum):
    EXPERIMENTAL = "experimental"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class TransitionReason(Enum):
    BETTER_PERFORMANCE = "better_performance"
    SCHEDULED_REFRESH = "scheduled_refresh"
    DRIFT_DETECTED = "drift_detected"
    ROLLBACK = "rollback"
    INITIAL_DEPLOYMENT = "initial_deployment"


@dataclass
class ModelVersion:
    name: str
    version: int
    stage: ModelStage
    run_id: str
    metrics: dict[str, float]
    params: dict
    tags: dict[str, str] = field(default_factory=dict)
    description: str = ""
    parent_version: Optional[int] = None

    @property
    def is_production(self) -> bool:
        return self.stage == ModelStage.PRODUCTION

    @property
    def model_uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


@dataclass
class StageTransition:
    model_name: str
    version: int
    from_stage: ModelStage
    to_stage: ModelStage
    reason: TransitionReason
    triggered_by: str = "system"
    comment: str = ""


@dataclass
class ModelLineage:
    model_name: str
    versions: list[int]
    production_version: Optional[int]
    total_transitions: int
    promoted_versions: list[int]
    archived_versions: list[int]


class ModelRegistry:
    """Tracks model versions, stages, and lifecycle transitions."""

    def __init__(self):
        self._models: dict[str, list[ModelVersion]] = {}
        self._transitions: list[StageTransition] = []

    def register_model(self, name: str) -> None:
        if name not in self._models:
            self._models[name] = []

    def log_model(
        self,
        name: str,
        run_id: str,
        metrics: dict[str, float],
        params: dict,
        tags: dict[str, str] = None,
        description: str = "",
        parent_version: Optional[int] = None,
    ) -> ModelVersion:
        self.register_model(name)
        version = len(self._models[name]) + 1
        mv = ModelVersion(
            name=name,
            version=version,
            stage=ModelStage.EXPERIMENTAL,
            run_id=run_id,
            metrics=metrics,
            params=params,
            tags=tags or {},
            description=description,
            parent_version=parent_version,
        )
        self._models[name].append(mv)
        return mv

    def transition_stage(
        self,
        name: str,
        version: int,
        to_stage: ModelStage,
        reason: TransitionReason = TransitionReason.SCHEDULED_REFRESH,
        triggered_by: str = "system",
        comment: str = "",
    ) -> StageTransition:
        mv = self.get_version(name, version)
        if not mv:
            raise KeyError(f"Model version not found: {name} v{version}")

        old_stage = mv.stage

        # If promoting to production, archive existing production version
        if to_stage == ModelStage.PRODUCTION:
            for other in self._models[name]:
                if other.version != version and other.stage == ModelStage.PRODUCTION:
                    other.stage = ModelStage.ARCHIVED
                    self._transitions.append(StageTransition(
                        model_name=name,
                        version=other.version,
                        from_stage=ModelStage.PRODUCTION,
                        to_stage=ModelStage.ARCHIVED,
                        reason=TransitionReason.ROLLBACK,
                        triggered_by=triggered_by,
                        comment="Auto-archived on new production promotion",
                    ))

        mv.stage = to_stage
        transition = StageTransition(
            model_name=name,
            version=version,
            from_stage=old_stage,
            to_stage=to_stage,
            reason=reason,
            triggered_by=triggered_by,
            comment=comment,
        )
        self._transitions.append(transition)
        return transition

    def get_version(self, name: str, version: int) -> Optional[ModelVersion]:
        for mv in self._models.get(name, []):
            if mv.version == version:
                return mv
        return None

    def get_production_version(self, name: str) -> Optional[ModelVersion]:
        for mv in self._models.get(name, []):
            if mv.stage == ModelStage.PRODUCTION:
                return mv
        return None

    def get_latest_version(self, name: str, stage: Optional[ModelStage] = None) -> Optional[ModelVersion]:
        versions = self._models.get(name, [])
        if stage:
            versions = [v for v in versions if v.stage == stage]
        return versions[-1] if versions else None

    def list_versions(self, name: str, stage: Optional[ModelStage] = None) -> list[ModelVersion]:
        versions = self._models.get(name, [])
        if stage:
            return [v for v in versions if v.stage == stage]
        return list(versions)

    def get_lineage(self, name: str) -> ModelLineage:
        versions = self._models.get(name, [])
        prod = self.get_production_version(name)
        promoted = [v.version for v in versions if v.stage in (ModelStage.PRODUCTION, ModelStage.STAGING)]
        archived = [v.version for v in versions if v.stage == ModelStage.ARCHIVED]
        transitions_for_model = [t for t in self._transitions if t.model_name == name]
        return ModelLineage(
            model_name=name,
            versions=[v.version for v in versions],
            production_version=prod.version if prod else None,
            total_transitions=len(transitions_for_model),
            promoted_versions=promoted,
            archived_versions=archived,
        )

    def compare_versions(
        self, name: str, version_a: int, version_b: int, metric: str
    ) -> dict:
        a = self.get_version(name, version_a)
        b = self.get_version(name, version_b)
        if not a or not b:
            raise KeyError("One or both versions not found")
        score_a = a.metrics.get(metric, 0.0)
        score_b = b.metrics.get(metric, 0.0)
        return {
            "metric": metric,
            "version_a": {"version": version_a, "score": score_a},
            "version_b": {"version": version_b, "score": score_b},
            "better_version": version_a if score_a >= score_b else version_b,
            "delta": abs(score_a - score_b),
        }
