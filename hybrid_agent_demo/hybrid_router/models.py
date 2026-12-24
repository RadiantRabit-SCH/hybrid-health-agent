#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""两级路由的公开输入配置与输出模型。"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple

from .rules import ClarificationRequest
from .scene_pack import ReviewerRole, RiskLevel, RouteMode, TaskIntent, WorkerName


@dataclass(frozen=True)
class RouterConfig:
    low_confidence_threshold: float = 0.75
    deliberative_budget_ms: int = 30000
    require_approved_scene: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.low_confidence_threshold) or not 0 <= self.low_confidence_threshold <= 1:
            raise ValueError("low_confidence_threshold必须为0到1的有限数值")
        if self.deliberative_budget_ms <= 0:
            raise ValueError("deliberative_budget_ms必须为正数")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionPolicy:
    remaining_budget_ms: int
    allow_partial: bool
    partial_output_scope: Optional[str]
    compliance_required: bool = True
    hitl_required: bool = False
    deadline_ms: Optional[int] = None


@dataclass(frozen=True)
class RouteDecision:
    route: RouteMode
    task_ids: Tuple[str, ...]
    intent: TaskIntent
    risk_level: RiskLevel
    confidence: float
    confidence_source: str
    required_workers: Tuple[WorkerName, ...]
    reviewer_roles: Tuple[ReviewerRole, ...]
    hitl_required: bool
    conditional_review_triggers: Tuple[str, ...]
    next_action: Literal["execute", "clarify", "blocked"]
    missing_slots: Tuple[str, ...]
    clarifications: Tuple[ClarificationRequest, ...]
    escalated: bool
    upgrade_from: Optional[str]
    reasons: Tuple[str, ...]
    degraded: bool
    execution_policy: ExecutionPolicy
    scene_id: str
    scene_version: str
    audit: Dict[str, Any]
    mandatory_reviewer_roles: Tuple[ReviewerRole, ...] = ()
    conditional_reviewer_roles: Dict[str, Tuple[ReviewerRole, ...]] = field(default_factory=dict)
    evidence_freshness: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
