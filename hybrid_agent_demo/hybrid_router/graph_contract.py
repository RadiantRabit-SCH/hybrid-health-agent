#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""LangGraph State 与 Supervisor 分发契约。

RouteDecision.to_dict() 是普通路由、审核和路由审计的唯一事实来源；safety_decision
独立记录急症和Scene门控。本模块不执行L1/L2或派生另一套路由规则。
契约变更必须提升 GRAPH_STATE_SCHEMA_VERSION。
"""

from typing import Annotated, Any, Dict, Final, List, Literal, Mapping, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


def _merge_evidence(current: List[Dict[str, Any]], update: Any) -> List[Dict[str, Any]]:
    """并行结果默认追加；显式replace仅用于动态证据整批刷新。"""

    if isinstance(update, Mapping) and update.get("replace") is True:
        return list(update.get("items") or ())
    return current + list(update or ())


GRAPH_STATE_SCHEMA_VERSION: Final = "1.4.0"

GraphPhase = Literal[
    "triage",
    "scene_gate",
    "routing",
    "awaiting_clarification",
    "reactive",
    "followup_validation",
    "parallel_evidence",
    "resolve_conflicts",
    "synthesize",
    "compliance",
    "awaiting_review",
    "persist",
    "completed",
    "blocked",
]
ReviewStatus = Literal[
    "not_started",
    "not_required",
    "pending",
    "refreshing_evidence",
    "approved",
    "approved_with_edits",
    "rejected",
    "blocked_compliance",
    "blocked_stale_evidence",
]
SupervisorTarget = Literal[
    "blocked_response",
    "clarify_interrupt",
    "reactive_subgraph",
    "deliberative_subgraph",
]


class HybridGraphState(TypedDict):
    """图内共享状态；所有字段由 create_initial_graph_state 初始化。"""

    schema_version: str
    case_id: str
    scene_id: str
    created_at: str
    as_of_date: str
    user_query: str
    patient_profile: Optional[Dict[str, Any]]
    supplemental_info: str
    slots: Dict[str, Any]
    context_flags: Dict[str, Any]

    urgent_flags: List[str]
    safety_decision: Optional[Dict[str, Any]]
    route_decision: Optional[Dict[str, Any]]
    clarification: Optional[Dict[str, Any]]
    clarification_attempts: int
    policy_query: Optional[Dict[str, Any]]
    settlement_block: Optional[Dict[str, Any]]

    # Send 并行 Worker 通过 reducer 合并证据，禁止覆盖其他 Worker 的结果。
    evidence_items: Annotated[List[Dict[str, Any]], _merge_evidence]
    evidence_refresh: Optional[Dict[str, Any]]
    evidence_revision: int
    evidence_refresh_history: List[Dict[str, Any]]
    conflict_report: Optional[Dict[str, Any]]
    compliance_report: Optional[Dict[str, Any]]
    doctor_review: Optional[Dict[str, Any]]
    review_status: ReviewStatus

    draft_response: Optional[str]
    draft_version: int
    draft_revisions: List[Dict[str, Any]]
    superseded_approvals: List[Dict[str, Any]]
    final_response: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]
    audit_id: Optional[str]
    current_phase: GraphPhase
    error: Optional[Dict[str, Any]]


SUPERVISOR_DISPATCH_TABLE: Final[Mapping[str, SupervisorTarget]] = {
    "blocked": "blocked_response",
    "clarify": "clarify_interrupt",
    "reactive": "reactive_subgraph",
    "hybrid_followup": "reactive_subgraph",
    "deliberative": "deliberative_subgraph",
}


def create_initial_graph_state(
    *,
    case_id: str,
    scene_id: str,
    user_query: str,
    created_at: str,
    as_of_date: str,
    patient_profile: Optional[Mapping[str, Any]] = None,
    supplemental_info: str = "",
    slots: Optional[Mapping[str, Any]] = None,
    context_flags: Optional[Mapping[str, Any]] = None,
) -> HybridGraphState:
    """创建固定版本的初始状态；患者上下文与路由槽位保持分离。"""

    return {
        "schema_version": GRAPH_STATE_SCHEMA_VERSION,
        "case_id": case_id,
        "scene_id": scene_id,
        "created_at": created_at,
        "as_of_date": as_of_date,
        "user_query": user_query,
        "patient_profile": dict(patient_profile) if patient_profile is not None else None,
        "supplemental_info": supplemental_info,
        "slots": dict(slots or {}),
        "context_flags": dict(context_flags or {}),
        "urgent_flags": [],
        "safety_decision": None,
        "route_decision": None,
        "clarification": None,
        "clarification_attempts": 0,
        "policy_query": None,
        "settlement_block": None,
        "evidence_items": [],
        "evidence_refresh": None,
        "evidence_revision": 0,
        "evidence_refresh_history": [],
        "conflict_report": None,
        "compliance_report": None,
        "doctor_review": None,
        "review_status": "not_started",
        "draft_response": None,
        "draft_version": 0,
        "draft_revisions": [],
        "superseded_approvals": [],
        "final_response": None,
        "messages": [],
        "audit_id": None,
        "current_phase": "triage",
        "error": None,
    }


def supervisor_dispatch(state: HybridGraphState) -> SupervisorTarget:
    """按 blocked → clarify → route 的固定优先级选择下游节点。"""

    decision = state.get("route_decision")
    if not isinstance(decision, Mapping):
        raise ValueError("Supervisor需要完整的route_decision")

    next_action = decision.get("next_action")
    if next_action in ("blocked", "clarify"):
        return SUPERVISOR_DISPATCH_TABLE[next_action]
    if decision.get("missing_slots"):
        return SUPERVISOR_DISPATCH_TABLE["clarify"]
    if next_action != "execute":
        raise ValueError(f"未知next_action: {next_action!r}")

    route = decision.get("route")
    if route not in ("reactive", "hybrid_followup", "deliberative"):
        raise ValueError(f"未知route: {route!r}")
    return SUPERVISOR_DISPATCH_TABLE[route]
