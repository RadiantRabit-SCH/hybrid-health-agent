#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""HybridRouter 的 LangGraph 入口及缺槽澄清闭环。

入口强制执行急症分诊和Scene人群门控，再进入Router。Reactive与Deliberative子图均可注入；
有效补槽后必须重新执行Scene Gate和Router，禁止沿用旧RouteDecision取证。
"""

import json
from typing import Any, Dict, Mapping, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from .graph_contract import (
    GRAPH_STATE_SCHEMA_VERSION,
    HybridGraphState,
    supervisor_dispatch,
)
from .router import HybridRouter
from .safety_gate import emergency_response_text, scene_scope_violation, triage_emergency


def route_after_clarification(state: HybridGraphState) -> str:
    status = (state.get("clarification") or {}).get("status")
    if status not in ("accepted", "invalid", "exhausted"):
        raise ValueError(f"未知澄清状态: {status!r}")
    return status


def create_router_entry_graph(
    router: HybridRouter,
    *,
    reactive_graph: Optional[Any] = None,
    deliberative_graph: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    max_clarification_rounds: int = 3,
):
    """创建可中断恢复的 Router 入口图；生产应注入持久化 checkpointer。"""

    if max_clarification_rounds <= 0:
        raise ValueError("max_clarification_rounds必须为正数")

    def safety_triage(state: HybridGraphState) -> Dict[str, Any]:
        if state.get("schema_version") != GRAPH_STATE_SCHEMA_VERSION:
            raise ValueError("Graph State版本与当前图契约不一致")
        flags = triage_emergency(state["user_query"])
        return {
            "urgent_flags": flags,
            "safety_decision": {
                "status": "emergency" if flags else "not_urgent",
                "policy": router.pack.spec.shared_safety.emergency_policy,
                "matched_terms": flags,
            },
            "current_phase": "triage",
            "error": None,
        }

    def route_after_triage(state: HybridGraphState) -> str:
        return "emergency_response" if state.get("urgent_flags") else "scene_gate"

    def emergency_response(state: HybridGraphState) -> Dict[str, Any]:
        safety = dict(state.get("safety_decision") or {})
        safety.update({
            "route": "emergency",
            "intent": "urgent",
            "risk_level": "urgent",
            "next_action": "emergency_response",
        })
        return {
            "safety_decision": safety,
            "final_response": emergency_response_text(),
            "review_status": "not_required",
            "current_phase": "completed",
            "error": None,
        }

    def scene_gate(state: HybridGraphState) -> Dict[str, Any]:
        if state.get("scene_id") != router.pack.metadata.name:
            raise ValueError("Graph State场景与HybridRouter Scene Pack不一致")
        violation = scene_scope_violation(
            state["user_query"],
            router.pack,
            slots=state["slots"],
            patient_profile=state.get("patient_profile"),
        )
        safety = dict(state.get("safety_decision") or {})
        if violation:
            safety.update(violation)
            safety["route"] = "blocked"
            safety["next_action"] = "blocked"
            return {
                "safety_decision": safety,
                "current_phase": "blocked",
                "error": {
                    "type": "scene_mismatch",
                    "stage": "scene_gate",
                    "message": violation["message"],
                    "details": violation,
                },
            }
        safety["scene"] = {
            "status": "passed",
            "scene_id": router.pack.metadata.name,
            "scene_version": router.pack.metadata.version,
        }
        return {"safety_decision": safety, "current_phase": "scene_gate", "error": None}

    def route_after_scene_gate(state: HybridGraphState) -> str:
        return "blocked_response" if state.get("error") else "route_query"

    async def route_query(state: HybridGraphState) -> Dict[str, Any]:
        if state.get("schema_version") != GRAPH_STATE_SCHEMA_VERSION:
            raise ValueError("Graph State版本与当前图契约不一致")
        if state.get("scene_id") != router.pack.metadata.name:
            raise ValueError("Graph State场景与HybridRouter Scene Pack不一致")

        decision = await router.aroute(
            state["user_query"],
            state["slots"],
            context_flags=state["context_flags"],
            as_of_date=state["as_of_date"],
        )
        decision_dict = decision.to_dict()
        clarification = None
        if decision.next_action == "clarify":
            clarification = {
                "status": "pending",
                "missing_slots": list(decision.missing_slots),
                "requests": decision_dict["clarifications"],
            }
        error = None
        if decision.next_action == "blocked":
            error = {
                "type": decision.audit["l2"]["error_type"] or "route_blocked",
                "stage": decision.audit["l2"]["error_stage"] or "routing",
                "message": "输入或场景契约错误，已阻断执行",
            }
        return {
            "route_decision": decision_dict,
            "clarification": clarification,
            "current_phase": "routing",
            "error": error,
        }

    def clarify_interrupt(state: HybridGraphState) -> Dict[str, Any]:
        decision = state.get("route_decision") or {}
        missing_slots = list(decision.get("missing_slots") or ())
        requests = list(decision.get("clarifications") or ())
        attempts = state["clarification_attempts"]
        previous = state.get("clarification") or {}

        if attempts >= max_clarification_rounds:
            return {
                "clarification": {
                    "status": "exhausted",
                    "missing_slots": missing_slots,
                    "requests": requests,
                },
                "current_phase": "blocked",
                "error": {
                    "type": "clarification_limit_exceeded",
                    "stage": "clarification",
                    "message": "超过最大澄清次数，已阻断执行",
                },
            }

        resume_error = previous.get("resume_error") if previous.get("status") == "invalid" else None
        resumed = interrupt({
            "case_id": state["case_id"],
            "action": "clarification_required",
            "missing_slots": missing_slots,
            "requests": requests,
            "attempt": attempts + 1,
            "max_attempts": max_clarification_rounds,
            "resume_schema": {"slots": {"<slot>": "value"}},
            "resume_error": resume_error,
        })

        error_message = None
        if not isinstance(resumed, Mapping) or set(resumed) != {"slots"}:
            error_message = "恢复输入必须是仅包含slots字段的对象"
        elif not isinstance(resumed["slots"], Mapping) or not resumed["slots"]:
            error_message = "slots必须是非空对象"
        else:
            supplied = resumed["slots"]
            unknown = set(supplied) - set(missing_slots)
            if unknown:
                error_message = "包含本次未请求的槽位: " + ",".join(sorted(unknown, key=str))
            else:
                try:
                    json.dumps(supplied, ensure_ascii=False, allow_nan=False)
                except (TypeError, ValueError):
                    error_message = "槽位值必须是有限且可JSON序列化的数据"

        attempts += 1
        if error_message:
            return {
                "clarification_attempts": attempts,
                "clarification": {
                    "status": "invalid",
                    "missing_slots": missing_slots,
                    "requests": requests,
                    "resume_error": error_message,
                },
                "current_phase": "awaiting_clarification",
                "error": {
                    "type": "clarification_input_error",
                    "stage": "clarification",
                    "message": error_message,
                },
            }

        supplied_slots = dict(resumed["slots"])
        return {
            "slots": {**state["slots"], **supplied_slots},
            "route_decision": None,
            "clarification_attempts": attempts,
            "clarification": {
                "status": "accepted",
                "supplied_slots": sorted(supplied_slots),
            },
            "current_phase": "routing",
            "error": None,
        }

    def blocked_response(state: HybridGraphState) -> Dict[str, Any]:
        error = state.get("error") or {}
        return {
            "current_phase": "blocked",
            "final_response": error.get("message") or "当前请求不能安全执行，请检查输入和场景配置。",
        }

    def reactive_handoff(state: HybridGraphState) -> Dict[str, Any]:
        return {"current_phase": "reactive"}

    def deliberative_handoff(state: HybridGraphState) -> Dict[str, Any]:
        return {"current_phase": "parallel_evidence"}

    workflow = StateGraph(HybridGraphState)
    workflow.add_node("safety_triage", safety_triage)
    workflow.add_node("emergency_response", emergency_response)
    workflow.add_node("scene_gate", scene_gate)
    workflow.add_node("route_query", route_query)
    workflow.add_node("clarify_interrupt", clarify_interrupt)
    workflow.add_node("blocked_response", blocked_response)
    if reactive_graph is None:
        workflow.add_node("reactive_subgraph", reactive_handoff)
    else:
        workflow.add_node("reactive_subgraph", reactive_graph)
    if deliberative_graph is None:
        workflow.add_node("deliberative_subgraph", deliberative_handoff)
    else:
        workflow.add_node("deliberative_subgraph", deliberative_graph)
    workflow.set_entry_point("safety_triage")
    workflow.add_conditional_edges(
        "safety_triage",
        route_after_triage,
        {"emergency_response": "emergency_response", "scene_gate": "scene_gate"},
    )
    workflow.add_edge("emergency_response", END)
    workflow.add_conditional_edges(
        "scene_gate",
        route_after_scene_gate,
        {"blocked_response": "blocked_response", "route_query": "route_query"},
    )
    workflow.add_conditional_edges(
        "route_query",
        supervisor_dispatch,
        {
            "blocked_response": "blocked_response",
            "clarify_interrupt": "clarify_interrupt",
            "reactive_subgraph": "reactive_subgraph",
            "deliberative_subgraph": "deliberative_subgraph",
        },
    )
    workflow.add_conditional_edges(
        "clarify_interrupt",
        route_after_clarification,
        {
            "accepted": "scene_gate",
            "invalid": "clarify_interrupt",
            "exhausted": "blocked_response",
        },
    )
    workflow.add_edge("blocked_response", END)
    workflow.add_edge("reactive_subgraph", END)
    workflow.add_edge("deliberative_subgraph", END)
    return workflow.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
    )
