#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Reactive/Hybrid Follow-up 子图：ReAct 起草及强制随访校验。

RAG 工具和模型链由旧医学实现注入；本模块只负责执行分支，不复制路由规则。
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

from langgraph.graph import END, StateGraph

from .deliberative_graph import _run_handler, _run_handler_with_timeout
from .graph_contract import HybridGraphState


@dataclass(frozen=True)
class ReactiveHandlers:
    react: Callable[[Mapping[str, Any]], Any]
    validate_followup: Callable[[HybridGraphState], Any]
    compliance: Optional[Callable[[HybridGraphState], Any]] = None
    compliance_timeout_ms: int = 5000


def create_reactive_subgraph(handlers: ReactiveHandlers):
    """构建不带独立checkpointer的子图，由入口图统一保存消息和中断状态。"""

    def prepare(state: HybridGraphState) -> Dict[str, Any]:
        return {
            "current_phase": "reactive",
            "draft_response": None,
            "draft_version": 0,
            "final_response": None,
            "compliance_report": None,
            "review_status": "not_started",
            "error": None,
        }

    async def react(state: HybridGraphState) -> Dict[str, Any]:
        update = await _run_handler(handlers.react, state, "reactive")
        if not isinstance(update.get("draft_response"), str) or not update["draft_response"].strip():
            raise ValueError("Reactive处理器必须返回非空draft_response")
        update["draft_version"] = state.get("draft_version", 0) + 1
        return update

    def route_after_react(state: HybridGraphState) -> str:
        route = (state.get("route_decision") or {}).get("route")
        if route == "reactive":
            return "compliance_review"
        if route == "hybrid_followup":
            return "validate_followup"
        raise ValueError(f"Reactive子图收到不支持的路由: {route!r}")

    async def validate_followup(state: HybridGraphState) -> Dict[str, Any]:
        update = await _run_handler(handlers.validate_followup, state, "followup_validation")
        if not isinstance(update.get("draft_response"), str) or not update["draft_response"].strip():
            raise ValueError("随访校验处理器必须返回非空draft_response")
        update["draft_version"] = state.get("draft_version", 0) + 1
        return update

    async def compliance_review(state: HybridGraphState) -> Dict[str, Any]:
        policy = (state.get("route_decision") or {}).get("execution_policy") or {}
        if not policy.get("compliance_required", True):
            return {"compliance_report": {"passed": True, "skipped": True}, "current_phase": "compliance"}
        if handlers.compliance is None:
            return {
                "compliance_report": {
                    "passed": False,
                    "violations": ["Reactive合规处理器未配置"],
                },
                "current_phase": "compliance",
            }
        update = await _run_handler_with_timeout(
            handlers.compliance, state, "compliance", handlers.compliance_timeout_ms,
        )
        if update is None:
            return {
                "compliance_report": {
                    "passed": False,
                    "violations": ["Reactive合规校验超过本地等待上限"],
                    "error_type": "timeout",
                    "cancellation_scope": "local_wait_only",
                },
                "current_phase": "compliance",
            }
        return update

    def route_after_compliance(state: HybridGraphState) -> str:
        report = state.get("compliance_report") or {}
        return "respond" if report.get("passed") is True else "compliance_blocked"

    def compliance_blocked(state: HybridGraphState) -> Dict[str, Any]:
        return {
            "final_response": "当前回答未通过安全与合规校验，本次不发布。请核对权威资料或由专业人员进行人工审核。",
            "review_status": "blocked_compliance",
            "current_phase": "blocked",
            "error": {
                "type": "reactive_compliance_failed",
                "stage": "compliance",
                "message": "Reactive输出未通过合规校验",
            },
        }

    def respond(state: HybridGraphState) -> Dict[str, Any]:
        return {
            "final_response": state.get("draft_response"),
            "review_status": "not_required",
            "current_phase": "completed",
            "error": None,
        }

    workflow = StateGraph(HybridGraphState)
    workflow.add_node("prepare_reactive", prepare)
    workflow.add_node("react", react)
    workflow.add_node("validate_followup", validate_followup)
    workflow.add_node("compliance_review", compliance_review)
    workflow.add_node("compliance_blocked", compliance_blocked)
    workflow.add_node("respond", respond)
    workflow.set_entry_point("prepare_reactive")
    workflow.add_edge("prepare_reactive", "react")
    workflow.add_conditional_edges(
        "react",
        route_after_react,
        {"compliance_review": "compliance_review", "validate_followup": "validate_followup"},
    )
    workflow.add_edge("validate_followup", "compliance_review")
    workflow.add_conditional_edges(
        "compliance_review",
        route_after_compliance,
        {"respond": "respond", "compliance_blocked": "compliance_blocked"},
    )
    workflow.add_edge("compliance_blocked", END)
    workflow.add_edge("respond", END)
    return workflow.compile()


__all__ = ["ReactiveHandlers", "create_reactive_subgraph"]
