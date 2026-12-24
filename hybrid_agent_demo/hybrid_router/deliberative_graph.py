#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Deliberative 子图：Send 并行取证、合成、合规与 HITL。

医学 Worker、冲突消解、合成和合规逻辑由现有实现注入；本模块只负责图编排，
不复制路由规则、槽位规则或领域工具。
"""

import asyncio
import hashlib
import inspect
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Mapping, Optional

from langgraph.graph import END, StateGraph
from langgraph.types import Send, interrupt

from .graph_contract import HybridGraphState
from .evidence_freshness import dynamic_evidence_issues


@dataclass(frozen=True)
class DeliberativeHandlers:
    worker: Callable[[Mapping[str, Any]], Any]
    resolve_conflicts: Callable[[HybridGraphState], Any]
    synthesize: Callable[[HybridGraphState], Any]
    compliance: Callable[[HybridGraphState], Any]
    compliance_timeout_ms: int = 5000


async def _run_handler(handler: Callable, payload: Any, phase: Optional[str] = None) -> Dict[str, Any]:
    if inspect.iscoroutinefunction(handler):
        result = await handler(payload)
    else:
        result = await asyncio.to_thread(handler, payload)
        if inspect.isawaitable(result):
            result = await result
    if not isinstance(result, Mapping):
        raise TypeError("Deliberative处理器必须返回状态更新Mapping")
    update = dict(result)
    if phase is not None:
        update["current_phase"] = phase
    return update


def _remaining_budget_ms(state: Mapping[str, Any]) -> Optional[int]:
    policy = (state.get("route_decision") or {}).get("execution_policy") or {}
    deadline_ms = policy.get("deadline_ms")
    if deadline_ms is None:
        return None
    return int(deadline_ms - time.time() * 1000)


async def _run_handler_with_timeout(
    handler: Callable,
    payload: Any,
    phase: Optional[str],
    timeout_ms: int,
) -> Optional[Dict[str, Any]]:
    """超时返回None；只取消本地等待，同步线程或远端调用可能继续。"""

    if timeout_ms <= 0:
        return None
    task = asyncio.create_task(_run_handler(handler, payload, phase))
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout_ms / 1000)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if task in done:
        return task.result()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return None


async def _run_handler_with_deadline(
    state: Mapping[str, Any], handler: Callable, phase: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    remaining_ms = _remaining_budget_ms(state)
    if remaining_ms is None:
        return await _run_handler(handler, state, phase)
    return await _run_handler_with_timeout(handler, state, phase, remaining_ms)


def _worker_timeout_update(payload: Mapping[str, Any], budget_ms: int) -> Dict[str, Any]:
    worker = payload["worker"]
    return {"evidence_items": [{
        "evidence_id": f"{payload['case_id']}-{worker}-graph-budget-timeout",
        "worker": worker,
        "status": "timeout",
        "source": {"provider": "deliberative_budget"},
        "checked_at": datetime.now().astimezone().isoformat(),
        "data_as_of": None,
        "data": {"budget_ms_at_start": max(0, budget_ms)},
        "warnings": ["Worker超过本次执行预算；仅取消本地等待，同步线程或远端请求可能仍在运行"],
    }]}


def _is_graph_budget_timeout(item: Mapping[str, Any]) -> bool:
    return (item.get("source") or {}).get("provider") == "deliberative_budget"


def _mark_budget_degraded(state: HybridGraphState, reason: str, stage: str = "worker") -> Dict[str, Any]:
    decision = dict(state["route_decision"])
    policy = dict(decision.get("execution_policy") or {})
    policy.update({
        "remaining_budget_ms": 0,
        "allow_partial": True,
        "partial_output_scope": "evidence_and_gaps_only",
        "degraded_reason": reason,
    })
    audit = dict(decision.get("audit") or {})
    graph_audit = dict(audit.get("graph") or {})
    budget_audit = {
        "degraded_reason": reason,
        "deadline_ms": policy.get("deadline_ms"),
        "cancellation_scope": "local_wait_only",
        "sync_thread_may_continue": True,
    }
    graph_audit[f"{stage}_budget"] = budget_audit
    graph_audit["execution_budget"] = dict(budget_audit)
    audit["graph"] = graph_audit
    decision.update({"degraded": True, "execution_policy": policy, "audit": audit})
    return decision


def _draft_hash(state: Mapping[str, Any]) -> str:
    return hashlib.sha256((state.get("draft_response") or "").encode("utf-8")).hexdigest()


def _append_draft_revision(
    state: Mapping[str, Any],
    reason: str,
    *,
    content: Optional[str] = None,
    version: Optional[int] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> list:
    content = state.get("draft_response") if content is None else content
    version = state.get("draft_version") or 0 if version is None else version
    draft_hash = hashlib.sha256((content or "").encode("utf-8")).hexdigest()
    revisions = list(state.get("draft_revisions") or ())
    if any(
        item.get("draft_version") == version
        and item.get("draft_hash") == draft_hash
        and item.get("reason") == reason
        for item in revisions
    ):
        return revisions
    revisions.append({
        "draft_version": version,
        "draft_hash": draft_hash,
        "content": content,
        "reason": reason,
        "created_at": datetime.now().astimezone().isoformat(),
        "evidence_revision": state.get("evidence_revision") or 0,
        "evidence_ids": [item.get("evidence_id") for item in state.get("evidence_items") or ()],
        "compliance_report": state.get("compliance_report"),
        "metadata": dict(metadata or {}),
    })
    return revisions


def _archive_approvals(state: Mapping[str, Any], approvals, reason: str, attempt=None) -> list:
    archived = list(state.get("superseded_approvals") or ())
    for approval in approvals:
        record = dict(approval)
        record.update({
            "superseded_reason": reason,
            "superseded_at": datetime.now().astimezone().isoformat(),
            "evidence_refresh_attempt": attempt,
        })
        key = (
            record.get("reviewer_role"), record.get("draft_version"),
            record.get("draft_hash"), reason, attempt,
        )
        if not any(
            (
                item.get("reviewer_role"), item.get("draft_version"),
                item.get("draft_hash"), item.get("superseded_reason"),
                item.get("evidence_refresh_attempt"),
            ) == key
            for item in archived
        ):
            archived.append(record)
    return archived


def _append_refresh_history(state: Mapping[str, Any], status: str, **fields) -> list:
    refresh = state.get("evidence_refresh") or {}
    event = {
        "attempt": refresh.get("attempt"),
        "status": status,
        "recorded_at": datetime.now().astimezone().isoformat(),
        "evidence_revision": state.get("evidence_revision") or 0,
        **fields,
    }
    return list(state.get("evidence_refresh_history") or ()) + [event]


def _refresh_error_envelope(
    error_type: str,
    stage: str,
    message: str,
    details: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "type": error_type,
        "stage": stage,
        "message": message,
        "details": dict(details or {}),
    }


def _fail_evidence_refresh(
    state: Mapping[str, Any],
    error: Mapping[str, Any],
    remaining_issues=(),
) -> Dict[str, Any]:
    refresh = dict(state.get("evidence_refresh") or {})
    issues = list(remaining_issues)
    refresh.update({
        "status": "failed",
        "completed_at": datetime.now().astimezone().isoformat(),
        "remaining_issues": issues,
        "error": dict(error),
    })
    return {
        "evidence_refresh": refresh,
        "evidence_refresh_history": _append_refresh_history(
            {**state, "evidence_refresh": refresh},
            "failed",
            remaining_issues=issues,
            error=dict(error),
        ),
        "error": dict(error),
    }


def _required_reviewer_roles(state: HybridGraphState):
    decision = state["route_decision"]
    reviewer_roles = list(decision.get("reviewer_roles") or ())
    required = set()
    if decision.get("hitl_required"):
        if "mandatory_reviewer_roles" in decision:
            required.update(decision.get("mandatory_reviewer_roles") or ())
        else:
            required.update(reviewer_roles)
        if not required:
            required.update(reviewer_roles)

    report = state.get("compliance_report") or {}
    output_triggers = set(report.get("review_triggers") or ())
    active_triggers = output_triggers & set(decision.get("conditional_review_triggers") or ())
    conditional_map = decision.get("conditional_reviewer_roles")
    for trigger in sorted(active_triggers):
        if conditional_map is None:
            required.update(reviewer_roles)
            continue
        mapped_roles = conditional_map.get(trigger) or ()
        if mapped_roles:
            required.update(mapped_roles)
        else:
            required.update(reviewer_roles)
    return tuple(role for role in reviewer_roles if role in required)


def _current_approvals(state: HybridGraphState, required_roles) -> list:
    version = state.get("draft_version") or 0
    draft_hash = _draft_hash(state)
    previous = state.get("doctor_review") or {}
    return [
        dict(record) for record in previous.get("approvals") or ()
        if record.get("draft_version") == version
        and record.get("draft_hash") == draft_hash
        and record.get("reviewer_role") in required_roles
    ]


def _pending_reviewer_roles(state: HybridGraphState, required_roles, approvals):
    approved_roles = {record["reviewer_role"] for record in approvals}
    return [role for role in required_roles if role not in approved_roles]


def create_deliberative_subgraph(handlers: DeliberativeHandlers):
    """构建不带独立 checkpointer 的子图，由入口图统一持久化中断状态。"""

    def prepare(state: HybridGraphState) -> Dict[str, Any]:
        return {"current_phase": "parallel_evidence", "error": None}

    def dispatch_workers(state: HybridGraphState):
        decision = state["route_decision"]
        remaining_ms = _remaining_budget_ms(state)
        if decision.get("degraded") or (remaining_ms is not None and remaining_ms <= 0):
            return "degraded_response"
        workers = list(decision.get("required_workers") or ())
        if not workers:
            return "resolve_conflicts"
        return [
            Send("worker", {
                "case_id": state["case_id"],
                "scene_id": state["scene_id"],
                "as_of_date": state["as_of_date"],
                "user_query": state["user_query"],
                "patient_profile": state["patient_profile"],
                "supplemental_info": state["supplemental_info"],
                "slots": state["slots"],
                "context_flags": state["context_flags"],
                "route_decision": decision,
                "policy_query": state["policy_query"],
                "evidence_refresh": state.get("evidence_refresh"),
                "worker": worker,
            })
            for worker in workers
        ]

    async def worker(state: Mapping[str, Any]) -> Dict[str, Any]:
        remaining_ms = _remaining_budget_ms(state)
        try:
            if remaining_ms is None:
                return await _run_handler(handlers.worker, state)
            update = await _run_handler_with_timeout(
                handlers.worker, state, None, remaining_ms,
            )
            if update is not None:
                return update
            return _worker_timeout_update(state, remaining_ms)
        except Exception as exc:
            if (state.get("evidence_refresh") or {}).get("status") != "in_progress":
                raise
            error = _refresh_error_envelope(
                "evidence_refresh_worker_failed",
                "worker",
                "动态证据Worker执行失败",
                {"worker": state["worker"], "exception_type": type(exc).__name__},
            )
            return {"evidence_items": [{
                "evidence_id": f"{state['case_id']}-{state['worker']}-refresh-exception",
                "worker": state["worker"],
                "status": "error",
                "source": {"provider": "deliberative_refresh"},
                "checked_at": datetime.now().astimezone().isoformat(),
                "data_as_of": None,
                "data": {},
                "warnings": [error["message"]],
                "error": error,
            }]}

    def route_after_workers(state: HybridGraphState) -> str:
        remaining_ms = _remaining_budget_ms(state)
        if remaining_ms is not None and remaining_ms <= 0:
            return "degraded_response"
        if any(_is_graph_budget_timeout(item) for item in state.get("evidence_items") or ()):
            return "degraded_response"
        return "resolve_conflicts"

    async def resolve_conflicts(state: HybridGraphState) -> Dict[str, Any]:
        update = await _run_handler_with_deadline(
            state, handlers.resolve_conflicts, "resolve_conflicts",
        )
        if update is not None:
            return update
        return {
            "route_decision": _mark_budget_degraded(
                state, "resolve_conflicts_timeout", "resolve_conflicts",
            ),
            "current_phase": "resolve_conflicts",
        }

    def route_after_resolve(state: HybridGraphState) -> str:
        return "degraded_response" if state["route_decision"].get("degraded") else "synthesize"

    async def synthesize(state: HybridGraphState) -> Dict[str, Any]:
        update = await _run_handler_with_deadline(state, handlers.synthesize, "synthesize")
        if update is None:
            return {
                "route_decision": _mark_budget_degraded(state, "synthesize_timeout", "synthesize"),
                "current_phase": "synthesize",
            }
        update.update({
            "draft_version": (state.get("draft_version") or 0) + 1,
            "doctor_review": None,
            "review_status": "pending",
            "final_response": None,
        })
        update["draft_revisions"] = _append_draft_revision(
            {**state, **update}, "synthesis",
        )
        return update

    def route_after_synthesis(state: HybridGraphState) -> str:
        if state["route_decision"].get("degraded"):
            return "degraded_response"
        remaining_ms = _remaining_budget_ms(state)
        return "degraded_response" if remaining_ms is not None and remaining_ms <= 0 else "compliance_review"

    def degraded_response(state: HybridGraphState) -> Dict[str, Any]:
        decision = state["route_decision"]
        evidence = list(state.get("evidence_items") or ())
        timeout_workers = [
            item.get("worker") for item in evidence if _is_graph_budget_timeout(item)
        ]
        if decision.get("degraded"):
            reason = (decision.get("execution_policy") or {}).get(
                "degraded_reason", "router_budget_exhausted",
            )
        elif timeout_workers:
            reason = "worker_timeout"
        else:
            reason = "deadline_exceeded"
        gaps = list(decision.get("missing_slots") or ())
        available_count = sum(
            item.get("status") in ("ok", "partial", "user_provided_unverified")
            for item in evidence
        )
        lines = [
            "处理预算已耗尽，本次仅提供证据与信息缺口，不生成完整决策建议。",
            f"当前已收集可用证据 {available_count} 条。",
        ]
        if timeout_workers:
            lines.append("未完成Worker：" + "、".join(str(worker) for worker in timeout_workers))
        if gaps:
            lines.append("仍需补充：" + "、".join(gaps))
        else:
            lines.append("仍需完成完整取证与专业合成。")
        update = {
            "draft_response": "\n".join(lines),
            "route_decision": _mark_budget_degraded(state, reason),
            "draft_version": (state.get("draft_version") or 0) + 1,
            "doctor_review": None,
            "review_status": "pending",
            "final_response": None,
            "current_phase": "synthesize",
        }
        update["draft_revisions"] = _append_draft_revision(
            {**state, **update}, "budget_degraded",
        )
        return update

    async def compliance_review(state: HybridGraphState) -> Dict[str, Any]:
        decision = state["route_decision"]
        timeout_ms = handlers.compliance_timeout_ms
        if not decision.get("degraded"):
            remaining_ms = _remaining_budget_ms(state)
            if remaining_ms is not None:
                timeout_ms = min(timeout_ms, remaining_ms)
        try:
            update = await _run_handler_with_timeout(
                handlers.compliance, state, "compliance", timeout_ms,
            )
        except Exception as exc:
            if (state.get("evidence_refresh") or {}).get("status") != "in_progress":
                raise
            error = _refresh_error_envelope(
                "evidence_refresh_compliance_failed",
                "compliance",
                "动态证据刷新后的合规校验失败",
                {"exception_type": type(exc).__name__},
            )
            failure_update = {
                "compliance_report": {
                    "passed": False,
                    "violations": [error["message"]],
                    "error": error,
                },
                "current_phase": "compliance",
            }
            failure_update.update(_fail_evidence_refresh(state, error))
            failure_update["draft_revisions"] = _append_draft_revision(
                {**state, **failure_update}, "compliance_failed",
            )
            return failure_update
        if update is not None:
            refresh = state.get("evidence_refresh") or {}
            if refresh.get("status") == "in_progress":
                issues = dynamic_evidence_issues(
                    state.get("evidence_items") or [],
                    decision.get("required_workers") or (),
                    freshness_policies=decision.get("evidence_freshness"),
                    include_failure_status=True,
                )
                if issues:
                    error = next(
                        (issue.get("error") for issue in issues if issue.get("error")),
                        None,
                    ) or _refresh_error_envelope(
                        "dynamic_evidence_refresh_failed",
                        "evidence_refresh",
                        "动态证据刷新失败",
                        {"remaining_issues": issues},
                    )
                    update.update(_fail_evidence_refresh({**state, **update}, error, issues))
                else:
                    refresh = dict(refresh)
                    refresh.update({
                        "status": "refreshed",
                        "completed_at": datetime.now().astimezone().isoformat(),
                        "remaining_issues": [],
                        "evidence_revision": state.get("evidence_revision") or 0,
                        "error": None,
                    })
                    update["evidence_refresh"] = refresh
                    update["evidence_refresh_history"] = _append_refresh_history(
                        {**state, **update}, "refreshed",
                        remaining_issues=[],
                        evidence_ids=[item.get("evidence_id") for item in state.get("evidence_items") or ()],
                        draft_version=state.get("draft_version") or 0,
                    )
                    update["error"] = None
            update["draft_revisions"] = _append_draft_revision(
                {**state, **update}, "compliance_reviewed",
            )
            return update
        timeout_update = {
            "route_decision": _mark_budget_degraded(
                state, "compliance_timeout", "compliance",
            ),
            "compliance_report": {
                "passed": False,
                "violations": ["合规校验超过本地等待上限，未发布建议"],
                "error_type": "timeout",
                "timeout_ms": max(0, timeout_ms),
                "cancellation_scope": "local_wait_only",
            },
            "current_phase": "compliance",
        }
        if (state.get("evidence_refresh") or {}).get("status") == "in_progress":
            error = _refresh_error_envelope(
                "evidence_refresh_compliance_timeout",
                "compliance",
                "动态证据刷新后的合规校验超时",
                {
                    "timeout_ms": max(0, timeout_ms),
                    "cancellation_scope": "local_wait_only",
                },
            )
            timeout_update.update(_fail_evidence_refresh(
                {**state, **timeout_update}, error, [{"reason": "compliance_timeout"}],
            ))
        timeout_update["draft_revisions"] = _append_draft_revision(
            {**state, **timeout_update}, "compliance_timeout",
        )
        return timeout_update

    def route_after_compliance(state: HybridGraphState) -> str:
        if (state.get("evidence_refresh") or {}).get("status") == "failed":
            return "evidence_refresh_blocked"
        report = state.get("compliance_report") or {}
        if report.get("passed") is not True:
            return "compliance_blocked"

        decision = state["route_decision"]
        output_triggers = set(report.get("review_triggers") or ())
        review_declared = decision.get("hitl_required") or bool(
            output_triggers & set(decision.get("conditional_review_triggers") or ())
        )
        required_roles = _required_reviewer_roles(state)
        if review_declared and not required_roles:
            return "compliance_blocked"
        if not required_roles:
            return "respond"
        approvals = _current_approvals(state, required_roles)
        if _pending_reviewer_roles(state, required_roles, approvals):
            return "doctor_review"
        return "respond"

    def compliance_blocked(state: HybridGraphState) -> Dict[str, Any]:
        return {
            "review_status": "blocked_compliance",
            "final_response": "合规校验未通过，本次建议未发布。",
            "current_phase": "blocked",
        }

    def evidence_refresh_blocked(state: HybridGraphState) -> Dict[str, Any]:
        refresh = state.get("evidence_refresh") or {}
        error = refresh.get("error") or _refresh_error_envelope(
            "dynamic_evidence_refresh_failed",
            "evidence_refresh",
            "动态证据刷新失败",
            {"remaining_issues": refresh.get("remaining_issues") or []},
        )
        return {
            "review_status": "blocked_stale_evidence",
            "final_response": "动态政策或库存证据已过期，且本次刷新未获得可用的新证据，因此不发布原建议。请稍后重试或通过官方渠道人工核验。",
            "current_phase": "blocked",
            "error": error,
        }

    def refresh_evidence(state: HybridGraphState) -> Dict[str, Any]:
        refresh = dict(state.get("evidence_refresh") or {})
        for key in ("completed_at", "remaining_issues", "error"):
            refresh.pop(key, None)
        now = datetime.now().astimezone()
        decision = dict(state["route_decision"])
        policy = dict(decision.get("execution_policy") or {})
        config = (decision.get("audit") or {}).get("config") or {}
        budget_ms = int(config.get("deliberative_budget_ms") or 30000)
        policy.update({
            "remaining_budget_ms": budget_ms,
            "deadline_ms": int(time.time() * 1000) + budget_ms,
            "allow_partial": False,
            "partial_output_scope": None,
        })
        policy.pop("degraded_reason", None)
        audit = dict(decision.get("audit") or {})
        graph_audit = dict(audit.get("graph") or {})
        graph_audit["evidence_refresh"] = {
            "attempt": refresh.get("attempt"),
            "reason": refresh.get("reason"),
            "stale_issues": refresh.get("stale_issues"),
            "started_at": now.isoformat(),
        }
        audit["graph"] = graph_audit
        decision.update({"degraded": False, "execution_policy": policy, "audit": audit})
        refresh.update({"status": "in_progress", "started_at": now.isoformat()})
        next_revision = (state.get("evidence_revision") or 0) + 1
        history = _append_refresh_history(
            {**state, "evidence_refresh": refresh, "evidence_revision": next_revision},
            "in_progress",
            started_at=now.isoformat(),
        )
        return {
            "route_decision": decision,
            "evidence_items": {"replace": True, "items": []},
            "policy_query": None,
            "settlement_block": None,
            "conflict_report": None,
            "compliance_report": None,
            "draft_response": None,
            "final_response": None,
            "doctor_review": None,
            "review_status": "pending",
            "evidence_refresh": refresh,
            "evidence_revision": next_revision,
            "evidence_refresh_history": history,
            "current_phase": "parallel_evidence",
            "error": None,
        }

    def doctor_review(state: HybridGraphState) -> Dict[str, Any]:
        decision = state["route_decision"]
        previous = state.get("doctor_review") or {}
        required_roles = _required_reviewer_roles(state)
        approvals = _current_approvals(state, required_roles)
        pending_roles = _pending_reviewer_roles(state, required_roles, approvals)
        version = state.get("draft_version") or 0
        draft_hash = _draft_hash(state)
        resumed = interrupt({
            "case_id": state["case_id"],
            "action": "hitl_review_required",
            "reviewer_roles": list(decision.get("reviewer_roles") or ()),
            "required_reviewer_roles": list(required_roles),
            "pending_reviewer_roles": pending_roles,
            "multi_signoff_required": len(required_roles) > 1,
            "conditional_review_triggers": list(decision.get("conditional_review_triggers") or ()),
            "draft_response": state.get("draft_response"),
            "draft_version": version,
            "draft_hash": draft_hash,
            "approvals": approvals,
            "compliance_report": state.get("compliance_report"),
            "evidence_revision": state.get("evidence_revision") or 0,
            "evidence_refresh": state.get("evidence_refresh"),
            "resume_schema": {
                "decision": "approve | approve_with_edits | reject",
                "reviewer_id": "required",
                "reviewer_role": "required and must be pending",
                "edited_response": "required only for approve_with_edits",
            },
            "resume_error": previous.get("resume_error") if previous.get("status") == "invalid" else None,
        })

        error_message = None
        if not isinstance(resumed, Mapping):
            error_message = "审核恢复输入必须是对象"
        else:
            required_fields = {"decision", "reviewer_id", "reviewer_role"}
            allowed = required_fields | {"edited_response"}
            if not required_fields <= set(resumed) or not set(resumed) <= allowed:
                error_message = "审核输入缺少必填字段或包含未知字段"
            elif resumed.get("decision") not in ("approve", "approve_with_edits", "reject"):
                error_message = "未知审核决定"
            elif not isinstance(resumed.get("reviewer_id"), str) or not resumed["reviewer_id"].strip():
                error_message = "reviewer_id必须是非空字符串"
            elif resumed.get("reviewer_role") not in pending_roles:
                error_message = "审核人角色不在当前待会签范围内"
            elif resumed["decision"] == "approve_with_edits" and (
                not isinstance(resumed.get("edited_response"), str)
                or not resumed["edited_response"].strip()
            ):
                error_message = "approve_with_edits必须提供非空edited_response"

        if error_message:
            invalid_review = dict(previous)
            invalid_review.update({
                "status": "invalid",
                "required_reviewer_roles": list(required_roles),
                "approvals": approvals,
                "resume_error": error_message,
            })
            return {
                "review_status": "pending",
                "doctor_review": invalid_review,
                "current_phase": "awaiting_review",
                "error": {
                    "type": "hitl_input_error",
                    "stage": "hitl",
                    "message": error_message,
                },
            }

        if resumed["decision"] != "reject":
            stale_issues = dynamic_evidence_issues(
                state.get("evidence_items") or [],
                decision.get("required_workers") or (),
                freshness_policies=decision.get("evidence_freshness"),
            )
            if stale_issues:
                previous_refresh = state.get("evidence_refresh") or {}
                attempt = (previous_refresh.get("attempt") or 0) + 1
                refresh = {
                    "status": "required",
                    "reason": "stale_dynamic_evidence",
                    "attempt": attempt,
                    "stale_issues": stale_issues,
                    "requested_at": datetime.now().astimezone().isoformat(),
                    "requested_by": {
                        "reviewer_id": resumed["reviewer_id"].strip(),
                        "reviewer_role": resumed["reviewer_role"],
                    },
                    "previous_draft_version": version,
                    "previous_draft_hash": draft_hash,
                }
                history = _append_refresh_history(
                    {**state, "evidence_refresh": refresh}, "required",
                    stale_issues=stale_issues,
                    previous_draft_version=version,
                    previous_draft_hash=draft_hash,
                    previous_compliance_report=state.get("compliance_report"),
                    previous_evidence_ids=[
                        item.get("evidence_id") for item in state.get("evidence_items") or ()
                    ],
                    superseded_approval_count=len(approvals),
                )
                return {
                    "review_status": "refreshing_evidence",
                    "doctor_review": None,
                    "final_response": None,
                    "evidence_refresh": refresh,
                    "evidence_refresh_history": history,
                    "superseded_approvals": _archive_approvals(
                        state, approvals, "stale_dynamic_evidence", attempt,
                    ),
                    "current_phase": "awaiting_review",
                    "error": None,
                }

        reviewed_at = datetime.now().astimezone().isoformat()
        record = {
            "decision": resumed["decision"],
            "reviewer_id": resumed["reviewer_id"].strip(),
            "reviewer_role": resumed["reviewer_role"],
            "draft_version": version,
            "draft_hash": draft_hash,
            "reviewed_at": reviewed_at,
        }
        if resumed["decision"] == "reject":
            return {
                "review_status": "rejected",
                "doctor_review": {
                    "status": "rejected",
                    "required_reviewer_roles": list(required_roles),
                    "approvals": approvals,
                    "rejection": record,
                },
                "final_response": "专业审核未通过，本次建议未发布。",
                "current_phase": "awaiting_review",
                "error": None,
            }

        if resumed["decision"] == "approve":
            updated_approvals = approvals + [record]
            remaining = _pending_reviewer_roles(state, required_roles, updated_approvals)
            status = "pending" if remaining else "approved"
            return {
                "review_status": status,
                "doctor_review": {
                    "status": status,
                    "required_reviewer_roles": list(required_roles),
                    "approvals": updated_approvals,
                    "pending_reviewer_roles": remaining,
                },
                "final_response": None if remaining else state.get("draft_response"),
                "current_phase": "awaiting_review",
                "error": None,
            }

        edited_response = resumed["edited_response"].strip()
        edited_version = version + 1
        edited_hash = hashlib.sha256(edited_response.encode("utf-8")).hexdigest()
        record.update({
            "draft_version": edited_version,
            "draft_hash": edited_hash,
        })
        revised_state = {
            **state,
            "draft_response": edited_response,
            "draft_version": edited_version,
        }
        draft_revisions = _append_draft_revision(
            revised_state, "doctor_edit",
            metadata={"reviewer_id": record["reviewer_id"], "reviewer_role": record["reviewer_role"]},
        )
        superseded = _archive_approvals(state, approvals, "doctor_edit_new_version")
        return {
            "review_status": "approved_with_edits",
            "doctor_review": {
                "status": "pending",
                "required_reviewer_roles": list(required_roles),
                "approvals": [record],
                "last_edit": record,
            },
            "draft_response": edited_response,
            "draft_version": edited_version,
            "draft_revisions": draft_revisions,
            "superseded_approvals": superseded,
            "final_response": None,
            "current_phase": "awaiting_review",
            "error": None,
        }

    def route_after_review(state: HybridGraphState) -> str:
        status = state.get("review_status")
        if status in ("approved", "rejected"):
            return "respond"
        if status == "approved_with_edits":
            return "compliance_review"
        if status == "pending":
            return "doctor_review"
        if status == "refreshing_evidence":
            return "refresh_evidence"
        raise ValueError(f"未知审核状态: {status!r}")

    def respond(state: HybridGraphState) -> Dict[str, Any]:
        update = {
            "final_response": state.get("final_response") or state.get("draft_response"),
            "current_phase": "completed",
        }
        review = state.get("doctor_review")
        if review and state.get("review_status") in ("approved", "approved_with_edits", "rejected"):
            review = dict(review)
            review["status"] = state["review_status"]
            review["pending_reviewer_roles"] = []
            update["doctor_review"] = review
        return update

    workflow = StateGraph(HybridGraphState)
    workflow.add_node("prepare_deliberative", prepare)
    workflow.add_node("worker", worker)
    workflow.add_node("resolve_conflicts", resolve_conflicts)
    workflow.add_node("synthesize", synthesize)
    workflow.add_node("degraded_response", degraded_response)
    workflow.add_node("compliance_review", compliance_review)
    workflow.add_node("compliance_blocked", compliance_blocked)
    workflow.add_node("evidence_refresh_blocked", evidence_refresh_blocked)
    workflow.add_node("refresh_evidence", refresh_evidence)
    workflow.add_node("doctor_review", doctor_review)
    workflow.add_node("respond", respond)
    workflow.set_entry_point("prepare_deliberative")
    workflow.add_conditional_edges(
        "prepare_deliberative",
        dispatch_workers,
        {
            "degraded_response": "degraded_response",
            "resolve_conflicts": "resolve_conflicts",
        },
    )
    workflow.add_conditional_edges(
        "worker",
        route_after_workers,
        {
            "degraded_response": "degraded_response",
            "resolve_conflicts": "resolve_conflicts",
        },
    )
    workflow.add_conditional_edges(
        "resolve_conflicts",
        route_after_resolve,
        {"degraded_response": "degraded_response", "synthesize": "synthesize"},
    )
    workflow.add_conditional_edges(
        "synthesize",
        route_after_synthesis,
        {"degraded_response": "degraded_response", "compliance_review": "compliance_review"},
    )
    workflow.add_edge("degraded_response", "compliance_review")
    workflow.add_conditional_edges(
        "compliance_review",
        route_after_compliance,
        {
            "compliance_blocked": "compliance_blocked",
            "evidence_refresh_blocked": "evidence_refresh_blocked",
            "doctor_review": "doctor_review",
            "respond": "respond",
        },
    )
    workflow.add_conditional_edges(
        "doctor_review",
        route_after_review,
        {
            "respond": "respond",
            "compliance_review": "compliance_review",
            "doctor_review": "doctor_review",
            "refresh_evidence": "refresh_evidence",
        },
    )
    workflow.add_edge("refresh_evidence", "prepare_deliberative")
    workflow.add_edge("evidence_refresh_blocked", END)
    workflow.add_edge("compliance_blocked", END)
    workflow.add_edge("respond", END)
    return workflow.compile()
