#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""按Scene策略检查取证时间与数据时间；无策略的旧决策使用兼容默认值。"""

import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional


DYNAMIC_WORKERS = frozenset({"policy", "supply"})
REFRESH_FAILURE_STATUSES = frozenset({"timeout", "unavailable", "error", "stale"})
AVAILABLE_STATUSES = frozenset({"ok", "partial"})


def vaccine_supply_stale_after_minutes() -> int:
    try:
        return max(1, int(os.getenv("VACCINE_SUPPLY_STALE_AFTER_MINUTES", "30")))
    except ValueError:
        return 30


def _parse_aware_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _policy_entries(freshness_policies, required_workers):
    if freshness_policies is None:
        for worker in sorted(DYNAMIC_WORKERS.intersection(required_workers or ())):
            yield worker, worker, {
                "refresh_on_date_change": worker == "policy",
                "required_timestamps": ("checked_at",),
            }
        return
    for task_id, policy in freshness_policies.items():
        if policy.get("evidence_type") != "dynamic":
            continue
        for worker in policy.get("workers") or ():
            if worker in (required_workers or ()):
                yield task_id, worker, policy


def _item_issue(
    item: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    now: datetime,
    include_failure_status: bool,
) -> Optional[Dict[str, Any]]:
    status = item.get("status")
    if include_failure_status and status in REFRESH_FAILURE_STATUSES:
        issue = {"reason": "refresh_status_not_usable"}
        if item.get("error"):
            issue["error"] = item["error"]
        return issue
    if status == "stale":
        return {"reason": "source_marked_stale"}

    required = set(policy.get("required_timestamps") or ("checked_at",))
    checked_at = _parse_aware_datetime(item.get("checked_at"))
    if checked_at is None:
        return {"reason": "invalid_checked_at"}
    if checked_at > now + timedelta(minutes=5):
        return {"reason": "checked_at_in_future"}

    refresh_interval = policy.get("refresh_interval_seconds")
    if refresh_interval is None and policy.get("worker") == "supply":
        refresh_interval = vaccine_supply_stale_after_minutes() * 60
    if refresh_interval is not None and checked_at < now - timedelta(seconds=refresh_interval):
        return {"reason": "checked_at_refresh_interval_expired"}
    if policy.get("refresh_on_date_change") and (
        checked_at.astimezone(now.tzinfo).date() != now.date()
    ):
        return {"reason": "policy_review_date_expired"}

    data_as_of = _parse_aware_datetime(item.get("data_as_of"))
    available = status in AVAILABLE_STATUSES
    if available and "data_as_of" in required and data_as_of is None:
        return {"reason": "missing_data_as_of"}
    if data_as_of is not None:
        if data_as_of > now + timedelta(minutes=5):
            return {"reason": "data_as_of_in_future"}
        freshness_ttl = policy.get("freshness_ttl_seconds")
        if freshness_ttl is None and policy.get("worker") == "supply":
            freshness_ttl = vaccine_supply_stale_after_minutes() * 60
        if freshness_ttl is not None and data_as_of < now - timedelta(seconds=freshness_ttl):
            return {"reason": "data_as_of_ttl_expired"}

    if available and "item_updated_at" in required:
        data = item.get("data") or {}
        records = data.get("records") if isinstance(data, Mapping) else data
        if not isinstance(records, list) or not records:
            return {"reason": "missing_item_updated_at"}
        freshness_ttl = policy.get("freshness_ttl_seconds")
        if freshness_ttl is None and policy.get("worker") == "supply":
            freshness_ttl = vaccine_supply_stale_after_minutes() * 60
        for record in records:
            if not isinstance(record, Mapping):
                return {"reason": "invalid_item_updated_at"}
            updated_at = _parse_aware_datetime(record.get("updated_at"))
            if updated_at is None:
                return {"reason": "invalid_item_updated_at", "provider_id": record.get("provider_id")}
            if updated_at > now + timedelta(minutes=5):
                return {"reason": "item_updated_at_in_future", "provider_id": record.get("provider_id")}
            if freshness_ttl is not None and updated_at < now - timedelta(seconds=freshness_ttl):
                return {"reason": "item_updated_at_ttl_expired", "provider_id": record.get("provider_id")}
    return None


def dynamic_evidence_issues(
    evidence_items: List[Mapping[str, Any]],
    required_workers,
    *,
    freshness_policies: Optional[Mapping[str, Mapping[str, Any]]] = None,
    now: Optional[datetime] = None,
    include_failure_status: bool = False,
) -> List[Dict[str, Any]]:
    """返回需要刷新或刷新失败的动态证据；静态医学证据不按天强制刷新。"""

    now = now or datetime.now().astimezone()
    if now.tzinfo is None:
        raise ValueError("新鲜度判断需要带时区的当前时间")
    issues = []
    for task_id, worker, raw_policy in _policy_entries(freshness_policies, required_workers):
        policy = {**dict(raw_policy), "worker": worker}
        items = [item for item in evidence_items if item.get("worker") == worker]
        if not items:
            issues.append({"task_id": task_id, "worker": worker, "reason": "missing_dynamic_evidence"})
            continue
        for item in items:
            issue = _item_issue(
                item, policy, now=now, include_failure_status=include_failure_status,
            )
            if issue:
                issues.append({
                    "task_id": task_id,
                    "worker": worker,
                    "evidence_id": item.get("evidence_id"),
                    "checked_at": item.get("checked_at"),
                    "data_as_of": item.get("data_as_of"),
                    "status": item.get("status"),
                    **issue,
                })
    unique = []
    seen = set()
    for issue in issues:
        key = (issue.get("worker"), issue.get("evidence_id"), issue.get("reason"), issue.get("provider_id"))
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


__all__ = [
    "DYNAMIC_WORKERS", "vaccine_supply_stale_after_minutes", "dynamic_evidence_issues",
]
