#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""动态证据刷新、异常Envelope、会签归档与草案审计链验收测试。"""

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from langgraph.types import Command

from hybrid_router.deliberative_graph import DeliberativeHandlers, create_deliberative_subgraph
from hybrid_router.evidence_freshness import dynamic_evidence_issues
from hybrid_router.graph import create_router_entry_graph
from hybrid_router.graph_contract import create_initial_graph_state
from hybrid_router.llm_router import StubLLMClient
from hybrid_router.router import HybridRouter
from hybrid_router.scene_pack import load_scene_pack_by_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["DASHSCOPE_API_KEY"] = "offline-dummy"
os.environ["MEDICAL_INSURANCE_POLICY_API_URL"] = ""
os.environ["VACCINE_SUPPLY_API_URL"] = ""

import medical_hybrid_health_advisor_langgraph as legacy_medical


NOW = datetime(2026, 12, 24, 0, 30, tzinfo=timezone(timedelta(hours=8)))


def l2_payload():
    return {
        "intent": "comprehensive_complex",
        "need_local_policy": True,
        "need_commercial": False,
        "need_supply": False,
        "need_multi_source": True,
        "risk_level": "high",
        "confidence": 0.95,
        "rationale": "动态证据刷新离线验收",
        "suggested_task_ids": ["med_safety_review", "benefit_estimate"],
    }


def case_slots():
    return {
        "medication_name": "二甲双胍",
        "insured_place": "河北省",
        "insurance_type": "resident",
        "chronic_disease": "hypertension",
        "service_type": "chronic_special_outpatient",
        "service_date": "2026-12-16",
        "chronic_id_done": "yes",
    }


def resume(decision, role, edited_response=None):
    payload = {
        "decision": decision,
        "reviewer_id": role + "-1",
        "reviewer_role": role,
    }
    if edited_response is not None:
        payload["edited_response"] = edited_response
    return Command(resume=payload)


def review_payload(result):
    return result["__interrupt__"][0].value


class DynamicEvidenceFreshnessTests(unittest.TestCase):
    def test_fresh_checked_at_does_not_hide_expired_data_as_of(self):
        policies = {"benefit": {
            "evidence_type": "dynamic",
            "workers": ["policy"],
            "required_timestamps": ["checked_at", "data_as_of"],
            "refresh_interval_seconds": 3600,
            "freshness_ttl_seconds": 300,
        }}
        evidence = [{
            "evidence_id": "policy-expired-data",
            "worker": "policy",
            "status": "ok",
            "checked_at": (NOW - timedelta(minutes=1)).isoformat(),
            "data_as_of": (NOW - timedelta(minutes=6)).isoformat(),
        }]

        issues = dynamic_evidence_issues(
            evidence, ["policy"], freshness_policies=policies, now=NOW,
        )

        self.assertEqual([issue["reason"] for issue in issues], ["data_as_of_ttl_expired"])

    def test_supply_item_updated_at_expired_even_when_envelope_is_fresh(self):
        policies = {"supply": {
            "evidence_type": "dynamic",
            "workers": ["supply"],
            "required_timestamps": ["checked_at", "data_as_of", "item_updated_at"],
            "refresh_interval_seconds": 3600,
            "freshness_ttl_seconds": 300,
        }}
        evidence = [{
            "evidence_id": "supply-expired-item",
            "worker": "supply",
            "status": "ok",
            "checked_at": (NOW - timedelta(minutes=1)).isoformat(),
            "data_as_of": (NOW - timedelta(minutes=1)).isoformat(),
            "data": {"records": [{
                "provider_id": "clinic-1",
                "updated_at": (NOW - timedelta(minutes=6)).isoformat(),
            }]},
        }]

        issues = dynamic_evidence_issues(
            evidence, ["supply"], freshness_policies=policies, now=NOW,
        )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["reason"], "item_updated_at_ttl_expired")
        self.assertEqual(issues[0]["provider_id"], "clinic-1")

    def test_policy_date_change_uses_beijing_date_at_utc_boundary(self):
        policies = {"benefit": {
            "evidence_type": "dynamic",
            "workers": ["policy"],
            "required_timestamps": ["checked_at"],
            "refresh_on_date_change": True,
        }}
        evidence = [
            {
                "evidence_id": "same-beijing-date",
                "worker": "policy",
                "status": "ok",
                "checked_at": "2026-12-23T16:00:00+00:00",
            },
            {
                "evidence_id": "previous-beijing-date",
                "worker": "policy",
                "status": "ok",
                "checked_at": "2026-12-23T15:59:00+00:00",
            },
        ]

        issues = dynamic_evidence_issues(
            evidence, ["policy"], freshness_policies=policies, now=NOW,
        )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["evidence_id"], "previous-beijing-date")
        self.assertEqual(issues[0]["reason"], "policy_review_date_expired")


class EvidenceRefreshFlowTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")

    def build_case(self, case_id, worker, synthesize):
        handlers = DeliberativeHandlers(
            worker=worker,
            resolve_conflicts=lambda state: {"conflict_report": {"status": "clear"}},
            synthesize=synthesize,
            compliance=lambda state: {"compliance_report": {
                "passed": True,
                "review_triggers": ["amount_promise"],
            }},
        )
        graph = create_router_entry_graph(
            HybridRouter(self.pack, StubLLMClient(l2_payload())),
            deliberative_graph=create_deliberative_subgraph(handlers),
        )
        state = create_initial_graph_state(
            case_id=case_id,
            scene_id="elderly-t2dm",
            user_query="二甲双胍还能用吗，门诊慢特病能报多少",
            created_at="2026-12-16T10:00:00+08:00",
            as_of_date="2026-12-16",
            slots=case_slots(),
            context_flags={"renal_risk_relevant": False},
        )
        return graph, state, {"configurable": {"thread_id": case_id}}

    @staticmethod
    def evidence(worker, evidence_id, timestamp):
        return {
            "evidence_id": evidence_id,
            "worker": worker,
            "status": "ok",
            "source": {"provider": "offline"},
            "data": {},
            "checked_at": timestamp.isoformat(),
            "data_as_of": timestamp.isoformat(),
        }

    async def test_refresh_worker_exception_uses_same_error_envelope_everywhere(self):
        calls = {"policy": 0}

        def worker(payload):
            if payload["worker"] == "policy":
                calls["policy"] += 1
                if calls["policy"] > 1:
                    raise RuntimeError("offline policy failure")
                timestamp = datetime.now().astimezone() - timedelta(days=2)
            else:
                timestamp = datetime.now().astimezone()
            return {"evidence_items": [self.evidence(
                payload["worker"], f"{payload['worker']}-{calls['policy']}", timestamp,
            )]}

        graph, state, config = self.build_case(
            "CASE-REFRESH-WORKER-ERROR", worker, lambda state: {"draft_response": "旧建议70%"},
        )
        await graph.ainvoke(state, config=config)
        result = await graph.ainvoke(resume("approve", "medical_doctor"), config=config)

        self.assertEqual(result["review_status"], "blocked_stale_evidence")
        self.assertEqual(result["current_phase"], "blocked")
        error = result["error"]
        self.assertEqual(set(error), {"type", "stage", "message", "details"})
        self.assertEqual(error["type"], "evidence_refresh_worker_failed")
        self.assertEqual(error["stage"], "worker")
        self.assertEqual(error["details"], {"worker": "policy", "exception_type": "RuntimeError"})
        self.assertEqual(result["evidence_refresh"]["error"], error)
        self.assertEqual(result["evidence_refresh"]["status"], "failed")
        self.assertEqual(result["evidence_refresh_history"][-1]["error"], error)
        self.assertEqual(
            [event["status"] for event in result["evidence_refresh_history"]],
            ["required", "in_progress", "failed"],
        )
        failed_evidence = next(
            item for item in result["evidence_items"] if item["worker"] == "policy"
        )
        self.assertEqual(failed_evidence["status"], "error")
        self.assertEqual(failed_evidence["error"], error)
        self.assertNotEqual(result["final_response"], "旧建议70%")

    async def test_multi_role_edit_archives_old_approvals_for_each_role(self):
        def worker(payload):
            return {"evidence_items": [self.evidence(
                payload["worker"], payload["worker"] + "-v1", datetime.now().astimezone(),
            )]}

        drafts = iter(["草案v1，报销70%", "草案v2，报销70%", "草案v3，报销70%"])
        graph, state, config = self.build_case(
            "CASE-MULTI-ROLE-ARCHIVE", worker, lambda state: {"draft_response": next(drafts)},
        )
        with patch("hybrid_router.deliberative_graph.dynamic_evidence_issues", return_value=[]):
            await graph.ainvoke(state, config=config)
            await graph.ainvoke(resume("approve", "medical_doctor"), config=config)
            await graph.ainvoke(
                resume("approve_with_edits", "medical_insurance_specialist", "草案v2，报销70%"),
                config=config,
            )
            await graph.ainvoke(
                resume("approve_with_edits", "medical_doctor", "草案v3，报销70%"),
                config=config,
            )
            result = await graph.ainvoke(
                resume("approve", "medical_insurance_specialist"), config=config,
            )

        archived = result["superseded_approvals"]
        self.assertEqual(
            {(item["reviewer_role"], item["draft_version"]) for item in archived},
            {("medical_doctor", 1), ("medical_insurance_specialist", 2)},
        )
        self.assertTrue(all(
            item["superseded_reason"] == "doctor_edit_new_version" for item in archived
        ))
        self.assertEqual(result["draft_version"], 3)

    async def test_v1_refresh_v2_preserves_complete_audit_chain(self):
        worker_calls = {"policy": 0}

        def worker(payload):
            if payload["worker"] == "policy":
                worker_calls["policy"] += 1
            suffix = worker_calls["policy"] if payload["worker"] == "policy" else 1
            return {"evidence_items": [self.evidence(
                payload["worker"],
                f"{payload['worker']}-v{suffix}",
                datetime.now().astimezone(),
            )]}

        drafts = iter(["原草案v1，报销70%", "刷新草案v2，报销80%"])
        graph, state, config = self.build_case(
            "CASE-REFRESH-AUDIT-CHAIN", worker, lambda state: {"draft_response": next(drafts)},
        )
        stale_issue = {
            "task_id": "benefit_estimate",
            "worker": "policy",
            "evidence_id": "policy-v1",
            "reason": "policy_review_date_expired",
        }
        with patch(
            "hybrid_router.deliberative_graph.dynamic_evidence_issues",
            side_effect=[[], [stale_issue], [], [], []],
        ):
            await graph.ainvoke(state, config=config)
            await graph.ainvoke(resume("approve", "medical_doctor"), config=config)
            refreshed = await graph.ainvoke(
                resume("approve", "medical_insurance_specialist"), config=config,
            )
            self.assertEqual(review_payload(refreshed)["draft_version"], 2)
            await graph.ainvoke(resume("approve", "medical_doctor"), config=config)
            final = await graph.ainvoke(
                resume("approve", "medical_insurance_specialist"), config=config,
            )

        self.assertEqual(final["review_status"], "approved")
        self.assertEqual(final["draft_version"], 2)
        self.assertEqual(final["evidence_revision"], 1)
        self.assertEqual(final["final_response"], "刷新草案v2，报销80%")
        revisions = final["draft_revisions"]
        v1 = next(item for item in revisions if item["draft_version"] == 1)
        v2 = next(item for item in revisions if item["draft_version"] == 2)
        self.assertEqual(v1["content"], "原草案v1，报销70%")
        self.assertEqual(v2["content"], "刷新草案v2，报销80%")
        self.assertEqual(v1["evidence_revision"], 0)
        self.assertEqual(v2["evidence_revision"], 1)
        self.assertIn("policy-v1", v1["evidence_ids"])
        self.assertIn("policy-v2", v2["evidence_ids"])
        for revision in (v1, v2):
            self.assertEqual(
                revision["draft_hash"], hashlib.sha256(revision["content"].encode()).hexdigest()
            )
        self.assertTrue(any(
            item["draft_version"] == 1 and item["compliance_report"] for item in revisions
        ))
        self.assertTrue(any(
            item["draft_version"] == 2 and item["compliance_report"] for item in revisions
        ))
        self.assertEqual(
            [event["status"] for event in final["evidence_refresh_history"]],
            ["required", "in_progress", "refreshed"],
        )
        self.assertEqual(final["evidence_refresh_history"][0]["previous_draft_version"], 1)
        self.assertEqual(final["evidence_refresh_history"][0]["previous_draft_hash"], v1["draft_hash"])
        self.assertEqual(len(final["superseded_approvals"]), 1)
        self.assertEqual(final["superseded_approvals"][0]["reviewer_role"], "medical_doctor")
        self.assertEqual(final["superseded_approvals"][0]["draft_version"], 1)
        self.assertEqual(
            {item["reviewer_role"] for item in final["doctor_review"]["approvals"]},
            {"medical_doctor", "medical_insurance_specialist"},
        )
        self.assertTrue(all(
            item["draft_version"] == 2 for item in final["doctor_review"]["approvals"]
        ))

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "audit.db")
            store = legacy_medical.AuditLogStore(db_path)
            audit_state = legacy_medical.adapt_modular_audit_state(final)
            store.save_case(audit_state, idempotent=True)
            with sqlite3.connect(db_path) as connection:
                rows = dict(connection.execute(
                    "SELECT event_type, payload_json FROM audit_events WHERE case_id = ?",
                    (state["case_id"],),
                ).fetchall())

        self.assertEqual(len(rows), 16)
        self.assertEqual(json.loads(rows["draft_revisions"]), revisions)
        self.assertEqual(
            json.loads(rows["evidence_refresh_history"]), final["evidence_refresh_history"]
        )
        self.assertEqual(
            json.loads(rows["superseded_approvals"]), final["superseded_approvals"]
        )


if __name__ == "__main__":
    unittest.main()
