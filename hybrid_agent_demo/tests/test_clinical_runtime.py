#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""ClinicalHybridRuntime SQLite独立进程恢复与刷新验收测试。"""

import asyncio
import multiprocessing
import os
import sqlite3
import sys
import tempfile
import traceback
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["DASHSCOPE_API_KEY"] = "offline-dummy"
os.environ["MEDICAL_INSURANCE_POLICY_API_URL"] = ""
os.environ["VACCINE_SUPPLY_API_URL"] = ""


def runtime_process(case_id, checkpoint_db, audit_db, action, behavior, reviewer_role, queue):
    """在独立解释器中重建Runtime和Handlers，验证真实SQLite检查点恢复。"""

    try:
        from clinical_hybrid_runtime import ClinicalHybridRuntime
        from hybrid_agent_demo.hybrid_router.llm_router import StubLLMClient
        import medical_hybrid_health_advisor_langgraph as legacy_medical

        def worker(payload):
            if behavior == "error" and payload["worker"] == "policy":
                raise RuntimeError("offline recovered worker failure")
            timestamp = datetime.now().astimezone()
            if behavior == "stale" and payload["worker"] == "policy":
                timestamp -= timedelta(days=2)
            return {"evidence_items": [{
                "evidence_id": f"{payload['worker']}-{behavior}",
                "worker": payload["worker"],
                "status": "ok",
                "source": {"provider": "offline_runtime_test"},
                "checked_at": timestamp.isoformat(),
                "data_as_of": timestamp.isoformat(),
                "data": {"records": []},
            }]}

        def synthesize(payload):
            version = (payload.get("evidence_revision") or 0) + 1
            return {"draft_response": f"草案v{version}，报销70%"}

        handlers = {
            "adapt_modular_medical_worker": worker,
            "adapt_modular_resolve_conflicts": lambda payload: {
                "conflict_report": {"status": "clear"},
            },
            "adapt_modular_synthesize_plan": synthesize,
            "adapt_modular_compliance_check": lambda payload: {
                "compliance_report": {"passed": True, "review_triggers": ["amount_promise"]},
            },
        }
        stub = StubLLMClient({
            "intent": "comprehensive_complex",
            "need_local_policy": True,
            "need_commercial": False,
            "need_supply": False,
            "need_multi_source": True,
            "risk_level": "high",
            "confidence": 0.95,
            "rationale": "SQLite独立进程离线验收",
            "suggested_task_ids": ["med_safety_review", "benefit_estimate"],
        })

        async def execute():
            with patch.multiple(legacy_medical, **handlers):
                async with ClinicalHybridRuntime(
                    stub,
                    checkpoint_db_path=checkpoint_db,
                    audit_db_path=audit_db,
                ) as runtime:
                    if action == "start":
                        now = datetime.now().astimezone()
                        result = await runtime.start(
                            case_id=case_id,
                            user_query="二甲双胍还能用吗，门诊慢特病能报多少",
                            created_at=now.isoformat(),
                            as_of_date=now.date().isoformat(),
                            slots={
                                "medication_name": "二甲双胍",
                                "insured_place": "河北省",
                                "insurance_type": "resident",
                                "chronic_disease": "hypertension",
                                "service_type": "chronic_special_outpatient",
                                "service_date": now.date().isoformat(),
                                "chronic_id_done": "yes",
                            },
                            context_flags={"renal_risk_relevant": False},
                        )
                    else:
                        result = await runtime.resume(case_id=case_id, payload={
                            "decision": "approve",
                            "reviewer_id": reviewer_role + "-1",
                            "reviewer_role": reviewer_role,
                        })
                    interrupted = "__interrupt__" in result
                    review = result["__interrupt__"][0].value if interrupted else {}
                    return {
                        "interrupted": interrupted,
                        "pending_reviewer_roles": review.get("pending_reviewer_roles"),
                        "draft_version": (
                            review.get("draft_version") if interrupted else result.get("draft_version")
                        ),
                        "evidence_revision": (
                            review.get("evidence_revision")
                            if interrupted else result.get("evidence_revision")
                        ),
                        "evidence_refresh": (
                            review.get("evidence_refresh")
                            if interrupted else result.get("evidence_refresh")
                        ),
                        "review_status": result.get("review_status"),
                        "current_phase": result.get("current_phase"),
                        "error": result.get("error"),
                        "audit_id": result.get("audit_id"),
                        "final_response": result.get("final_response"),
                        "draft_revisions": result.get("draft_revisions"),
                        "evidence_refresh_history": result.get("evidence_refresh_history"),
                        "superseded_approvals": result.get("superseded_approvals"),
                        "doctor_review": result.get("doctor_review"),
                    }

        queue.put(asyncio.run(execute()))
    except Exception:
        queue.put({"fatal": traceback.format_exc()})
        raise


class ClinicalHybridRuntimeRecoveryTests(unittest.TestCase):
    def run_process(self, case_id, checkpoint_db, audit_db, action, behavior, role=None):
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        process = context.Process(
            target=runtime_process,
            args=(case_id, checkpoint_db, audit_db, action, behavior, role, queue),
        )
        process.start()
        process.join(timeout=60)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
            self.fail("独立进程恢复超时")
        result = queue.get(timeout=2)
        if process.exitcode != 0:
            self.fail(f"独立进程执行失败：\n{result.get('fatal', '未知错误')}")
        self.assertNotIn("fatal", result)
        return result

    def audit_events(self, audit_db, case_id):
        with sqlite3.connect(audit_db) as connection:
            return dict(connection.execute(
                "SELECT event_type, payload_json FROM audit_events WHERE case_id = ?",
                (case_id,),
            ).fetchall())

    def test_sqlite_independent_processes_resume_refresh_and_complete_signoff(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_db = str(Path(tmpdir) / "checkpoints.db")
            audit_db = str(Path(tmpdir) / "audit.db")
            case_id = "CASE-SQLITE-REFRESH-SUCCESS"
            initial = self.run_process(
                case_id, checkpoint_db, audit_db, "start", "stale",
            )
            self.assertTrue(initial["interrupted"])
            self.assertEqual(initial["draft_version"], 1)

            refreshed = self.run_process(
                case_id, checkpoint_db, audit_db, "resume", "fresh", "medical_doctor",
            )
            self.assertTrue(refreshed["interrupted"])
            self.assertEqual(refreshed["draft_version"], 2)
            self.assertEqual(refreshed["evidence_revision"], 1)
            self.assertEqual(refreshed["evidence_refresh"]["status"], "refreshed")

            pending = self.run_process(
                case_id, checkpoint_db, audit_db, "resume", "fresh", "medical_doctor",
            )
            self.assertTrue(pending["interrupted"])
            self.assertEqual(
                pending["pending_reviewer_roles"], ["medical_insurance_specialist"]
            )
            final = self.run_process(
                case_id, checkpoint_db, audit_db, "resume", "fresh",
                "medical_insurance_specialist",
            )

            self.assertFalse(final["interrupted"])
            self.assertEqual(final["review_status"], "approved")
            self.assertEqual(final["current_phase"], "completed")
            self.assertEqual(final["draft_version"], 2)
            self.assertEqual(final["final_response"], "草案v2，报销70%")
            self.assertEqual(final["audit_id"], case_id)
            self.assertEqual(
                [event["status"] for event in final["evidence_refresh_history"]],
                ["required", "in_progress", "refreshed"],
            )
            self.assertEqual(
                [item["content"] for item in final["draft_revisions"] if item["reason"] == "synthesis"],
                ["草案v1，报销70%", "草案v2，报销70%"],
            )
            events = self.audit_events(audit_db, case_id)
            self.assertEqual(len(events), 16)
            self.assertIn("draft_revisions", events)
            self.assertIn("evidence_refresh_history", events)
            self.assertIn("superseded_approvals", events)

    def test_sqlite_independent_process_resume_refresh_failure_is_blocked_and_audited(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_db = str(Path(tmpdir) / "checkpoints.db")
            audit_db = str(Path(tmpdir) / "audit.db")
            case_id = "CASE-SQLITE-REFRESH-FAILURE"
            initial = self.run_process(
                case_id, checkpoint_db, audit_db, "start", "stale",
            )
            self.assertTrue(initial["interrupted"])

            failed = self.run_process(
                case_id, checkpoint_db, audit_db, "resume", "error", "medical_doctor",
            )

            self.assertFalse(failed["interrupted"])
            self.assertEqual(failed["review_status"], "blocked_stale_evidence")
            self.assertEqual(failed["current_phase"], "blocked")
            self.assertEqual(failed["audit_id"], case_id)
            self.assertEqual(failed["error"]["type"], "evidence_refresh_worker_failed")
            self.assertEqual(failed["error"]["details"]["exception_type"], "RuntimeError")
            self.assertEqual(
                [event["status"] for event in failed["evidence_refresh_history"]],
                ["required", "in_progress", "failed"],
            )
            self.assertEqual(failed["evidence_refresh_history"][-1]["error"], failed["error"])
            events = self.audit_events(audit_db, case_id)
            self.assertEqual(len(events), 16)
            self.assertIn("evidence_refresh_history", events)
            self.assertIn("draft_revisions", events)


if __name__ == "__main__":
    unittest.main()
