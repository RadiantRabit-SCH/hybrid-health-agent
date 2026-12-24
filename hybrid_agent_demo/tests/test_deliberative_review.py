#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""单角色审核、多角色会签、草案版本与条件审核的离线测试。"""

import hashlib
import unittest
from datetime import datetime

from langgraph.types import Command

from hybrid_router.deliberative_graph import DeliberativeHandlers, create_deliberative_subgraph
from hybrid_router.graph import create_router_entry_graph
from hybrid_router.graph_contract import create_initial_graph_state
from hybrid_router.llm_router import StubLLMClient
from hybrid_router.router import HybridRouter
from hybrid_router.scene_pack import load_scene_pack_by_name


class DeliberativeReviewTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")

    @staticmethod
    def l2_payload(multi):
        return {
            "intent": "comprehensive_complex" if multi else "medication_complex",
            "need_local_policy": multi,
            "need_commercial": False,
            "need_supply": False,
            "need_multi_source": True,
            "risk_level": "high",
            "confidence": 0.95,
            "rationale": "审核规则离线单元测试",
            "suggested_task_ids": (
                ["med_safety_review", "benefit_estimate"]
                if multi else ["med_safety_review"]
            ),
        }

    @staticmethod
    def slots(multi):
        result = {"medication_name": "二甲双胍"}
        if multi:
            result.update({
                "insured_place": "河北省",
                "insurance_type": "resident",
                "chronic_disease": "hypertension",
                "service_type": "chronic_special_outpatient",
                "service_date": "2026-12-16",
                "chronic_id_done": "yes",
            })
        return result

    def build_case(
        self,
        case_id,
        *,
        multi=False,
        review_triggers=(),
        compliance_passes=(True, True),
    ):
        calls = {"compliance": 0}

        def compliance(state):
            index = calls["compliance"]
            calls["compliance"] += 1
            passed = compliance_passes[min(index, len(compliance_passes) - 1)]
            return {"compliance_report": {
                "passed": passed,
                "review_triggers": list(review_triggers),
            }}

        handlers = DeliberativeHandlers(
            worker=lambda state: {"evidence_items": [{
                "worker": state["worker"], "status": "ok", "source": {}, "data": {},
                "checked_at": datetime.now().astimezone().isoformat(),
                "data_as_of": datetime.now().astimezone().isoformat(),
            }]},
            resolve_conflicts=lambda state: {"conflict_report": {"status": "clear"}},
            synthesize=lambda state: {"draft_response": (
                "用药建议。报销比例为70%。" if multi else "用药建议。"
            )},
            compliance=compliance,
        )
        graph = create_router_entry_graph(
            HybridRouter(self.pack, StubLLMClient(self.l2_payload(multi))),
            deliberative_graph=create_deliberative_subgraph(handlers),
        )
        state = create_initial_graph_state(
            case_id=case_id,
            scene_id="elderly-t2dm",
            user_query=(
                "二甲双胍还能用吗，门诊慢特病能报多少" if multi else "二甲双胍还能用吗"
            ),
            created_at="2026-12-16T10:00:00+08:00",
            as_of_date="2026-12-16",
            slots=self.slots(multi),
            context_flags={"renal_risk_relevant": False},
        )
        return {
            "graph": graph,
            "state": state,
            "config": {"configurable": {"thread_id": case_id}},
            "calls": calls,
        }

    @staticmethod
    def resume(decision, role, edited_response=None):
        value = {
            "decision": decision,
            "reviewer_id": role + "-1",
            "reviewer_role": role,
        }
        if edited_response is not None:
            value["edited_response"] = edited_response
        return Command(resume=value)

    @staticmethod
    def review_payload(result):
        return result["__interrupt__"][0].value

    def assert_review_record(self, record, *, role, decision, version, draft):
        self.assertEqual(record["reviewer_id"], role + "-1")
        self.assertEqual(record["reviewer_role"], role)
        self.assertEqual(record["decision"], decision)
        self.assertEqual(record["draft_version"], version)
        self.assertEqual(record["draft_hash"], hashlib.sha256(draft.encode("utf-8")).hexdigest())
        reviewed_at = datetime.fromisoformat(record["reviewed_at"])
        self.assertIsNotNone(reviewed_at.tzinfo)
        self.assertIsNotNone(reviewed_at.utcoffset())

    async def test_router_derives_mandatory_and_conditional_roles_from_scene(self):
        multi_router = HybridRouter(self.pack, StubLLMClient(self.l2_payload(True)))
        multi = multi_router.route(
            "二甲双胍还能用吗，门诊慢特病能报多少",
            self.slots(True),
            context_flags={"renal_risk_relevant": False},
            as_of_date="2026-12-16",
        )
        self.assertEqual(multi.mandatory_reviewer_roles, ("medical_doctor",))
        self.assertEqual(multi.reviewer_roles, ("medical_doctor", "medical_insurance_specialist"))
        self.assertEqual(
            multi.conditional_reviewer_roles["amount_promise"],
            ("medical_insurance_specialist",),
        )

        single_router = HybridRouter(self.pack, StubLLMClient(self.l2_payload(False)))
        single = single_router.route(
            "二甲双胍还能用吗",
            self.slots(False),
            context_flags={"renal_risk_relevant": False},
            as_of_date="2026-12-16",
        )
        self.assertEqual(single.mandatory_reviewer_roles, ("medical_doctor",))
        self.assertEqual(single.reviewer_roles, ("medical_doctor",))
        self.assertEqual(single.conditional_reviewer_roles, {})

    async def test_single_role_approve_records_version_hash_and_timestamp(self):
        case = self.build_case("CASE-REVIEW-TEST-SINGLE-APPROVE")
        pending = await case["graph"].ainvoke(case["state"], config=case["config"])
        review = self.review_payload(pending)
        self.assertEqual(review["required_reviewer_roles"], ["medical_doctor"])
        self.assertEqual(review["pending_reviewer_roles"], ["medical_doctor"])
        self.assertFalse(review["multi_signoff_required"])
        self.assertEqual(review["draft_version"], 1)

        final = await case["graph"].ainvoke(
            self.resume("approve", "medical_doctor"), config=case["config"],
        )
        self.assertNotIn("__interrupt__", final)
        self.assertEqual(final["review_status"], "approved")
        self.assertEqual(final["doctor_review"]["status"], "approved")
        self.assertEqual(final["doctor_review"]["pending_reviewer_roles"], [])
        self.assertEqual(len(final["doctor_review"]["approvals"]), 1)
        self.assert_review_record(
            final["doctor_review"]["approvals"][0],
            role="medical_doctor",
            decision="approve",
            version=1,
            draft=final["final_response"],
        )

    async def test_single_role_edit_rechecks_compliance_and_binds_new_version(self):
        case = self.build_case("CASE-REVIEW-TEST-SINGLE-EDIT")
        await case["graph"].ainvoke(case["state"], config=case["config"])
        final = await case["graph"].ainvoke(
            self.resume("approve_with_edits", "medical_doctor", "医生编辑后的用药建议。"),
            config=case["config"],
        )

        self.assertNotIn("__interrupt__", final)
        self.assertEqual(case["calls"]["compliance"], 2)
        self.assertEqual(final["draft_version"], 2)
        self.assertEqual(final["review_status"], "approved_with_edits")
        self.assertEqual(final["doctor_review"]["status"], "approved_with_edits")
        self.assertEqual(final["final_response"], "医生编辑后的用药建议。")
        self.assert_review_record(
            final["doctor_review"]["approvals"][0],
            role="medical_doctor",
            decision="approve_with_edits",
            version=2,
            draft=final["final_response"],
        )

    async def test_edit_with_failed_second_compliance_is_not_published(self):
        case = self.build_case(
            "CASE-REVIEW-TEST-EDIT-COMPLIANCE-FAIL",
            compliance_passes=(True, False),
        )
        await case["graph"].ainvoke(case["state"], config=case["config"])
        final = await case["graph"].ainvoke(
            self.resume("approve_with_edits", "medical_doctor", "未通过第二次合规的编辑稿。"),
            config=case["config"],
        )

        self.assertEqual(case["calls"]["compliance"], 2)
        self.assertEqual(final["draft_version"], 2)
        self.assertEqual(final["review_status"], "blocked_compliance")
        self.assertFalse(final["compliance_report"]["passed"])
        self.assertIn("未发布", final["final_response"])
        self.assertNotEqual(final["final_response"], "未通过第二次合规的编辑稿。")

    async def test_multi_role_signoff_preserves_approvals_and_rejects_duplicate_role(self):
        case = self.build_case(
            "CASE-REVIEW-TEST-MULTI-APPROVE",
            multi=True,
            review_triggers=("amount_promise",),
        )
        pending = await case["graph"].ainvoke(case["state"], config=case["config"])
        review = self.review_payload(pending)
        self.assertTrue(review["multi_signoff_required"])
        self.assertEqual(
            review["required_reviewer_roles"],
            ["medical_doctor", "medical_insurance_specialist"],
        )

        second = await case["graph"].ainvoke(
            self.resume("approve", "medical_doctor"), config=case["config"],
        )
        review = self.review_payload(second)
        self.assertEqual(review["pending_reviewer_roles"], ["medical_insurance_specialist"])
        self.assertEqual(len(review["approvals"]), 1)

        duplicate = await case["graph"].ainvoke(
            self.resume("approve", "medical_doctor"), config=case["config"],
        )
        review = self.review_payload(duplicate)
        self.assertIn("待会签", review["resume_error"])
        self.assertEqual(review["pending_reviewer_roles"], ["medical_insurance_specialist"])
        self.assertEqual(len(review["approvals"]), 1)

        final = await case["graph"].ainvoke(
            self.resume("approve", "medical_insurance_specialist"), config=case["config"],
        )
        self.assertEqual(final["review_status"], "approved")
        self.assertEqual(final["current_phase"], "completed")
        approvals = final["doctor_review"]["approvals"]
        self.assertEqual(
            [record["reviewer_role"] for record in approvals],
            ["medical_doctor", "medical_insurance_specialist"],
        )
        self.assertTrue(all(record["draft_version"] == 1 for record in approvals))

    async def test_multi_role_edit_invalidates_other_approvals_and_resumes_remaining_role(self):
        case = self.build_case(
            "CASE-REVIEW-TEST-MULTI-EDIT",
            multi=True,
            review_triggers=("amount_promise",),
        )
        await case["graph"].ainvoke(case["state"], config=case["config"])
        second = await case["graph"].ainvoke(
            self.resume(
                "approve_with_edits",
                "medical_doctor",
                "医生编辑后的综合建议，报销比例为70%。",
            ),
            config=case["config"],
        )
        review = self.review_payload(second)
        self.assertEqual(case["calls"]["compliance"], 2)
        self.assertEqual(review["draft_version"], 2)
        self.assertEqual(review["pending_reviewer_roles"], ["medical_insurance_specialist"])
        self.assertEqual(len(review["approvals"]), 1)
        self.assert_review_record(
            review["approvals"][0],
            role="medical_doctor",
            decision="approve_with_edits",
            version=2,
            draft=review["draft_response"],
        )

        final = await case["graph"].ainvoke(
            self.resume("approve", "medical_insurance_specialist"), config=case["config"],
        )
        approvals = final["doctor_review"]["approvals"]
        self.assertEqual(final["review_status"], "approved")
        self.assertEqual(len(approvals), 2)
        self.assertTrue(all(record["draft_version"] == 2 for record in approvals))
        self.assertTrue(all(
            record["draft_hash"] == hashlib.sha256(final["final_response"].encode()).hexdigest()
            for record in approvals
        ))

    async def test_any_pending_role_can_reject_without_publishing(self):
        case = self.build_case(
            "CASE-REVIEW-TEST-MULTI-REJECT",
            multi=True,
            review_triggers=("amount_promise",),
        )
        await case["graph"].ainvoke(case["state"], config=case["config"])
        await case["graph"].ainvoke(
            self.resume("approve", "medical_doctor"), config=case["config"],
        )
        final = await case["graph"].ainvoke(
            self.resume("reject", "medical_insurance_specialist"), config=case["config"],
        )

        self.assertEqual(final["review_status"], "rejected")
        self.assertEqual(final["doctor_review"]["status"], "rejected")
        self.assertIn("未发布", final["final_response"])
        self.assertEqual(len(final["doctor_review"]["approvals"]), 1)
        rejection = final["doctor_review"]["rejection"]
        self.assertEqual(rejection["decision"], "reject")
        self.assertEqual(rejection["reviewer_role"], "medical_insurance_specialist")
        self.assertEqual(rejection["draft_version"], 1)

    async def test_conditional_role_is_not_required_without_output_trigger(self):
        case = self.build_case(
            "CASE-REVIEW-TEST-NO-CONDITIONAL-TRIGGER",
            multi=True,
            review_triggers=(),
        )
        pending = await case["graph"].ainvoke(case["state"], config=case["config"])
        review = self.review_payload(pending)
        self.assertIn("medical_insurance_specialist", review["reviewer_roles"])
        self.assertEqual(review["required_reviewer_roles"], ["medical_doctor"])
        self.assertEqual(review["pending_reviewer_roles"], ["medical_doctor"])

        final = await case["graph"].ainvoke(
            self.resume("approve", "medical_doctor"), config=case["config"],
        )
        self.assertNotIn("__interrupt__", final)
        self.assertEqual(final["review_status"], "approved")
        self.assertEqual(len(final["doctor_review"]["approvals"]), 1)

    async def test_required_review_without_any_allowed_role_fails_closed(self):
        state = create_initial_graph_state(
            case_id="CASE-REVIEW-TEST-MISSING-ROLE",
            scene_id="elderly-t2dm",
            user_query="审核配置缺失测试",
            created_at="2026-12-16T10:00:00+08:00",
            as_of_date="2026-12-16",
        )
        state["route_decision"] = {
            "degraded": False,
            "required_workers": [],
            "missing_slots": [],
            "hitl_required": True,
            "reviewer_roles": [],
            "mandatory_reviewer_roles": [],
            "conditional_review_triggers": [],
            "conditional_reviewer_roles": {},
            "execution_policy": {},
            "audit": {},
        }
        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=lambda payload: {},
            resolve_conflicts=lambda payload: {"conflict_report": {"status": "clear"}},
            synthesize=lambda payload: {"draft_response": "不得发布的草案"},
            compliance=lambda payload: {"compliance_report": {"passed": True}},
        ))
        result = await graph.ainvoke(state)

        self.assertEqual(result["review_status"], "blocked_compliance")
        self.assertIn("未发布", result["final_response"])
        self.assertNotEqual(result["final_response"], "不得发布的草案")


if __name__ == "__main__":
    unittest.main()
