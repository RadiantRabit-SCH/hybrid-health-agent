#!/usr/bin/env python
# -*- coding: utf-8 -*-

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from hybrid_router.llm_router import StubLLMClient
from hybrid_router.models import RouterConfig
from hybrid_router.router import HybridRouter
from hybrid_router.rules import RuleEngine
from hybrid_router.scene_pack import ScenePackValidationError, load_scene_pack_by_name


class RouterTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")
        cls.complete_slots = {
            "insured_place": "河北省",
            "treatment_place": "北京市",
            "insurance_type": "resident",
            "chronic_disease": "高血压",
            "service_type": "门诊慢特病",
            "service_date": "2026-12-08",
            "chronic_id_done": "yes",
            "filing_done": "yes",
            "medication_name": "二甲双胍",
            "product_id": "commercial-1",
            "plan_version": "v1",
            "service_item": "continuous_glucose_monitoring",
            "vaccine_name": "流感",
            "query_place": "北京市",
            "chronic_diseases": ["高血压", "2型糖尿病"],
            "followup_months": 3,
        }

    @staticmethod
    def payload(**overrides):
        value = {
            "intent": "standard_knowledge",
            "need_local_policy": False,
            "need_commercial": False,
            "need_supply": False,
            "need_multi_source": False,
            "risk_level": "low",
            "confidence": 0.9,
            "rationale": "测试结构化评估",
            "suggested_task_ids": [],
        }
        value.update(overrides)
        return value

    def decision(
        self, query, response=None, error=None, slots=None, elapsed_ms=0,
        config=None, context_flags=None,
    ):
        client = StubLLMClient(response=response, error=error)
        router = HybridRouter(self.pack, client, config=config)
        return router.route(
            query,
            self.complete_slots if slots is None else slots,
            elapsed_ms=elapsed_ms,
            context_flags=context_flags,
            as_of_date="2026-12-09",
        )


class RouteCompositionTests(RouterTestCase):
    def test_l1_reactive_is_upgraded_by_l2_high_risk(self):
        result = self.decision(
            "乙肝疫苗第几针什么时候打？请介绍免疫程序",
            self.payload(intent="comprehensive_complex", need_multi_source=True, risk_level="high"),
        )
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.upgrade_from, "reactive")
        self.assertTrue(result.escalated)
        self.assertTrue(result.hitl_required)
        self.assertEqual(result.required_workers, ("medication",))

    def test_l1_reactive_is_upgraded_by_commercial_and_supply(self):
        for response, worker in [
            (self.payload(intent="commercial_coverage", need_commercial=True, risk_level="medium"), "commercial"),
            (self.payload(intent="vaccine_supply", need_supply=True, risk_level="medium"), "supply"),
        ]:
            with self.subTest(worker=worker):
                result = self.decision("乙肝疫苗第几针什么时候打？请介绍免疫程序", response)
                self.assertEqual(result.route, "deliberative")
                self.assertIn(worker, result.required_workers)

    def test_l1_high_risk_cannot_be_downgraded(self):
        result = self.decision("二甲双胍剂量如何调整", self.payload())
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.risk_level, "high")
        self.assertTrue(result.hitl_required)
        self.assertEqual(result.required_workers, ("medication",))

    def test_l1_hybrid_is_upgraded_by_l2_high_risk(self):
        result = self.decision(
            "请生成三个月随访计划",
            self.payload(intent="comprehensive_complex", need_multi_source=True, risk_level="high"),
        )
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.upgrade_from, "hybrid_followup")

    def test_l2_standard_knowledge_stays_reactive(self):
        result = self.decision("什么是糖化血红蛋白", self.payload(confidence=0.95))
        self.assertEqual(result.route, "reactive")
        self.assertEqual(result.intent, "standard_knowledge")
        self.assertFalse(result.hitl_required)
        self.assertEqual(result.confidence_source, "l2")

    def test_low_confidence_threshold_boundary(self):
        at_threshold = self.decision("什么是糖化血红蛋白", self.payload(confidence=0.75))
        below = self.decision("什么是糖化血红蛋白", self.payload(confidence=0.749))
        self.assertEqual(at_threshold.route, "reactive")
        self.assertEqual(below.route, "deliberative")
        self.assertEqual(below.upgrade_from, "reactive")
        self.assertEqual(below.required_workers, ())
        self.assertFalse(below.hitl_required)

    def test_low_confidence_is_recorded_with_complex_upgrade(self):
        result = self.decision(
            "乙肝疫苗第几针什么时候打？请介绍免疫程序",
            self.payload(
                intent="comprehensive_complex", need_multi_source=True,
                risk_level="medium", confidence=0.2,
            ),
        )
        self.assertEqual(result.route, "deliberative")
        self.assertTrue(any("低置信信号" in reason for reason in result.reasons))
        self.assertTrue(result.audit["composition"]["low_confidence"])
        self.assertEqual(result.confidence_source, "l2_low_confidence")

    def test_first_upgrade_source_is_preserved(self):
        result = self.decision(
            "乙肝疫苗第几针什么时候打？请介绍免疫程序",
            self.payload(intent="followup_plan", risk_level="high"),
        )
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.upgrade_from, "reactive")

    def test_all_complex_intents_enter_deliberative(self):
        responses = [
            self.payload(intent="medication_complex", risk_level="high"),
            self.payload(intent="localized_policy", need_local_policy=True, need_multi_source=True, risk_level="medium"),
            self.payload(intent="commercial_coverage", need_commercial=True, risk_level="medium"),
            self.payload(intent="vaccine_supply", need_supply=True, risk_level="medium"),
            self.payload(intent="vaccine_complex", need_multi_source=True, risk_level="medium"),
            self.payload(intent="comprehensive_complex", need_multi_source=True, risk_level="medium"),
        ]
        for response in responses:
            with self.subTest(intent=response["intent"]):
                result = self.decision("请结合我的情况评估", response)
                self.assertEqual(result.route, "deliberative")

    def test_l2_followup_and_low_confidence_followup(self):
        followup = self.decision("后续怎么管理", self.payload(intent="followup_plan"))
        low = self.decision("后续怎么管理", self.payload(intent="followup_plan", confidence=0.2))
        self.assertEqual(followup.route, "hybrid_followup")
        self.assertEqual(low.route, "deliberative")
        self.assertEqual(low.upgrade_from, "hybrid_followup")

    def test_l2_errors_fail_closed_and_configuration_blocks(self):
        for error in ["input_error", "scene_contract_error", "offline", "timeout", "parse_error", "output_schema_error", "configuration_error", "provider_error"]:
            with self.subTest(error=error):
                result = self.decision("帮我看看", error=error)
                self.assertEqual(result.route, "deliberative")
                self.assertEqual(
                    result.next_action,
                    "blocked" if error in {"input_error", "scene_contract_error", "configuration_error"} else "execute",
                )
                self.assertEqual(result.confidence, 0.0)
                self.assertEqual(result.audit["l2"]["error_type"], error)

    def test_l2_error_preserves_deterministic_l1_safety_floor(self):
        result = self.decision("二甲双胍剂量如何调整", error="timeout")
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.required_workers, ("medication",))
        self.assertTrue(result.hitl_required)
        self.assertEqual(result.confidence, 1.0)
        self.assertEqual(result.confidence_source, "deterministic_l1_with_l2_error")

    def test_multi_task_worker_reviewer_and_trigger_union(self):
        result = self.decision(
            "请综合评估",
            self.payload(
                intent="comprehensive_complex", need_local_policy=True,
                need_commercial=True, need_supply=True, need_multi_source=True,
                risk_level="medium",
                suggested_task_ids=["benefit_estimate", "benefit_package_match", "vaccine_supply_query"],
            ),
        )
        self.assertEqual(set(result.required_workers), {"policy", "commercial", "supply"})
        self.assertEqual(set(result.reviewer_roles), {"medical_insurance_specialist", "insurance_specialist"})
        self.assertFalse(result.hitl_required)
        self.assertIn("amount_promise", result.conditional_review_triggers)
        self.assertIn("coverage_promise", result.conditional_review_triggers)

    def test_l1_and_l2_tasks_are_combined(self):
        result = self.decision(
            "河北参保在北京如何报销",
            self.payload(
                intent="comprehensive_complex", need_local_policy=True,
                need_commercial=True, need_multi_source=True, risk_level="medium",
                suggested_task_ids=["benefit_package_match"],
            ),
        )
        self.assertEqual(set(result.required_workers), {"policy", "commercial"})
        self.assertIn("benefit_package_match", result.task_ids)
        self.assertTrue(any(task in result.task_ids for task in ["benefit_estimate", "cross_region_settle"]))

    def test_missing_slots_force_clarification_and_preserve_original_upgrade(self):
        result = self.decision("后续怎么管理", self.payload(intent="followup_plan"), slots={})
        self.assertEqual(result.route, "deliberative")
        self.assertEqual(result.next_action, "clarify")
        self.assertEqual(result.upgrade_from, "hybrid_followup")
        self.assertIn("chronic_diseases", result.missing_slots)
        self.assertTrue(result.clarifications)
        self.assertFalse(result.degraded)

    def test_budget_degradation_never_bypasses_hitl(self):
        result = self.decision("二甲双胍剂量如何调整", elapsed_ms=30001)
        self.assertEqual(result.route, "deliberative")
        self.assertTrue(result.degraded)
        self.assertTrue(result.execution_policy.allow_partial)
        self.assertEqual(result.execution_policy.partial_output_scope, "evidence_and_gaps_only")
        self.assertTrue(result.execution_policy.compliance_required)
        self.assertTrue(result.execution_policy.hitl_required)
        self.assertEqual(result.execution_policy.remaining_budget_ms, 0)

    def test_budget_boundary_is_not_degraded(self):
        with patch("hybrid_router.llm_router._elapsed_ms", return_value=0):
            result = self.decision("二甲双胍剂量如何调整", elapsed_ms=30000)
        self.assertFalse(result.degraded)
        self.assertEqual(result.execution_policy.remaining_budget_ms, 0)

    def test_invalid_elapsed_and_config_are_rejected(self):
        for elapsed in [-1, float("nan"), float("inf"), "1"]:
            with self.subTest(elapsed=elapsed):
                with self.assertRaises(ValueError):
                    self.decision("问题", elapsed_ms=elapsed)
        for config in [
            {"low_confidence_threshold": -0.1},
            {"low_confidence_threshold": 1.1},
            {"low_confidence_threshold": float("nan")},
            {"deliberative_budget_ms": 0},
        ]:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    RouterConfig(**config)

    def test_mismatched_rule_engine_pack_is_rejected(self):
        other_metadata = self.pack.metadata.model_copy(update={"version": "9.9.9"})
        other_pack = self.pack.model_copy(update={"metadata": other_metadata})
        with self.assertRaises(ValueError):
            HybridRouter(self.pack, StubLLMClient(), rules=RuleEngine(other_pack))

    def test_router_production_gate_rejects_draft_before_l2(self):
        client = StubLLMClient(self.payload())
        router = HybridRouter(self.pack, client, config={"require_approved_scene": True})
        with self.assertRaises(ScenePackValidationError):
            router.route("问题", self.complete_slots)
        self.assertEqual(client.calls, [])

    def test_decision_and_audit_are_json_serializable_without_patient_id(self):
        slots = dict(self.complete_slots, patient_id="PRIVATE_PATIENT")
        result = self.decision("二甲双胍剂量如何调整", slots=slots)
        serialized = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn("PRIVATE_PATIENT", serialized)
        self.assertEqual(result.audit["scene"]["version"], "0.5.0")
        self.assertIn("composition", result.audit)


class AsyncRouterTests(RouterTestCase, unittest.IsolatedAsyncioTestCase):
    async def test_async_router_uses_async_l2_contract(self):
        class AsyncStub(StubLLMClient):
            def __init__(self, response):
                super().__init__(response)
                self.async_calls = 0

            async def aroute(self, text, slots, scene, candidate_tasks=()):
                self.async_calls += 1
                return await super().aroute(text, slots, scene, candidate_tasks)

        client = AsyncStub(self.payload())
        router = HybridRouter(self.pack, client)
        result = await router.aroute("什么是糖化血红蛋白", self.complete_slots)
        self.assertEqual(result.route, "reactive")
        self.assertEqual(client.async_calls, 1)


class GoldenRouteTests(RouterTestCase):
    def test_all_active_router_golden_cases(self):
        path = Path(__file__).with_name("golden_routes.yaml")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        cases = [
            case for case in data["cases"]
            if case["status"] == "active" and case["execution_layer"] == "router"
        ]
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case_id=case["id"]):
                result = self.decision(
                    case["query"],
                    response=case.get("l2_stub"),
                    error=case.get("l2_error"),
                    slots=case.get("slots", {}),
                    elapsed_ms=case.get("elapsed_ms", 0),
                    context_flags=case.get("context_flags"),
                )
                expected = {**data["expected_defaults"], **case["expected"]}
                self.assertEqual(result.route, expected["route"])
                self.assertEqual(set(result.task_ids), set(expected["task_ids"]))
                self.assertEqual(result.intent, expected["intent"])
                self.assertEqual(result.risk_level, expected["risk_level"])
                self.assertEqual(set(result.required_workers), set(expected["required_workers"]))
                self.assertEqual(set(result.reviewer_roles), set(expected["reviewer_roles"]))
                self.assertEqual(result.hitl_required, expected["hitl_required"])
                self.assertEqual(result.next_action, expected["next_action"])
                self.assertEqual(set(result.missing_slots), set(expected["missing_slots"]))
                self.assertEqual(result.escalated, expected["escalated"])
                self.assertEqual(result.upgrade_from, expected["upgrade_from"])
                self.assertEqual(result.degraded, expected["degraded"])


if __name__ == "__main__":
    unittest.main()
