#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""L1 规则引擎离线单元测试，不调用 LLM 或外部接口。"""

import json
import unittest
from dataclasses import FrozenInstanceError

from hybrid_router.rules import RuleEngine
from hybrid_router.scene_pack import load_scene_pack_by_name


class RuleEngineTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RuleEngine(load_scene_pack_by_name("elderly_t2dm"))

    def evaluate(self, query, slots=None, **kwargs):
        kwargs.setdefault("as_of_date", "2026-12-07")
        return self.engine.evaluate(query, slots, **kwargs)


class RoutingTests(RuleEngineTestCase):
    def test_standard_vaccine_knowledge_uses_reactive(self):
        result = self.evaluate("乙肝疫苗第几针什么时候打？请介绍国家免疫程序。")
        self.assertEqual(result.forced_route, "reactive")
        self.assertEqual(result.intent, "standard_knowledge")
        self.assertEqual(result.task_ids, ("vaccine_schedule",))
        self.assertEqual(result.matched_rule_ids, ("R-R01",))
        self.assertEqual(result.risk_level, "low")
        self.assertFalse(result.high_risk)
        self.assertFalse(result.hitl_required)
        self.assertEqual(result.required_workers, ())

    def test_reactive_none_of_and_task_level_upgrade(self):
        result = self.evaluate("早产儿乙肝疫苗第几针什么时候打？")
        self.assertNotIn("R-R01", result.matched_rule_ids)
        self.assertEqual(result.forced_route, "deliberative")
        self.assertEqual(result.intent, "vaccine_complex")
        self.assertEqual(result.required_workers, ("medication",))
        self.assertIn("早产", result.upgrade_terms)
        self.assertEqual(result.risk_level, "medium")
        self.assertTrue(result.hitl_required)
        self.assertIn("medical_doctor", result.reviewer_roles)

    def test_high_risk_medication_requires_hitl(self):
        result = self.evaluate(
            "肌酐130，二甲双胍还能用吗？需要调整剂量吗？",
            {"medication_name": "二甲双胍"},
        )
        self.assertEqual(result.forced_route, "deliberative")
        self.assertEqual(result.intent, "medication_complex")
        self.assertEqual(result.risk_level, "high")
        self.assertTrue(result.high_risk)
        self.assertTrue(result.hitl_required)
        self.assertEqual(result.required_workers, ("medication",))
        self.assertIn("R-D03", result.matched_rule_ids)

    def test_deliberative_precedes_hybrid_and_reactive(self):
        result = self.evaluate(
            "生成随访计划，介绍疫苗第几针，并说明异地报销。",
            {"chronic_diseases": ["高血压"]},
        )
        self.assertEqual(result.forced_route, "deliberative")
        self.assertIn("R-D01", result.matched_rule_ids)
        self.assertIn("R-H01", result.matched_rule_ids)
        self.assertIn("R-R01", result.matched_rule_ids)
        self.assertEqual(
            result.task_ids,
            ("benefit_estimate", "cross_region_settle", "vaccine_schedule", "followup_plan"),
        )

    def test_followup_hybrid_and_high_risk_precedence(self):
        low_risk = self.evaluate(
            "请生成三个月随访计划。",
            {"chronic_diseases": ["高血压", "2型糖尿病"]},
        )
        self.assertEqual(low_risk.forced_route, "hybrid_followup")
        self.assertEqual(low_risk.intent, "followup_plan")
        self.assertEqual(low_risk.matched_rule_ids, ("R-H01",))

        high_risk = self.evaluate("生成随访计划，并直接调整二甲双胍剂量。")
        self.assertEqual(high_risk.forced_route, "deliberative")
        self.assertEqual(high_risk.intent, "medication_complex")
        self.assertNotIn("R-H01", high_risk.matched_rule_ids)
        self.assertTrue(high_risk.high_risk)

    def test_multi_intent_unions_tasks_workers_and_reviewers(self):
        result = self.evaluate(
            "商保健康管理包能否支付流感疫苗，河北参保在北京异地如何报销，附近是否有库存？"
        )
        self.assertEqual(result.forced_route, "deliberative")
        self.assertEqual(result.intent, "comprehensive_complex")
        self.assertEqual(
            set(result.required_workers),
            {"policy", "commercial", "supply"},
        )
        self.assertEqual(
            set(result.reviewer_roles),
            {"medical_insurance_specialist", "insurance_specialist"},
        )
        self.assertEqual(
            set(result.conditional_review_triggers),
            {"amount_promise", "direct_settlement_claim", "coverage_promise", "claim_promise"},
        )

    def test_candidate_fallback_can_select_reactive_task(self):
        result = self.evaluate("剂次")
        self.assertEqual(result.matched_rules, ())
        self.assertEqual(result.task_ids, ("vaccine_schedule",))
        self.assertEqual(result.forced_route, "reactive")
        self.assertEqual(result.candidate_matches[0].hit_count, 1)

    def test_candidate_same_score_returns_union_and_safe_route(self):
        result = self.evaluate("二甲双胍 剂次")
        self.assertEqual(result.task_ids, ("med_safety_review", "vaccine_schedule"))
        self.assertEqual(result.forced_route, "deliberative")
        self.assertEqual(result.intent, "medication_complex")
        self.assertTrue(result.high_risk)
        self.assertTrue(all(candidate.hit_count == 1 for candidate in result.candidate_matches))

    def test_candidate_highest_hit_count_wins(self):
        result = self.evaluate("二甲双胍 胰岛素 剂次")
        self.assertEqual(result.task_ids, ("med_safety_review",))
        self.assertEqual(result.forced_route, "deliberative")
        self.assertEqual(len(result.candidate_matches), 2)
        self.assertEqual(max(candidate.hit_count for candidate in result.candidate_matches), 2)

    def test_explicit_rule_task_beats_candidate_keyword_score(self):
        result = self.evaluate("第几针 二甲双胍 胰岛素")
        self.assertEqual(result.matched_rule_ids, ("R-R01",))
        self.assertEqual(result.task_ids, ("vaccine_schedule",))
        self.assertEqual(result.forced_route, "reactive")
        self.assertEqual(max(candidate.hit_count for candidate in result.candidate_matches), 2)

    def test_no_match_returns_none_for_l2(self):
        result = self.evaluate("请介绍一下相关知识。")
        self.assertIsNone(result.forced_route)
        self.assertIsNone(result.intent)
        self.assertIsNone(result.risk_level)
        self.assertEqual(result.task_ids, ())
        self.assertEqual(result.required_workers, ())
        self.assertFalse(result.hitl_required)
        self.assertIn("交由L2评估", result.route_reason)

    def test_text_normalization_and_keyword_deduplication(self):
        self.assertEqual(RuleEngine._normalize(" Ａ  B\n"), "ab")
        normalized = RuleEngine._normalize("第几针第几针")
        self.assertEqual(RuleEngine._hit(normalized, ["", "第几针", "第几针"]), ("第几针",))
        result = self.evaluate("  第几针\n什么时候打  ")
        self.assertEqual(result.forced_route, "reactive")

    def test_invalid_text_is_rejected(self):
        for value in (None, "", "  \n", 123):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.evaluate(value)

    def test_result_contains_scene_version_and_structured_hits(self):
        result = self.evaluate("乙肝疫苗第几针什么时候打？")
        self.assertEqual(result.scene_id, "elderly-t2dm")
        self.assertEqual(result.scene_version, "0.5.0")
        hit = result.matched_rules[0]
        self.assertEqual(hit.rule_id, "R-R01")
        self.assertEqual(hit.task_id, "vaccine_schedule")
        self.assertEqual(hit.group, "force_reactive")
        self.assertEqual(set(hit.matched_terms), {"第几针", "什么时候打"})


class SlotTests(RuleEngineTestCase):
    def test_missing_value_semantics(self):
        missing_values = (None, "unknown", "", "  ", [], (), {}, set())
        for value in missing_values:
            with self.subTest(value=value):
                self.assertTrue(RuleEngine.is_missing(value))

        known_values = (False, True, 0, "no", "yes", [0], {"value": 0})
        for value in known_values:
            with self.subTest(value=value):
                self.assertFalse(RuleEngine.is_missing(value))

    def test_followup_default_and_missing_slots(self):
        missing = self.evaluate("请生成三个月随访计划。")
        self.assertEqual(missing.missing_slots, ("chronic_diseases",))
        self.assertNotIn("followup_months", missing.missing_slots)

        complete = self.evaluate(
            "请生成三个月随访计划。",
            {"chronic_diseases": ["高血压"]},
        )
        self.assertEqual(complete.missing_slots, ())
        self.assertEqual(complete.clarify, ())

    def policy_slots(self):
        return {
            "insured_place": "河北省石家庄市",
            "treatment_place": "北京市",
            "insurance_type": "居民",
            "chronic_disease": "hypertension",
            "service_type": "chronic_special_outpatient",
            "chronic_id_done": "no",
            "filing_done": False,
        }

    def test_policy_defaults_value_map_and_known_no(self):
        result = self.evaluate(
            "河北参保在北京门诊慢特病就医，高血压未认定且未备案，能直接结算吗？",
            self.policy_slots(),
        )
        self.assertEqual(result.missing_slots, ())
        self.assertEqual(result.intent, "localized_policy")
        self.assertEqual(result.required_workers, ("policy",))

    def test_unknown_none_and_mapped_unknown_are_missing(self):
        slots = self.policy_slots()
        slots.update(chronic_id_done="unknown", filing_done=None, insurance_type="未提供")
        result = self.evaluate(
            "河北参保在北京门诊慢特病就医，高血压未认定且未备案，能直接结算吗？",
            slots,
        )
        self.assertEqual(
            set(result.missing_slots),
            {"insurance_type", "chronic_id_done", "filing_done"},
        )
        request = next(item for item in result.clarify if item.slot == "chronic_id_done")
        self.assertEqual(request.allowed_values, ("yes", "no", "unknown"))

    def test_conditional_slots_ignored_when_context_flag_is_false(self):
        result = self.evaluate(
            "二甲双胍还能用吗，需要结合肾功能吗？",
            {"medication_name": "二甲双胍"},
            context_flags={"renal_risk_relevant": False},
        )
        self.assertEqual(result.missing_slots, ())

    def test_conditional_slots_require_one_complete_group(self):
        result = self.evaluate(
            "二甲双胍还能用吗，需要结合肾功能吗？",
            {"medication_name": "二甲双胍"},
            context_flags={"renal_risk_relevant": True},
        )
        self.assertEqual(
            set(result.missing_slots),
            {"egfr_value", "egfr_unit", "egfr_measured_at"},
        )
        self.assertTrue(all(request.alternative_groups for request in result.clarify))

    def test_conditional_slots_prefer_partial_scr_group(self):
        result = self.evaluate(
            "二甲双胍还能用吗，需要结合肾功能吗？",
            {"medication_name": "二甲双胍", "scr_value": 130},
            context_flags={"renal_risk_relevant": True},
        )
        self.assertEqual(set(result.missing_slots), {"scr_unit", "scr_measured_at"})
        self.assertFalse(any("egfr" in name for name in result.missing_slots))

    def test_conditional_slots_accept_complete_either_group(self):
        complete_groups = [
            {
                "scr_value": 130,
                "scr_unit": "umol_L",
                "scr_measured_at": "2026-12-01",
            },
            {
                "egfr_value": 52,
                "egfr_unit": "mL_min_1_73m2",
                "egfr_measured_at": "2026-12-01",
            },
        ]
        for group in complete_groups:
            with self.subTest(group=group):
                slots = {"medication_name": "二甲双胍", **group}
                result = self.evaluate(
                    "二甲双胍还能用吗，需要结合肾功能吗？",
                    slots,
                    context_flags={"renal_risk_relevant": True},
                )
                self.assertEqual(result.missing_slots, ())

    def test_conditional_group_tie_uses_declared_order(self):
        result = self.evaluate(
            "二甲双胍还能用吗，需要结合肾功能吗？",
            {"medication_name": "二甲双胍", "scr_value": 130, "egfr_value": 52},
            context_flags={"renal_risk_relevant": True},
        )
        self.assertEqual(set(result.missing_slots), {"egfr_unit", "egfr_measured_at"})

    def test_multi_task_clarification_tracks_blocking_tasks(self):
        result = self.evaluate("河北参保，异地在北京门诊慢特病就医，高血压能直接结算吗？")
        request = next(item for item in result.clarify if item.slot == "insured_place")
        self.assertEqual(request.task_ids, ("benefit_estimate", "cross_region_settle"))
        self.assertIn("treatment_place", result.missing_slots)
        self.assertIn("chronic_id_done", result.missing_slots)
        self.assertIn("filing_done", result.missing_slots)

    def test_invalid_as_of_date_is_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate("第几针", as_of_date="2026-02-30")


class ResultContractTests(RuleEngineTestCase):
    def test_result_is_frozen_and_json_serializable(self):
        result = self.evaluate("第几针")
        with self.assertRaises(FrozenInstanceError):
            result.forced_route = "deliberative"
        payload = result.to_dict()
        self.assertEqual(payload["scene_version"], "0.5.0")
        self.assertEqual(payload["matched_rules"][0]["rule_id"], "R-R01")
        self.assertIn("forced_route", json.dumps(payload, ensure_ascii=False))

    def test_matched_rule_ids_preserve_rule_order(self):
        result = self.evaluate("随访计划 第几针 报销")
        self.assertEqual(result.matched_rule_ids[0], "R-D01")
        self.assertIn("R-H01", result.matched_rule_ids)
        self.assertIn("R-R01", result.matched_rule_ids)
        self.assertEqual(result.forced_route, "deliberative")


if __name__ == "__main__":
    unittest.main()
