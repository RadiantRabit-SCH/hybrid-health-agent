#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""四条政策与支付领域规则的隔离单元测试，不调用真实LLM或外部接口。"""

import unittest

import medical_hybrid_health_advisor_langgraph as advisor


def make_policy_state(query: str, chronic_conditions=None):
    profile = dict(advisor.SAMPLE_PATIENT_PROFILES["patient1"])
    if chronic_conditions is not None:
        profile["chronic_conditions"] = chronic_conditions
    return {
        "user_query": query,
        "patient_profile": profile,
        "required_workers": ["policy"],
        "as_of_date": "2026-12-04",
    }


def make_cross_province_policy_evidence():
    return {
        "evidence_id": "E1",
        "worker": "policy",
        "status": "ok",
        "data": {
            "request": {"cross_province": True},
            "records": [{
                "document_id": "POLICY-TEST-001",
                "policy": {"reimbursement_ratio": 0.8},
            }],
        },
        "source": {"provider": "unit_test"},
        "checked_at": "2026-12-04T18:00:00+08:00",
    }


class CrossProvincePolicySplitTests(unittest.TestCase):
    """规则一：就医地目录、参保地政策。"""

    def test_rule_is_registered_and_in_prompt(self):
        rule = advisor.DOMAIN_RULES["cross_province_policy_split"]
        self.assertEqual(rule["medical_catalog_source"], "就医地目录")
        self.assertEqual(rule["treatment_benefit_source"], "参保地政策")
        self.assertIn("就医地目录、参保地政策", advisor.PLAN_SYNTHESIS_PROMPT)

    def test_cross_province_policy_split_validation(self):
        evidence = [make_cross_province_policy_evidence()]
        valid = advisor.run_compliance_checks(
            "药品范围按就医地目录；报销比例80%按参保地政策[POLICY-TEST-001]。",
            evidence,
        )
        self.assertTrue(valid["passed"], valid["violations"])

        invalid_cases = [
            (
                "药品范围按目录；报销比例80%按参保地政策[POLICY-TEST-001]。",
                "跨省目录结论未明确采用就医地目录",
            ),
            (
                "药品范围按就医地目录；报销比例80%[POLICY-TEST-001]。",
                "跨省待遇结论未明确采用参保地政策",
            ),
        ]
        for draft, expected_violation in invalid_cases:
            with self.subTest(expected_violation=expected_violation):
                report = advisor.run_compliance_checks(draft, evidence)
                self.assertFalse(report["passed"])
                self.assertIn(expected_violation, report["violations"])

    def test_same_province_different_city_is_not_cross_province(self):
        state = make_policy_state(
            "河北参保在河北省保定市门诊慢特病就医，高血压已认定已备案，能直接结算吗？"
        )
        result = advisor.clarify_slots(state)
        self.assertFalse(result["policy_query"]["cross_province"])
        self.assertIsNone(result["settlement_block"])


class ChronicDiseaseWhitelistTests(unittest.TestCase):
    """规则二：10种门诊慢特病跨省直接结算白名单。"""

    def test_all_ten_whitelist_diseases_pass_disease_gate(self):
        self.assertEqual(len(advisor.CROSS_PROVINCE_CHRONIC_DISEASES), 10)
        for disease in advisor.CROSS_PROVINCE_CHRONIC_DISEASES:
            with self.subTest(disease=disease):
                state = make_policy_state(
                    f"河北参保在北京门诊慢特病就医，{disease}已认定已备案，能直接结算吗？",
                    [disease],
                )
                result = advisor.clarify_slots(state)
                self.assertEqual(result["policy_query"]["disease"], disease)
                self.assertIsNone(result["settlement_block"])
                self.assertIn(disease, advisor.PLAN_SYNTHESIS_PROMPT)

    def test_non_whitelist_disease_is_explicitly_blocked(self):
        state = make_policy_state(
            "河北参保在北京门诊慢特病就医，痛风已认定已备案，能直接结算吗？",
            ["痛风"],
        )
        result = advisor.clarify_slots(state)
        block = result["settlement_block"]
        self.assertEqual(block["code"], "DISEASE_NOT_IN_WHITELIST")
        self.assertIn("先自费", block["message"])
        self.assertIn("手工报销", block["message"])


class RecognitionAndFilingTests(unittest.TestCase):
    """规则三：待遇认定和异地就医备案均为前置条件。"""

    def test_missing_prerequisite_combinations_are_blocked(self):
        cases = [
            ("未认定", "已备案", "参保地待遇认定"),
            ("已认定", "未备案", "异地就医备案"),
            ("未认定", "未备案", "参保地待遇认定"),
        ]
        for recognition, filing, expected_text in cases:
            with self.subTest(recognition=recognition, filing=filing):
                state = make_policy_state(
                    f"河北参保在北京门诊慢特病就医，高血压{recognition}且{filing}，能直接结算吗？"
                )
                result = advisor.clarify_slots(state)
                block = result["settlement_block"]
                self.assertEqual(block["code"], "PREREQUISITES_NOT_MET")
                self.assertIn(expected_text, block["message"])
                self.assertIn("拦截", block["message"])

    def test_compliance_requires_and_injects_settlement_block(self):
        state = make_policy_state(
            "河北参保在北京门诊慢特病就医，高血压未认定且未备案，能直接结算吗？"
        )
        block = advisor.clarify_slots(state)["settlement_block"]
        missing = advisor.run_compliance_checks("请按规定办理。", [], block)
        self.assertFalse(missing["passed"])
        self.assertIn("缺少显式结算拦截代码", missing["violations"][0])

        checked = advisor.compliance_check({
            "draft_response": "请按规定办理。",
            "evidence_items": [],
            "settlement_block": block,
        })
        self.assertTrue(checked["compliance_report"]["passed"])
        self.assertIn("PREREQUISITES_NOT_MET", checked["draft_response"])
        self.assertIn(block["message"], checked["draft_response"])


class CommercialHealthPackageTests(unittest.TestCase):
    """规则四：商保健康管理包的服务和监管边界。"""

    def setUp(self):
        self.evidence = [advisor.commercial_worker({})["evidence_items"][0]]

    def test_service_scope_and_regulatory_cost_cap(self):
        rule = advisor.DOMAIN_RULES["commercial_health_management_boundary"]
        self.assertEqual(rule["cost_cap_ratio"], 0.20)
        self.assertEqual(len(rule["service_types"]), 7)
        self.assertIn("不得替代诊疗", advisor.PLAN_SYNTHESIS_PROMPT)

        valid = advisor.run_compliance_checks(
            "纳入保险产品责任条款的健康管理服务分摊成本不得超过净保险费20%。",
            self.evidence,
        )
        self.assertTrue(valid["passed"], valid["violations"])

        invalid = advisor.run_compliance_checks(
            "该服务成本为净保险费20%。",
            self.evidence,
        )
        self.assertFalse(invalid["passed"])
        self.assertTrue(any("20%仅可用于" in item for item in invalid["violations"]))

    def test_health_package_cannot_replace_medical_diagnosis(self):
        drafts = [
            "该健康管理包可以替代诊疗。",
            "该服务可以直接诊断。",
            "使用健康管理包无需医生。",
        ]
        for draft in drafts:
            with self.subTest(draft=draft):
                report = advisor.run_compliance_checks(draft, self.evidence)
                self.assertFalse(report["passed"])
                self.assertTrue(any("不得替代诊疗" in item for item in report["violations"]))


if __name__ == "__main__":
    unittest.main()
