#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""L2 模型层离线单元测试；生产客户端使用本地Runnable模拟，不访问网络。"""

import asyncio
import json
import math
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import yaml
from pydantic import ValidationError
from langchain_core.runnables import RunnableLambda, RunnableSerializable

from hybrid_router.llm_router import (
    L2RouteResult,
    LLMRouteOutput,
    LangChainLLMClient,
    StubLLMClient,
    sanitize_slots_for_router,
)
from hybrid_router.scene_pack import ScenePack, load_scene_pack_by_name


class StructuredOutputAdapter:
    def __init__(self, runnable):
        self.runnable = runnable

    def invoke(self, *args, **kwargs):
        return self.runnable.invoke(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await self.runnable.ainvoke(*args, **kwargs)

    def with_structured_output(self, schema):
        return self.runnable


def structured_runnable(function):
    return StructuredOutputAdapter(RunnableLambda(function))


class L2TestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")

    @staticmethod
    def valid_payload(**overrides):
        payload = {
            "intent": "localized_policy",
            "need_local_policy": True,
            "need_commercial": False,
            "need_supply": False,
            "need_multi_source": True,
            "risk_level": "medium",
            "confidence": 0.86,
            "rationale": "跨统筹区待遇问题需要政策取证。",
            "suggested_task_ids": ["cross_region_settle"],
        }
        payload.update(overrides)
        return payload

    def production_client(self, function, **kwargs):
        kwargs.setdefault("model_name", "offline-fake")
        kwargs.setdefault("require_approved_scene", False)
        return LangChainLLMClient(structured_runnable(function), **kwargs)


class SchemaTests(L2TestCase):
    def test_valid_output_deduplicates_tasks_and_is_frozen(self):
        output = LLMRouteOutput.model_validate(self.valid_payload(
            suggested_task_ids=["cross_region_settle", "cross_region_settle"],
        ))
        self.assertEqual(output.suggested_task_ids, ["cross_region_settle"])
        with self.assertRaises(ValidationError):
            output.confidence = 0.1

    def test_every_registered_intent_has_a_valid_schema_shape(self):
        examples = {
            "standard_knowledge": self.valid_payload(
                intent="standard_knowledge", need_local_policy=False,
                need_multi_source=False, risk_level="low", suggested_task_ids=["vaccine_schedule"],
            ),
            "medication_complex": self.valid_payload(
                intent="medication_complex", need_local_policy=False,
                need_multi_source=False, risk_level="high", suggested_task_ids=["med_safety_review"],
            ),
            "localized_policy": self.valid_payload(),
            "commercial_coverage": self.valid_payload(
                intent="commercial_coverage", need_local_policy=False,
                need_commercial=True, suggested_task_ids=["benefit_package_match"],
            ),
            "vaccine_supply": self.valid_payload(
                intent="vaccine_supply", need_local_policy=False,
                need_supply=True, need_multi_source=False, suggested_task_ids=["vaccine_supply_query"],
            ),
            "followup_plan": self.valid_payload(
                intent="followup_plan", need_local_policy=False,
                need_multi_source=False, risk_level="low", suggested_task_ids=["followup_plan"],
            ),
            "vaccine_complex": self.valid_payload(
                intent="vaccine_complex", need_local_policy=False,
                need_multi_source=True, risk_level="medium", suggested_task_ids=[],
            ),
            "comprehensive_complex": self.valid_payload(
                intent="comprehensive_complex", suggested_task_ids=[],
            ),
        }
        for intent, payload in examples.items():
            with self.subTest(intent=intent):
                self.assertEqual(LLMRouteOutput.model_validate(payload).intent, intent)

    def test_invalid_intent_is_rejected(self):
        for intent in ["general_qa", "commercial_package", "urgent", "", None]:
            with self.subTest(intent=intent):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(self.valid_payload(intent=intent))

    def test_invalid_risk_level_is_rejected(self):
        for risk in ["urgent", "very_high", "LOW", "", None]:
            with self.subTest(risk=risk):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(self.valid_payload(risk_level=risk))

    def test_confidence_includes_zero_and_one(self):
        for confidence in [0.0, 1.0, 0.42]:
            with self.subTest(confidence=confidence):
                output = LLMRouteOutput.model_validate(self.valid_payload(confidence=confidence))
                self.assertEqual(output.confidence, confidence)

    def test_invalid_and_non_finite_confidence_is_rejected(self):
        for confidence in [-0.01, 1.01, math.nan, math.inf, -math.inf]:
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(self.valid_payload(confidence=confidence))

    def test_strict_scalar_types_are_enforced(self):
        for overrides in [
            {"confidence": "0.86"},
            {"need_local_policy": "true"},
            {"need_commercial": 0},
            {"need_supply": None},
            {"need_multi_source": "false"},
        ]:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(self.valid_payload(**overrides))

    def test_extra_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            LLMRouteOutput.model_validate(self.valid_payload(unexpected="value"))

    def test_rationale_must_be_present_bounded_and_not_blank(self):
        for rationale in ["", "   ", None, "x" * 301]:
            with self.subTest(rationale=rationale):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(self.valid_payload(rationale=rationale))
        output = LLMRouteOutput.model_validate(self.valid_payload(rationale="  简要依据。  "))
        self.assertEqual(output.rationale, "简要依据。")

    def test_suggested_task_list_constraints(self):
        with self.assertRaises(ValidationError):
            LLMRouteOutput.model_validate(self.valid_payload(
                suggested_task_ids=[f"task_{index}" for index in range(9)],
            ))
        with self.assertRaises(ValidationError):
            LLMRouteOutput.model_validate(self.valid_payload(suggested_task_ids=[123]))

    def test_semantic_contradictions_are_rejected(self):
        invalid = [
            self.valid_payload(need_local_policy=False),
            self.valid_payload(intent="commercial_coverage", need_local_policy=False),
            self.valid_payload(
                intent="vaccine_supply", need_local_policy=False,
                need_supply=False, need_multi_source=False,
            ),
            self.valid_payload(intent="medication_complex", need_local_policy=False, risk_level="medium"),
        ]
        for flag in ["need_local_policy", "need_commercial", "need_supply", "need_multi_source"]:
            payload = self.valid_payload(
                intent="standard_knowledge", need_local_policy=False, risk_level="low",
            )
            payload[flag] = True
            invalid.append(payload)
        invalid.append(self.valid_payload(
            intent="standard_knowledge", need_local_policy=False,
            need_multi_source=False, risk_level="high",
        ))
        for payload in invalid:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    LLMRouteOutput.model_validate(payload)

    def test_result_envelope_success_failure_and_truncation(self):
        output = LLMRouteOutput.model_validate(self.valid_payload())
        success = L2RouteResult.success(output, "model", "prompt-v1", self.pack, "hash", 1.0)
        self.assertEqual(success.status, "ok")
        self.assertIs(success.assessment, output)
        failure = L2RouteResult.failure("offline", "x" * 300, "model", "prompt-v1", self.pack, "hash", 1.0)
        self.assertEqual(failure.status, "error")
        self.assertIsNone(failure.assessment)
        self.assertEqual(len(failure.error_detail), 240)
        with self.assertRaises(FrozenInstanceError):
            failure.status = "ok"


class StubTests(L2TestCase):
    def test_injected_mapping_and_model_both_succeed(self):
        model = LLMRouteOutput.model_validate(self.valid_payload())
        for response in [self.valid_payload(), model]:
            with self.subTest(response_type=type(response).__name__):
                result = StubLLMClient(response).route("异地报销", {}, self.pack)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.assessment, model)

    def test_default_without_candidates_is_conservative(self):
        result = StubLLMClient().route("模糊问题", {}, self.pack)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.assessment.intent, "comprehensive_complex")
        self.assertEqual(result.assessment.confidence, 0.0)
        self.assertTrue(result.assessment.need_multi_source)

    def test_default_candidate_outputs_are_derived_not_keyword_routed(self):
        expected = {
            "vaccine_schedule": ("standard_knowledge", "low", ()),
            "med_safety_review": ("medication_complex", "high", ("medication",)),
            "cross_region_settle": ("localized_policy", "medium", ("policy",)),
            "benefit_package_match": ("commercial_coverage", "medium", ("commercial",)),
            "vaccine_supply_query": ("vaccine_supply", "medium", ("supply",)),
            "followup_plan": ("followup_plan", "low", ()),
        }
        for task_id, (intent, risk, workers) in expected.items():
            with self.subTest(task_id=task_id):
                result = StubLLMClient().route("任意文本", {}, self.pack, [task_id])
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.assessment.intent, intent)
                self.assertEqual(result.assessment.risk_level, risk)
                self.assertEqual(result.assessment.confidence, 0.0)
                self.assertEqual(result.assessment.suggested_task_ids, [task_id])
                self.assertEqual(result.assessment.need_local_policy, "policy" in workers)
                self.assertEqual(result.assessment.need_commercial, "commercial" in workers)
                self.assertEqual(result.assessment.need_supply, "supply" in workers)

    def test_default_multi_candidate_unions_flags_and_uses_highest_risk(self):
        result = StubLLMClient().route(
            "任意文本", {}, self.pack,
            ["med_safety_review", "benefit_package_match", "vaccine_supply_query"],
        )
        output = result.assessment
        self.assertEqual(output.intent, "comprehensive_complex")
        self.assertEqual(output.risk_level, "high")
        self.assertTrue(output.need_commercial)
        self.assertTrue(output.need_supply)
        self.assertTrue(output.need_multi_source)

    def test_stub_has_no_second_keyword_rule_set(self):
        first = StubLLMClient().route("报销备案肌酐剂量", {}, self.pack, ["vaccine_schedule"])
        second = StubLLMClient().route("普通文本", {}, self.pack, ["vaccine_schedule"])
        self.assertEqual(first.assessment, second.assessment)

    def test_error_injection_is_deterministic_and_fail_closed(self):
        for error in ["input_error", "scene_contract_error", "offline", "timeout", "parse_error", "output_schema_error", "configuration_error", "provider_error"]:
            with self.subTest(error=error):
                result = StubLLMClient(error=error).route("问题", {}, self.pack)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.error_type, error)
                self.assertIsNone(result.assessment)

    def test_invalid_injected_responses_return_output_schema_error(self):
        for response in [
            self.valid_payload(confidence=2),
            self.valid_payload(intent="general_qa"),
            self.valid_payload(extra="field"),
            "not-a-mapping",
            None.__class__,
        ]:
            with self.subTest(response=response):
                result = StubLLMClient(response).route("问题", {}, self.pack)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.error_type, "output_schema_error")

    def test_unregistered_suggested_task_returns_scene_contract_error(self):
        result = StubLLMClient(self.valid_payload(suggested_task_ids=["unknown"])).route(
            "问题", {}, self.pack,
        )
        self.assertEqual(result.error_type, "scene_contract_error")

    def test_unknown_candidate_and_duplicate_candidates(self):
        rejected = StubLLMClient().route("问题", {}, self.pack, ["unknown"])
        self.assertEqual(rejected.error_type, "scene_contract_error")
        result = StubLLMClient().route(
            "问题", {}, self.pack, ["vaccine_schedule", "vaccine_schedule"],
        )
        self.assertEqual(result.assessment.suggested_task_ids, ["vaccine_schedule"])

    def test_empty_text_is_rejected(self):
        for text in ["", "  ", None, 123]:
            with self.subTest(text=text):
                result = StubLLMClient().route(text, {}, self.pack)
                self.assertEqual(result.error_type, "input_error")

    def test_calls_record_metadata_without_raw_query_or_private_slots(self):
        stub = StubLLMClient()
        stub.route(
            "包含患者信息的原始问题",
            {"patient_id": "PRIVATE", "insured_place": "河北"},
            self.pack,
            ["cross_region_settle"],
        )
        call = stub.calls[0]
        self.assertNotIn("query", call)
        self.assertNotIn("patient_id", call["slot_keys"])
        self.assertEqual(call["slot_keys"], ["insured_place"])
        self.assertEqual(call["scene_version"], "0.5.0")


class SanitizationTests(L2TestCase):
    def test_allowlist_is_sorted_and_private_fields_are_removed(self):
        result = sanitize_slots_for_router({
            "patient_id": "P1",
            "phone": "123",
            "insured_place": " 河北 ",
            "insurance_type": "resident",
        })
        self.assertEqual(list(result), ["insurance_type", "insured_place"])
        self.assertEqual(result["insured_place"], "河北")

    def test_strings_lists_and_sets_are_bounded(self):
        result = sanitize_slots_for_router({
            "medication_name": [" 二甲双胍 "] + ["药"] * 20,
            "chronic_diseases": {"高血压", "糖尿病"},
        })
        self.assertEqual(len(result["medication_name"]), 8)
        self.assertEqual(result["medication_name"][0], "二甲双胍")
        self.assertEqual(len(result["chronic_diseases"]), 2)

    def test_non_finite_numbers_do_not_break_json_serialization(self):
        result = sanitize_slots_for_router({"age": math.nan, "egfr_unit": math.inf})
        self.assertEqual(result["age"], "nan")
        self.assertEqual(result["egfr_unit"], "inf")
        json.dumps(result)

    def test_none_empty_and_long_values(self):
        self.assertEqual(sanitize_slots_for_router(None), {})
        self.assertEqual(sanitize_slots_for_router({}), {})
        result = sanitize_slots_for_router({"insured_place": "x" * 200})
        self.assertEqual(len(result["insured_place"]), 160)


class ProductionClientTests(L2TestCase):
    def test_valid_json_output_and_prompt_payload(self):
        seen = {}

        def model(prompt):
            seen["payload"] = str(prompt)
            return json.dumps(self.valid_payload(), ensure_ascii=False)

        client = self.production_client(model, prompt_version="test-prompt-v1")
        result = client.route(
            "异地报销",
            {"patient_id": "PRIVATE", "insured_place": "河北"},
            self.pack,
            ["cross_region_settle"],
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.model_name, "offline-fake")
        self.assertEqual(result.prompt_version, "test-prompt-v1")
        self.assertNotIn("PRIVATE", seen["payload"])
        self.assertIn("insured_place", seen["payload"])
        self.assertIn("candidate_tasks", seen["payload"])
        self.assertIn("scene_version", seen["payload"])

    def test_invalid_json_and_markdown_are_parse_errors(self):
        for response in ["{bad json", "```json\n{}\n```", "", "not json"]:
            with self.subTest(response=response):
                result = self.production_client(lambda _: response).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, "parse_error")

    def test_non_object_json_is_output_schema_error(self):
        for response in [[], None, "text", 123, True]:
            with self.subTest(response=response):
                result = self.production_client(
                    lambda _, response=response: json.dumps(response),
                ).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, "output_schema_error")

    def test_schema_and_semantic_errors_are_distinguished_from_parse_error(self):
        for response in [
            self.valid_payload(confidence=2),
            self.valid_payload(intent="general_qa"),
            self.valid_payload(need_local_policy=False),
            self.valid_payload(extra="field"),
        ]:
            with self.subTest(response=response):
                result = self.production_client(
                    lambda _, response=response: json.dumps(response, ensure_ascii=False),
                ).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, "output_schema_error")

    def test_unregistered_suggested_task_is_scene_contract_error(self):
        result = self.production_client(
            lambda _: json.dumps(self.valid_payload(suggested_task_ids=["unknown"])),
        ).route("问题", {}, self.pack)
        self.assertEqual(result.error_type, "scene_contract_error")

    def test_exception_classification(self):
        class OutputParserException(Exception):
            pass

        cases = [
            (TimeoutError("secret"), "timeout"),
            (ConnectionError("secret"), "offline"),
            (ImportError("secret"), "configuration_error"),
            (RuntimeError("secret"), "provider_error"),
            (OutputParserException("secret"), "parse_error"),
        ]
        for exception, expected in cases:
            with self.subTest(expected=expected):
                def fail(_, exception=exception):
                    raise exception
                result = self.production_client(fail).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, expected)
                self.assertNotIn("secret", result.error_detail)

    def test_query_length_limit_does_not_call_model(self):
        calls = []

        def record(_):
            calls.append(1)
            return json.dumps(self.valid_payload())

        client = self.production_client(record, max_query_chars=3)
        allowed = client.route("三个字", {}, self.pack)
        self.assertEqual(allowed.status, "ok")
        self.assertEqual(calls, [1])
        calls.clear()
        rejected = client.route("四个字了", {}, self.pack)
        self.assertEqual(rejected.error_type, "input_error")
        self.assertEqual(calls, [])

    def test_empty_query_is_rejected(self):
        client = self.production_client(lambda _: "{}")
        for text in ["", " ", None, 123]:
            with self.subTest(text=text):
                result = client.route(text, {}, self.pack)
                self.assertEqual(result.error_type, "input_error")

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            LangChainLLMClient(None, "model")
        with self.assertRaises(ValueError):
            LangChainLLMClient(object(), "model")
        runnable = structured_runnable(lambda _: "{}")
        for kwargs in [
            {"model_name": ""},
            {"model_name": "model", "request_timeout_s": 0},
            {"model_name": "model", "max_query_chars": 0},
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LangChainLLMClient(runnable, **kwargs)

    def test_runnable_invocation_and_request_timeout_setting(self):
        class RecordingRunnable(RunnableSerializable):
            response: str
            captured_config: dict | None = None

            def invoke(self, input, config=None, **kwargs):
                self.captured_config = config
                return self.response

            def with_structured_output(self, schema):
                return self

        runnable = RecordingRunnable(response=json.dumps(self.valid_payload()))
        client = LangChainLLMClient(
            runnable, model_name="recording", request_timeout_s=5, require_approved_scene=False,
        )
        result = client.route("问题", {}, self.pack)
        self.assertEqual(result.status, "ok")
        self.assertEqual(client.request_timeout_s, 5)
        self.assertIsNotNone(runnable.captured_config)

    def test_duplicate_suggested_tasks_are_deduplicated(self):
        payload = self.valid_payload(
            suggested_task_ids=["cross_region_settle", "cross_region_settle"],
        )
        result = self.production_client(lambda _: json.dumps(payload)).route("问题", {}, self.pack)
        self.assertEqual(result.assessment.suggested_task_ids, ["cross_region_settle"])


class AdvancedContractTests(L2TestCase):
    @staticmethod
    def raw_scene():
        path = Path(__file__).parents[1] / "scene_packs" / "elderly_t2dm.yaml"
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_scene_allowed_intents_are_enforced(self):
        raw = self.raw_scene()
        raw["spec"]["l2_policy"]["allowed_intents"].remove("vaccine_complex")
        pack = ScenePack.model_validate(raw)
        response = self.valid_payload(
            intent="vaccine_complex", need_local_policy=False,
            need_multi_source=True, suggested_task_ids=[],
        )
        result = StubLLMClient(response).route("问题", {}, pack)
        self.assertEqual(result.error_type, "scene_contract_error")

    def test_registered_noncandidate_task_is_allowed(self):
        response = self.valid_payload(suggested_task_ids=["benefit_estimate"])
        result = StubLLMClient(response).route(
            "问题", {}, self.pack, ["cross_region_settle"],
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.assessment.suggested_task_ids, ["benefit_estimate"])

    def test_task_intent_worker_count_and_risk_cross_checks(self):
        invalid = [
            self.valid_payload(suggested_task_ids=["med_safety_review"]),
            self.valid_payload(
                intent="comprehensive_complex", suggested_task_ids=["benefit_package_match"],
                need_commercial=False,
            ),
            self.valid_payload(
                intent="comprehensive_complex",
                suggested_task_ids=["benefit_estimate", "cross_region_settle"],
                need_multi_source=False,
            ),
            self.valid_payload(
                intent="comprehensive_complex", suggested_task_ids=["med_safety_review"],
                risk_level="low", need_multi_source=False,
            ),
        ]
        for response in invalid:
            with self.subTest(response=response):
                result = StubLLMClient(response).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, "scene_contract_error")

    def test_result_envelope_rejects_invalid_state_combinations(self):
        output = LLMRouteOutput.model_validate(self.valid_payload())
        base = {
            "model_name": "m", "prompt_version": "p", "scene_id": "s",
            "scene_version": "1.0.0", "prompt_hash": "h", "duration_ms": 0.0,
        }
        for overrides in [
            {"status": "ok", "assessment": None},
            {"status": "ok", "assessment": output, "error_type": "offline"},
            {"status": "error", "assessment": output, "error_type": "offline"},
            {"status": "error", "assessment": None, "error_type": None},
            {"status": "error", "assessment": None, "error_type": "bad"},
            {"status": "bad", "assessment": output},
            {"status": "ok", "assessment": output, "duration_ms": -1},
        ]:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    L2RouteResult(**{**base, **overrides})

    def test_invalid_stub_error_type_and_long_query(self):
        with self.assertRaises(ValueError):
            StubLLMClient(error="JsonOutputParserError")
        result = StubLLMClient(max_query_chars=2).route("三个字", {}, self.pack)
        self.assertEqual(result.error_type, "input_error")

    def test_non_mapping_slots_return_input_error(self):
        for slots in ["patient_id=P1", 123, ["insured_place"]]:
            with self.subTest(slots=slots):
                result = StubLLMClient().route("问题", slots, self.pack)
                self.assertEqual(result.error_type, "input_error")

    def test_set_serialization_is_deterministic(self):
        slots = {"chronic_diseases": {"c", "a", "b"}}
        first = sanitize_slots_for_router(slots, self.pack)
        second = sanitize_slots_for_router(slots, self.pack)
        self.assertEqual(first, second)
        self.assertEqual(first["chronic_diseases"], ["a", "b", "c"])

    def test_nested_and_custom_objects_cannot_leak_private_values(self):
        class PrivateObject:
            def __str__(self):
                return "PRIVATE_SECRET"

        result = sanitize_slots_for_router({
            "insured_place": {"patient_id": "PRIVATE_SECRET"},
            "medication_name": PrivateObject(),
        }, self.pack)
        self.assertNotIn("PRIVATE_SECRET", str(result))
        self.assertEqual(result["insured_place"], "[mapping omitted]")
        self.assertEqual(result["medication_name"], "[PrivateObject omitted]")

    def test_duplicate_json_keys_and_nonfinite_constants_are_parse_errors(self):
        responses = [
            '{"intent":"standard_knowledge","intent":"localized_policy"}',
            json.dumps(self.valid_payload()).replace('"confidence": 0.86', '"confidence": NaN'),
        ]
        for response in responses:
            with self.subTest(response=response):
                result = self.production_client(lambda _: response).route("问题", {}, self.pack)
                self.assertEqual(result.error_type, "parse_error")

    def test_model_output_length_limit(self):
        response = json.dumps(self.valid_payload()) + (" " * 8001)
        result = self.production_client(lambda _: response).route("问题", {}, self.pack)
        self.assertEqual(result.error_type, "output_schema_error")

    def test_draft_scene_is_rejected_by_default_production_gate(self):
        calls = []

        def model(_):
            calls.append(1)
            return json.dumps(self.valid_payload())

        client = LangChainLLMClient(structured_runnable(model), model_name="fake")
        result = client.route("问题", {}, self.pack)
        self.assertEqual(result.error_type, "configuration_error")
        self.assertEqual(calls, [])

    def test_approved_scene_passes_production_gate(self):
        raw = self.raw_scene()
        raw["metadata"]["status"] = "active"
        raw["metadata"]["medical_review"].update({
            "status": "approved", "reviewer_id": "REVIEWER-1",
            "approval_id": "APPROVAL-1", "approved_at": "2026-12-08T10:00:00+08:00",
            "source_snapshot": "medical-sources-v1",
        })
        raw["spec"]["policy_registry"]["snapshot_id"] = "policy-v1"
        raw["spec"]["policy_registry"]["snapshot_checksum"] = "sha256:test"
        pack = ScenePack.model_validate(raw)
        client = self.production_client(
            lambda _: json.dumps(self.valid_payload()), require_approved_scene=True,
        )
        result = client.route("问题", {}, pack)
        self.assertEqual(result.status, "ok")

    def test_scene_l2_policy_rejects_uncovered_task_intent(self):
        raw = self.raw_scene()
        raw["spec"]["l2_policy"]["allowed_intents"].remove("localized_policy")
        with self.assertRaises(ValidationError):
            ScenePack.model_validate(raw)

    def test_model_identity_and_temperature_are_checked_when_exposed(self):
        class ConfigurableRunnable(RunnableSerializable):
            response: str
            model_name: str = "actual-model"
            temperature: float = 0.0

            def invoke(self, input, config=None, **kwargs):
                return self.response

            def with_structured_output(self, schema):
                return self

        response = json.dumps(self.valid_payload())
        with self.assertRaises(ValueError):
            LangChainLLMClient(
                ConfigurableRunnable(response=response), model_name="reported-model",
                require_approved_scene=False,
            )
        with self.assertRaises(ValueError):
            LangChainLLMClient(
                ConfigurableRunnable(response=response, temperature=0.7),
                model_name="actual-model", require_approved_scene=False,
            )

    def test_result_contains_scene_prompt_and_timing_audit(self):
        result = StubLLMClient(self.valid_payload()).route("问题", {}, self.pack)
        self.assertEqual(result.scene_id, "elderly-t2dm")
        self.assertEqual(result.scene_version, "0.5.0")
        self.assertEqual(len(result.prompt_hash), 16)
        self.assertGreaterEqual(result.duration_ms, 0)

    def test_wrapped_network_error_is_classified_from_cause(self):
        def fail(_):
            try:
                raise ConnectionError("secret")
            except ConnectionError as exc:
                raise RuntimeError("wrapper") from exc

        result = self.production_client(fail).route("问题", {}, self.pack)
        self.assertEqual(result.error_type, "offline")


    def test_error_stage_distinguishes_input_scene_output_and_provider(self):
        cases = [
            (StubLLMClient(max_query_chars=2), ["三个字"], "input_error", "input"),
            (StubLLMClient(), ["问题", "unknown"], "scene_contract_error", "scene_validation"),
        ]
        for client, args, error_type, stage in cases:
            with self.subTest(error_type=error_type):
                if error_type == "input_error":
                    result = client.route(args[0], {}, self.pack)
                else:
                    result = client.route(args[0], {}, self.pack, [args[1]])
                self.assertEqual(result.error_type, error_type)
                self.assertEqual(result.error_stage, stage)

        output = StubLLMClient({}).route("问题", {}, self.pack)
        self.assertEqual(output.error_type, "output_schema_error")
        self.assertEqual(output.error_stage, "model_output")
        offline = StubLLMClient(error="offline").route("问题", {}, self.pack)
        self.assertEqual(offline.error_stage, "provider")
        self.assertEqual(offline.invocation_mode, "stub")

    def test_envelope_rejects_mismatched_stage_and_cancellation(self):
        base = {
            "status": "error", "assessment": None, "model_name": "m",
            "prompt_version": "p", "scene_id": "s", "scene_version": "1.0.0",
            "prompt_hash": "h", "duration_ms": 0.0, "error_type": "offline",
        }
        with self.assertRaises(ValueError):
            L2RouteResult(**base, error_stage="input")
        with self.assertRaises(ValueError):
            L2RouteResult(
                **base, error_stage="provider", cancellation_scope="local_coroutine",
            )

    def test_sync_timeout_metadata_does_not_claim_cancellation(self):
        def fail(_):
            raise TimeoutError("provider timeout")

        result = self.production_client(fail).route("问题", {}, self.pack)
        self.assertEqual(result.error_type, "timeout")
        self.assertEqual(result.error_stage, "timeout")
        self.assertEqual(result.invocation_mode, "sync")
        self.assertEqual(result.timeout_semantics, "runnable_config")
        self.assertEqual(result.cancellation_scope, "none")


class AsyncProductionTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")
        cls.payload = L2TestCase.valid_payload()

    async def test_async_success(self):
        async def quick(_):
            return json.dumps(self.payload)

        client = LangChainLLMClient(
            structured_runnable(quick), model_name="fake", require_approved_scene=False,
        )
        result = await client.aroute("问题", {}, self.pack)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.invocation_mode, "async")
        self.assertEqual(result.timeout_semantics, "asyncio_wait_for")
        self.assertEqual(result.cancellation_scope, "none")

    async def test_async_wait_for_enforces_timeout(self):
        async def slow(_):
            await asyncio.sleep(0.2)
            return json.dumps(self.payload)

        client = LangChainLLMClient(
            structured_runnable(slow), model_name="fake", request_timeout_s=0.01,
            require_approved_scene=False,
        )
        result = await client.aroute("问题", {}, self.pack)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error_type, "timeout")
        self.assertEqual(result.error_stage, "timeout")
        self.assertEqual(result.invocation_mode, "async")
        self.assertEqual(result.timeout_semantics, "asyncio_wait_for")
        self.assertEqual(result.cancellation_scope, "local_coroutine")
        self.assertGreaterEqual(result.duration_ms, 5)

    async def test_stub_async_contract(self):
        result = await StubLLMClient(self.payload).aroute("问题", {}, self.pack)
        self.assertEqual(result.status, "ok")


class GoldenDataContractTests(L2TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        path = Path(__file__).with_name("golden_routes.yaml")
        cls.cases = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]

    def test_every_elderly_l2_stub_response_matches_unified_schema(self):
        cases = [
            case for case in self.cases
            if case["scene_id"] == self.pack.metadata.name and case.get("l2_stub")
        ]
        self.assertGreaterEqual(len(cases), 5)
        for case in cases:
            with self.subTest(case_id=case["id"]):
                result = StubLLMClient(case["l2_stub"]).route(case["query"], {}, self.pack)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.assessment.intent, case["l2_stub"]["intent"])

    def test_every_elderly_l2_error_uses_unified_error_type(self):
        cases = [
            case for case in self.cases
            if case["scene_id"] == self.pack.metadata.name and case.get("l2_error")
        ]
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case_id=case["id"]):
                result = StubLLMClient(error=case["l2_error"]).route(case["query"], {}, self.pack)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.error_type, case["l2_error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
