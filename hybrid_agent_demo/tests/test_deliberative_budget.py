#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Deliberative Worker预算、线程隔离与降级审核的离线测试。"""

import asyncio
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from langgraph.types import Command

from hybrid_router.deliberative_graph import DeliberativeHandlers, create_deliberative_subgraph
from hybrid_router.graph import create_router_entry_graph
from hybrid_router.graph_contract import create_initial_graph_state
from hybrid_router.llm_router import StubLLMClient
from hybrid_router.models import RouterConfig
from hybrid_router.router import HybridRouter
from hybrid_router.scene_pack import load_scene_pack_by_name


class FixedDurationStub(StubLLMClient):
    def __init__(self, duration_ms):
        super().__init__()
        self.duration_ms = duration_ms

    def route(self, *args, **kwargs):
        return replace(super().route(*args, **kwargs), duration_ms=self.duration_ms)


class DeliberativeBudgetTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = load_scene_pack_by_name("elderly_t2dm")

    @staticmethod
    def graph_state(case_id, deadline_ms, workers=("policy",)):
        state = create_initial_graph_state(
            case_id=case_id,
            scene_id="elderly-t2dm",
            user_query="Worker预算单元测试",
            created_at="2026-12-15T10:00:00+08:00",
            as_of_date="2026-12-15",
        )
        state["route_decision"] = {
            "route": "deliberative",
            "degraded": False,
            "required_workers": list(workers),
            "missing_slots": [],
            "hitl_required": False,
            "conditional_review_triggers": [],
            "execution_policy": {
                "remaining_budget_ms": 100,
                "allow_partial": False,
                "partial_output_scope": None,
                "deadline_ms": deadline_ms,
            },
            "audit": {},
        }
        return state

    @staticmethod
    def high_risk_slots():
        return {"medication_name": "二甲双胍"}

    async def test_sync_handlers_run_off_event_loop_thread_and_follow_normal_path(self):
        main_thread = threading.get_ident()
        threads = []
        calls = {"resolve": 0, "synthesize": 0, "compliance": 0}

        def worker(payload):
            threads.append(threading.get_ident())
            return {"evidence_items": [{
                "worker": "policy", "status": "ok", "source": {}, "data": {},
            }]}

        def resolve(payload):
            threads.append(threading.get_ident())
            calls["resolve"] += 1
            return {"conflict_report": {"status": "clear"}}

        def synthesize(payload):
            threads.append(threading.get_ident())
            calls["synthesize"] += 1
            return {"draft_response": "正常完整合成"}

        def compliance(payload):
            threads.append(threading.get_ident())
            calls["compliance"] += 1
            return {"compliance_report": {"passed": True}}

        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=worker,
            resolve_conflicts=resolve,
            synthesize=synthesize,
            compliance=compliance,
        ))
        result = await graph.ainvoke(self.graph_state(
            "CASE-BUDGET-NORMAL", int(time.time() * 1000) + 5000,
        ))

        self.assertEqual(result["final_response"], "正常完整合成")
        self.assertEqual(calls, {"resolve": 1, "synthesize": 1, "compliance": 1})
        self.assertEqual(len(threads), 4)
        self.assertTrue(all(thread != main_thread for thread in threads))
        self.assertFalse(result["route_decision"]["degraded"])

    async def test_pre_exhausted_deadline_skips_worker_but_runs_compliance(self):
        calls = {"worker": 0, "resolve": 0, "synthesize": 0, "compliance": 0}

        def count(name, result=None):
            def handler(payload):
                calls[name] += 1
                return result or {}
            return handler

        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=count("worker"),
            resolve_conflicts=count("resolve"),
            synthesize=count("synthesize", {"draft_response": "不应生成"}),
            compliance=count("compliance", {"compliance_report": {"passed": True}}),
        ))
        result = await graph.ainvoke(self.graph_state(
            "CASE-BUDGET-PRE-EXHAUSTED", int(time.time() * 1000) - 1,
        ))

        self.assertEqual(calls, {"worker": 0, "resolve": 0, "synthesize": 0, "compliance": 1})
        self.assertEqual(result["evidence_items"], [])
        self.assertIn("预算已耗尽", result["final_response"])
        budget = result["route_decision"]["audit"]["graph"]["worker_budget"]
        self.assertEqual(budget["degraded_reason"], "deadline_exceeded")

    async def test_async_worker_timeout_degrades_and_skips_resolve_and_synthesis(self):
        never = asyncio.Event()
        cancelled = asyncio.Event()
        calls = {"resolve": 0, "synthesize": 0, "compliance": 0}

        async def slow_worker(payload):
            try:
                await never.wait()
            finally:
                cancelled.set()

        def forbidden(name):
            def handler(payload):
                calls[name] += 1
                return {}
            return handler

        def compliance(payload):
            calls["compliance"] += 1
            return {"compliance_report": {"passed": True}}

        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=slow_worker,
            resolve_conflicts=forbidden("resolve"),
            synthesize=forbidden("synthesize"),
            compliance=compliance,
        ))
        with patch(
            "hybrid_router.deliberative_graph._remaining_budget_ms",
            side_effect=[5000, 20, -1],
        ):
            result = await graph.ainvoke(self.graph_state(
                "CASE-BUDGET-ASYNC-TIMEOUT", int(time.time() * 1000) + 5000,
            ))

        self.assertTrue(cancelled.is_set())
        self.assertEqual(calls, {"resolve": 0, "synthesize": 0, "compliance": 1})
        evidence = result["evidence_items"][0]
        self.assertEqual(evidence["status"], "timeout")
        self.assertEqual(evidence["source"]["provider"], "deliberative_budget")
        self.assertIn("未完成Worker：policy", result["final_response"])
        decision = result["route_decision"]
        self.assertTrue(decision["degraded"])
        self.assertEqual(decision["execution_policy"]["remaining_budget_ms"], 0)
        self.assertEqual(decision["execution_policy"]["partial_output_scope"], "evidence_and_gaps_only")
        budget = decision["audit"]["graph"]["worker_budget"]
        self.assertEqual(budget["degraded_reason"], "worker_timeout")
        self.assertEqual(budget["cancellation_scope"], "local_wait_only")

    async def test_sync_worker_timeout_only_cancels_local_wait(self):
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocking_worker(payload):
            started.set()
            try:
                release.wait(timeout=5)
                return {"evidence_items": []}
            finally:
                finished.set()

        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=blocking_worker,
            resolve_conflicts=lambda payload: {},
            synthesize=lambda payload: {"draft_response": "不应生成"},
            compliance=lambda payload: {"compliance_report": {"passed": True}},
        ))
        try:
            with patch(
                "hybrid_router.deliberative_graph._remaining_budget_ms",
                side_effect=[5000, 20, -1],
            ):
                result = await graph.ainvoke(self.graph_state(
                    "CASE-BUDGET-SYNC-TIMEOUT", int(time.time() * 1000) + 5000,
                ))
            self.assertTrue(started.wait(timeout=1))
            self.assertFalse(finished.is_set())
            self.assertEqual(
                result["evidence_items"][0]["source"]["provider"], "deliberative_budget",
            )
            self.assertNotEqual(result["final_response"], "不应生成")
        finally:
            release.set()
        self.assertTrue(finished.wait(timeout=1))

    async def test_external_worker_timeout_is_not_graph_budget_degradation(self):
        calls = {"resolve": 0, "synthesize": 0}
        graph = create_deliberative_subgraph(DeliberativeHandlers(
            worker=lambda payload: {"evidence_items": [{
                "worker": "policy", "status": "timeout",
                "source": {"provider": "external_policy_api"}, "data": {},
            }]},
            resolve_conflicts=lambda payload: (
                calls.__setitem__("resolve", calls["resolve"] + 1)
                or {"conflict_report": {"status": "clear_with_limitations"}}
            ),
            synthesize=lambda payload: (
                calls.__setitem__("synthesize", calls["synthesize"] + 1)
                or {"draft_response": "基于外部超时限制的合成"}
            ),
            compliance=lambda payload: {"compliance_report": {"passed": True}},
        ))
        result = await graph.ainvoke(self.graph_state(
            "CASE-BUDGET-EXTERNAL-TIMEOUT", int(time.time() * 1000) + 5000,
        ))

        self.assertEqual(calls, {"resolve": 1, "synthesize": 1})
        self.assertEqual(result["final_response"], "基于外部超时限制的合成")
        self.assertFalse(result["route_decision"]["degraded"])

    async def test_router_deadline_accounts_for_caller_and_l2_elapsed_time(self):
        router = HybridRouter(
            self.pack,
            FixedDurationStub(duration_ms=30),
            config=RouterConfig(deliberative_budget_ms=100),
        )
        with patch("hybrid_router.router.time.time", return_value=1000.0):
            sync_decision = router.route(
                "二甲双胍还能用吗",
                self.high_risk_slots(),
                elapsed_ms=10,
                context_flags={"renal_risk_relevant": False},
                as_of_date="2026-12-15",
            )
            async_decision = await router.aroute(
                "二甲双胍还能用吗",
                self.high_risk_slots(),
                elapsed_ms=10,
                context_flags={"renal_risk_relevant": False},
                as_of_date="2026-12-15",
            )

        for decision in (sync_decision, async_decision):
            with self.subTest(confidence_source=decision.confidence_source):
                self.assertFalse(decision.degraded)
                self.assertEqual(decision.execution_policy.remaining_budget_ms, 60)
                self.assertEqual(decision.execution_policy.deadline_ms, 1_000_060)

    async def test_router_worker_timeout_still_requires_hitl(self):
        never = asyncio.Event()
        cancelled = asyncio.Event()
        calls = {"resolve": 0, "synthesize": 0, "compliance": 0}

        async def slow_worker(payload):
            self.assertIsNotNone(payload["route_decision"]["execution_policy"]["deadline_ms"])
            try:
                await never.wait()
            finally:
                cancelled.set()

        def forbidden(name):
            def handler(payload):
                calls[name] += 1
                return {}
            return handler

        def compliance(payload):
            calls["compliance"] += 1
            return {"compliance_report": {"passed": True}}

        stub = StubLLMClient({
            "intent": "medication_complex",
            "need_local_policy": False,
            "need_commercial": False,
            "need_supply": False,
            "need_multi_source": True,
            "risk_level": "high",
            "confidence": 0.92,
            "rationale": "高风险Worker预算单元测试",
            "suggested_task_ids": ["med_safety_review"],
        })
        graph = create_router_entry_graph(
            HybridRouter(self.pack, stub, config=RouterConfig(deliberative_budget_ms=500)),
            deliberative_graph=create_deliberative_subgraph(DeliberativeHandlers(
                worker=slow_worker,
                resolve_conflicts=forbidden("resolve"),
                synthesize=forbidden("synthesize"),
                compliance=compliance,
            )),
        )
        state = create_initial_graph_state(
            case_id="CASE-BUDGET-HITL",
            scene_id="elderly-t2dm",
            user_query="二甲双胍还能用吗",
            created_at="2026-12-15T10:00:00+08:00",
            as_of_date="2026-12-15",
            slots=self.high_risk_slots(),
            context_flags={"renal_risk_relevant": False},
        )
        config = {"configurable": {"thread_id": state["case_id"]}}
        with patch(
            "hybrid_router.deliberative_graph._remaining_budget_ms",
            side_effect=[5000, 20, -1],
        ):
            pending = await graph.ainvoke(state, config=config)

        review = pending["__interrupt__"][0].value
        self.assertEqual(review["action"], "hitl_review_required")
        self.assertIn("处理预算已耗尽", review["draft_response"])
        self.assertEqual(calls, {"resolve": 0, "synthesize": 0, "compliance": 1})
        self.assertTrue(cancelled.is_set())

        resumed = await graph.ainvoke(Command(resume={
            "decision": "approve",
            "reviewer_id": "doctor-1",
            "reviewer_role": "medical_doctor",
        }), config=config)
        self.assertTrue(resumed["route_decision"]["degraded"])
        self.assertEqual(resumed["review_status"], "approved")
        self.assertEqual(resumed["current_phase"], "completed")


if __name__ == "__main__":
    unittest.main()
