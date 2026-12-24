#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""L1+L2两级路由合成。

安全下限：L1 Deliberative不可降级；L1 Reactive/Hybrid允许被L2升级。
L2错误保守进入Deliberative；配置错误阻断执行。Router不执行工具或医学回答。
"""

import math
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .llm_router import LLMClient, LLMRouteOutput, L2RouteResult
from .models import ExecutionPolicy, RouteDecision, RouterConfig
from .rules import RuleEngine, RuleResult
from .scene_pack import RiskLevel, ScenePack, TaskIntent


RISK_RANK = {"low": 0, "medium": 1, "high": 2}
WORKER_ORDER = ("medication", "policy", "commercial", "supply")
ROLE_ORDER = {"medical_doctor": 0, "medical_insurance_specialist": 1, "insurance_specialist": 2}
COMPLEX_INTENTS = {
    "medication_complex", "localized_policy", "commercial_coverage",
    "vaccine_supply", "vaccine_complex", "comprehensive_complex",
}


class HybridRouter:
    def __init__(
        self,
        pack: ScenePack,
        llm: LLMClient,
        rules: Optional[RuleEngine] = None,
        config: Optional[Any] = None,
    ):
        self.pack = pack
        self.llm = llm
        self.rules = rules or RuleEngine(pack)
        if (
            self.rules.pack.metadata.name != pack.metadata.name
            or self.rules.pack.metadata.version != pack.metadata.version
        ):
            raise ValueError("RuleEngine与Router的Scene Pack版本不一致")
        if not hasattr(llm, "route") or not hasattr(llm, "aroute"):
            raise ValueError("llm必须同时实现route和aroute")
        if config is None:
            self.config = RouterConfig()
        elif isinstance(config, RouterConfig):
            self.config = config
        elif isinstance(config, Mapping):
            self.config = RouterConfig(**config)
        else:
            raise ValueError("config必须是RouterConfig、Mapping或None")
        self.tasks_by_id = {task.id: task for task in pack.spec.tasks}

    def _evaluate_l1(
        self,
        text: str,
        slots: Optional[Mapping[str, Any]],
        context_flags: Optional[Mapping[str, Any]],
        as_of_date: Optional[str],
    ) -> RuleResult:
        if self.config.require_approved_scene:
            self.pack.require_production_approved()
        return self.rules.evaluate(
            text,
            slots or {},
            context_flags=context_flags or {},
            as_of_date=as_of_date,
        )

    @staticmethod
    def _validate_elapsed(elapsed_ms: float) -> float:
        if not isinstance(elapsed_ms, (int, float)) or not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("elapsed_ms必须为非负有限数值")
        return float(elapsed_ms)

    def _l2_task_ids(self, output: LLMRouteOutput) -> Tuple[str, ...]:
        if output.suggested_task_ids:
            requested = set(output.suggested_task_ids)
            return tuple(task.id for task in self.pack.spec.tasks if task.id in requested)
        intents = set()
        if output.intent in COMPLEX_INTENTS or output.intent == "followup_plan":
            intents.add(output.intent)
        if output.need_local_policy:
            intents.add("localized_policy")
        if output.need_commercial:
            intents.add("commercial_coverage")
        if output.need_supply:
            intents.add("vaccine_supply")
        if output.risk_level == "high":
            intents.add("medication_complex")
        if "vaccine_complex" in intents:
            intents.add("standard_knowledge")
        return tuple(task.id for task in self.pack.spec.tasks if task.intent in intents)

    def _compose(
        self,
        l1: RuleResult,
        l2: L2RouteResult,
        elapsed_ms: float,
        slots: Mapping[str, Any],
        context_flags: Mapping[str, Any],
        as_of_date: Optional[str],
    ) -> RouteDecision:
        reasons = []
        upgrades = []
        route = l1.forced_route
        upgrade_from = None
        escalated = False
        output = l2.assessment if l2.status == "ok" else None
        low_confidence = bool(
            output is not None
            and output.confidence < self.config.low_confidence_threshold
        )

        if l1.matched_rule_ids:
            reasons.append("L1命中:" + ",".join(l1.matched_rule_ids))
        else:
            reasons.append("L1未命中强制规则")

        if output is None:
            intent = l1.intent or "comprehensive_complex"
            l2_task_ids = ()
            reasons.append(f"L2错误保守升级:{l2.error_type}")
            if route != "deliberative":
                if route is not None:
                    escalated = True
                    upgrade_from = upgrade_from or route
                route = "deliberative"
                upgrades.append("l2_error")
        else:
            l2_task_ids = self._l2_task_ids(output)
            reasons.append(f"L2:{output.rationale}")
            l2_complex = (
                output.intent in COMPLEX_INTENTS
                or output.need_local_policy
                or output.need_commercial
                or output.need_supply
                or output.need_multi_source
                or output.risk_level == "high"
            )
            if route is None:
                if output.intent == "followup_plan":
                    route = "hybrid_followup"
                elif output.intent == "standard_knowledge" and not l2_complex:
                    route = "reactive"
                else:
                    route = "deliberative"
            elif route == "reactive" and output.intent == "followup_plan":
                upgrade_from = upgrade_from or route
                route = "hybrid_followup"
                escalated = True
                upgrades.append("l2_followup")

            if route != "deliberative" and l2_complex:
                upgrade_from = upgrade_from or route
                route = "deliberative"
                escalated = True
                upgrades.append("l2_complexity")
                reasons.append("L2复杂意图/多源/高风险触发升级")

            if low_confidence:
                reasons.append(f"低置信信号:{output.confidence:.2f}")
                if route != "deliberative":
                    upgrade_from = upgrade_from or route
                    route = "deliberative"
                    escalated = True
                    upgrades.append("low_confidence")

        task_id_set = set(l1.task_ids) | set(l2_task_ids)
        selected_tasks = tuple(task for task in self.pack.spec.tasks if task.id in task_id_set)
        task_ids = tuple(task.id for task in selected_tasks)

        intent_candidates = {task.intent for task in selected_tasks}
        if output is not None and output.intent != "standard_knowledge":
            intent_candidates.add(output.intent)
        elif l1.intent:
            intent_candidates.add(l1.intent)
        if not intent_candidates and output is not None:
            intent_candidates.add(output.intent)
        if "comprehensive_complex" in intent_candidates or len(intent_candidates) > 1:
            intent = "comprehensive_complex"
        elif intent_candidates:
            intent = next(iter(intent_candidates))
        else:
            intent = l1.intent or "comprehensive_complex"

        risks = [task.risk for task in selected_tasks]
        if l1.risk_level:
            risks.append(l1.risk_level)
        if output is not None:
            risks.append(output.risk_level)
        risk_level = max(risks, key=lambda item: RISK_RANK[item], default="medium")
        if risk_level == "high":
            intent = "medication_complex"

        workers = {worker for task in selected_tasks for worker in task.workers}
        generic_medical_fallback = (
            route == "deliberative"
            and not workers
            and intent not in ("standard_knowledge", "followup_plan")
        )
        if generic_medical_fallback:
            workers.add("medication")
            reasons.append("复杂任务无专用Worker映射，使用通用医疗安全Worker")

        reviewer_roles = set(l1.reviewer_roles)
        reviewer_roles.update(
            task.reviewer_role for task in selected_tasks if task.reviewer_role
        )
        if risk_level == "high" or generic_medical_fallback:
            reviewer_roles.add("medical_doctor")

        conditional_triggers = set(l1.conditional_review_triggers)
        conditional_triggers.update(
            trigger for task in selected_tasks for trigger in task.confirm_before
        )
        hitl_required = (
            l1.hitl_required
            or risk_level == "high"
            or generic_medical_fallback
            or any(task.hitl == "required" for task in selected_tasks)
        )
        mandatory_roles = {
            task.reviewer_role for task in selected_tasks
            if task.hitl == "required" and task.reviewer_role
        }
        if risk_level == "high" or generic_medical_fallback:
            mandatory_roles.add("medical_doctor")
        conditional_role_map: Dict[str, set] = {}
        for task in selected_tasks:
            if not task.reviewer_role:
                continue
            for trigger in task.confirm_before:
                conditional_role_map.setdefault(trigger, set()).add(task.reviewer_role)

        if task_ids:
            missing_tuple, clarifications = self.rules.clarifications_for(
                task_ids,
                slots,
                context_flags=context_flags,
                as_of_date=as_of_date,
            )
            missing_slots = list(missing_tuple)
        else:
            missing_slots = list(l1.missing_slots)
            clarifications = l1.clarify
        if missing_slots:
            if route != "deliberative":
                upgrade_from = upgrade_from or route
                escalated = True
                upgrades.append("missing_slots")
            route = "deliberative"
            reasons.append("缺槽澄清:" + ",".join(missing_slots))

        next_action = "clarify" if missing_slots else "execute"
        if l2.error_type in {"input_error", "scene_contract_error", "configuration_error"}:
            next_action = "blocked"
            reasons.append(f"输入或场景配置错误，阻断执行:{l2.error_type}")

        degraded = (
            route == "deliberative"
            and next_action == "execute"
            and elapsed_ms > self.config.deliberative_budget_ms
        )
        if degraded:
            reasons.append("超出Deliberative预算，仅允许证据与缺口部分输出")
            upgrades.append("budget_degraded")

        if l2.status == "error":
            if l1.forced_route == "deliberative":
                confidence, confidence_source = 1.0, "deterministic_l1_with_l2_error"
            else:
                confidence, confidence_source = 0.0, "l2_error"
        elif l1.forced_route and route == l1.forced_route:
            confidence, confidence_source = 1.0, "deterministic_l1"
        else:
            confidence = output.confidence
            confidence_source = "l2_low_confidence" if low_confidence else "l2"

        remaining = max(0, int(self.config.deliberative_budget_ms - elapsed_ms))
        execution_policy = ExecutionPolicy(
            remaining_budget_ms=remaining,
            allow_partial=degraded,
            partial_output_scope="evidence_and_gaps_only" if degraded else None,
            compliance_required=True,
            hitl_required=hitl_required,
            deadline_ms=int(time.time() * 1000) + remaining,
        )
        ordered_workers = tuple(worker for worker in WORKER_ORDER if worker in workers)
        ordered_roles = tuple(
            role for role in sorted(reviewer_roles, key=lambda item: ROLE_ORDER[item])
        )
        ordered_mandatory_roles = tuple(role for role in ordered_roles if role in mandatory_roles)
        ordered_conditional_roles = {
            trigger: tuple(role for role in ordered_roles if role in roles)
            for trigger, roles in sorted(conditional_role_map.items())
        }
        evidence_freshness = {}
        for task in selected_tasks:
            if task.freshness is None:
                continue
            evidence_freshness[task.id] = {
                **task.freshness.model_dump(),
                "workers": list(task.workers),
            }
        audit = {
            "scene": {"id": self.pack.metadata.name, "version": self.pack.metadata.version},
            "l1": l1.to_dict(),
            "l2": {
                "status": l2.status,
                "assessment": output.model_dump(mode="json") if output else None,
                "error_type": l2.error_type,
                "error_stage": l2.error_stage,
                "invocation_mode": l2.invocation_mode,
                "timeout_semantics": l2.timeout_semantics,
                "cancellation_scope": l2.cancellation_scope,
                "model_name": l2.model_name,
                "prompt_version": l2.prompt_version,
                "prompt_hash": l2.prompt_hash,
                "duration_ms": l2.duration_ms,
            },
            "composition": {
                "initial_route": l1.forced_route,
                "final_route": route,
                "selected_task_ids": list(task_ids),
                "l2_task_ids": list(l2_task_ids),
                "upgrades": upgrades,
                "low_confidence": low_confidence,
                "low_confidence_threshold": self.config.low_confidence_threshold,
                "elapsed_ms": elapsed_ms,
            },
            "config": self.config.to_dict(),
        }
        return RouteDecision(
            route=route,
            task_ids=task_ids,
            intent=intent,
            risk_level=risk_level,
            confidence=confidence,
            confidence_source=confidence_source,
            required_workers=ordered_workers,
            reviewer_roles=ordered_roles,
            hitl_required=hitl_required,
            conditional_review_triggers=tuple(sorted(conditional_triggers)),
            next_action=next_action,
            missing_slots=tuple(missing_slots),
            clarifications=clarifications,
            escalated=escalated,
            upgrade_from=upgrade_from,
            reasons=tuple(reasons),
            degraded=degraded,
            execution_policy=execution_policy,
            scene_id=self.pack.metadata.name,
            scene_version=self.pack.metadata.version,
            audit=audit,
            mandatory_reviewer_roles=ordered_mandatory_roles,
            conditional_reviewer_roles=ordered_conditional_roles,
            evidence_freshness=evidence_freshness,
        )

    def route(
        self,
        text: str,
        slots: Optional[Mapping[str, Any]] = None,
        elapsed_ms: float = 0,
        context_flags: Optional[Mapping[str, Any]] = None,
        as_of_date: Optional[str] = None,
    ) -> RouteDecision:
        elapsed_ms = self._validate_elapsed(elapsed_ms)
        l1 = self._evaluate_l1(text, slots, context_flags, as_of_date)
        l2 = self.llm.route(text, slots, self.pack, l1.task_ids)
        return self._compose(
            l1, l2, elapsed_ms + l2.duration_ms, slots or {}, context_flags or {}, as_of_date,
        )

    async def aroute(
        self,
        text: str,
        slots: Optional[Mapping[str, Any]] = None,
        elapsed_ms: float = 0,
        context_flags: Optional[Mapping[str, Any]] = None,
        as_of_date: Optional[str] = None,
    ) -> RouteDecision:
        elapsed_ms = self._validate_elapsed(elapsed_ms)
        l1 = self._evaluate_l1(text, slots, context_flags, as_of_date)
        l2 = await self.llm.aroute(text, slots, self.pack, l1.task_ids)
        return self._compose(
            l1, l2, elapsed_ms + l2.duration_ms, slots or {}, context_flags or {}, as_of_date,
        )


if __name__ == "__main__":
    import json
    from .llm_router import StubLLMClient
    from .scene_pack import load_scene_pack_by_name

    pack = load_scene_pack_by_name("elderly_t2dm")
    router = HybridRouter(pack, StubLLMClient())
    decision = router.route("河北参保在北京门诊慢特病就医，高血压未认定且未备案，能直接结算吗？")
    print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
