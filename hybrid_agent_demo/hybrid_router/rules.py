#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""L1 规则层：确定性、可解释、无模型调用。

输入必须是通过 scene_pack.py 校验的 ScenePack。急症由上游共享安全层处理，
本模块只负责普通任务路由、任务并集、Worker 计划和补槽，不执行工具或 HITL。
"""

import json
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .scene_pack import ReviewerRole, RiskLevel, RouteMode, RouteRule, ScenePack, Task, WorkerName


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    task_id: str
    group: str
    description: str
    matched_terms: Tuple[str, ...]


@dataclass(frozen=True)
class CandidateMatch:
    task_id: str
    hit_count: int
    matched_terms: Tuple[str, ...]


@dataclass(frozen=True)
class ClarificationRequest:
    slot: str
    task_ids: Tuple[str, ...]
    reason: str
    allowed_values: Tuple[str, ...] = ()
    alternative_groups: Tuple[Tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class RuleResult:
    forced_route: Optional[RouteMode]
    intent: Optional[str]
    task_ids: Tuple[str, ...]
    matched_rules: Tuple[RuleHit, ...]
    candidate_matches: Tuple[CandidateMatch, ...]
    required_workers: Tuple[WorkerName, ...]
    missing_slots: Tuple[str, ...]
    clarify: Tuple[ClarificationRequest, ...]
    risk_level: Optional[RiskLevel]
    high_risk: bool
    hitl_required: bool
    conditional_review_triggers: Tuple[str, ...]
    reviewer_roles: Tuple[ReviewerRole, ...]
    upgrade_terms: Tuple[str, ...]
    scene_id: str
    scene_version: str
    route_reason: str

    @property
    def matched_rule_ids(self) -> Tuple[str, ...]:
        return tuple(hit.rule_id for hit in self.matched_rules)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RuleEngine:
    def __init__(self, pack: ScenePack):
        self.pack = pack
        self.tasks = pack.spec.tasks
        self.tasks_by_id = {task.id: task for task in self.tasks}
        self.slots_by_name = {slot.name: slot for slot in pack.spec.slots}
        self._task_order = {task.id: index for index, task in enumerate(self.tasks)}
        self._slot_order = {slot.name: index for index, slot in enumerate(pack.spec.slots)}

    @staticmethod
    def _normalize(text: str) -> str:
        """统一全半角、大小写和空白，保留原始关键词用于审计展示。"""

        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    @classmethod
    def _hit(cls, normalized_text: str, words: Sequence[str]) -> Tuple[str, ...]:
        hits: List[str] = []
        seen = set()
        for word in words:
            if not word:
                continue
            normalized_word = cls._normalize(word)
            if normalized_word and normalized_word in normalized_text and word not in seen:
                hits.append(word)
                seen.add(word)
        return tuple(hits)

    @classmethod
    def _match_rule(cls, normalized_text: str, rule: RouteRule) -> Optional[Tuple[str, ...]]:
        matched = cls._hit(normalized_text, rule.any_of)
        if not matched:
            return None
        if cls._hit(normalized_text, rule.none_of):
            return None
        return matched

    @staticmethod
    def is_missing(value: Any) -> bool:
        """False、0 和 no 是已知值；None、unknown 和空容器才是缺槽。"""

        return (
            value is None
            or value == "unknown"
            or (isinstance(value, str) and not value.strip())
            or (isinstance(value, (list, tuple, set, dict)) and not value)
        )

    def _candidate_matches(self, normalized_text: str) -> Tuple[CandidateMatch, ...]:
        matches = []
        for task in self.tasks:
            terms = self._hit(normalized_text, task.candidate_keywords)
            if terms:
                matches.append(CandidateMatch(task.id, len(terms), terms))
        return tuple(matches)

    def _select_candidate_tasks(self, candidates: Tuple[CandidateMatch, ...]) -> Tuple[str, ...]:
        if not candidates:
            return ()
        max_hits = max(candidate.hit_count for candidate in candidates)
        # 同分任务全部保留，避免 YAML 顺序或风险加分暗中决定任务归属。
        selected = [candidate.task_id for candidate in candidates if candidate.hit_count == max_hits]
        return tuple(sorted(selected, key=self._task_order.__getitem__))

    def _ordered_tasks(self, task_ids: Sequence[str]) -> Tuple[Task, ...]:
        unique_ids = set(task_ids)
        return tuple(task for task in self.tasks if task.id in unique_ids)

    def _resolve_route(
        self,
        deliberate_hits: Tuple[RuleHit, ...],
        hybrid_hits: Tuple[RuleHit, ...],
        reactive_hits: Tuple[RuleHit, ...],
        selected_tasks: Tuple[Task, ...],
        upgrade_terms: Tuple[str, ...],
    ) -> Optional[RouteMode]:
        if deliberate_hits or upgrade_terms:
            return "deliberative"
        if hybrid_hits:
            return "hybrid_followup"
        if reactive_hits:
            return "reactive"
        if not selected_tasks:
            return None
        routes = {task.route for task in selected_tasks}
        if "deliberative" in routes or any(task.risk == "high" for task in selected_tasks):
            return "deliberative"
        if "hybrid_followup" in routes:
            return "hybrid_followup"
        return "reactive"

    def _resolve_intent(
        self,
        selected_tasks: Tuple[Task, ...],
        risk_level: Optional[RiskLevel],
        upgrade_terms: Tuple[str, ...],
    ) -> Optional[str]:
        if not selected_tasks:
            return None
        if risk_level == "high":
            return "medication_complex"
        if len(selected_tasks) == 1:
            task = selected_tasks[0]
            if task.id == "vaccine_schedule" and upgrade_terms:
                return "vaccine_complex"
            return task.intent
        intents = {task.intent for task in selected_tasks}
        return intents.pop() if len(intents) == 1 else "comprehensive_complex"

    def _normalize_slots(
        self,
        values: Mapping[str, Any],
        selected_tasks: Tuple[Task, ...],
        as_of_date: Optional[str],
    ) -> Dict[str, Any]:
        relevant_slots = {name for task in selected_tasks for name in task.required_slots}
        for task in selected_tasks:
            for conditional in task.conditional_slots:
                for group in conditional.any_complete_group:
                    relevant_slots.update(group)

        if as_of_date is not None:
            date.fromisoformat(as_of_date)
        runtime_date = as_of_date or datetime.now().astimezone().date().isoformat()
        normalized = dict(values)
        for name in relevant_slots:
            slot = self.slots_by_name[name]
            value = normalized.get(name)
            if self.is_missing(value) and slot.default is not None:
                value = runtime_date if slot.default == "runtime.as_of_date" else slot.default
            if slot.type == "tri_state" and isinstance(value, bool):
                value = "yes" if value else "no"
            if isinstance(value, str):
                value = slot.value_map.get(value.strip(), value.strip())
            normalized[name] = value
        return normalized

    def _build_clarifications(
        self,
        selected_tasks: Tuple[Task, ...],
        values: Mapping[str, Any],
        context_flags: Mapping[str, bool],
    ) -> Tuple[Tuple[str, ...], Tuple[ClarificationRequest, ...]]:
        missing_tasks: Dict[str, set] = {}
        alternatives: Dict[str, Tuple[Tuple[str, ...], ...]] = {}

        for task in selected_tasks:
            for name in task.required_slots:
                if self.is_missing(values.get(name)):
                    missing_tasks.setdefault(name, set()).add(task.id)

            for conditional in task.conditional_slots:
                if not context_flags.get(conditional.when_context_flag, False):
                    continue
                groups = conditional.any_complete_group
                if any(all(not self.is_missing(values.get(name)) for name in group) for group in groups):
                    continue
                # 优先补齐已经提供信息最多的一组；同分时按场景包声明顺序选择。
                preferred = max(groups, key=lambda group: sum(not self.is_missing(values.get(name)) for name in group))
                for name in preferred:
                    if self.is_missing(values.get(name)):
                        missing_tasks.setdefault(name, set()).add(task.id)
                        alternatives[name] = groups

        ordered_slots = tuple(sorted(missing_tasks, key=self._slot_order.__getitem__))
        requests = []
        for name in ordered_slots:
            slot = self.slots_by_name[name]
            task_ids = tuple(sorted(missing_tasks[name], key=self._task_order.__getitem__))
            groups = alternatives.get(name, ())
            reason = "任务必需槽位缺失或未知"
            if groups:
                reason = "需满足任一完整条件组；当前优先补齐已提供信息较多的一组"
            requests.append(ClarificationRequest(
                slot=name,
                task_ids=task_ids,
                reason=reason,
                allowed_values=slot.values or (),
                alternative_groups=groups,
            ))
        return ordered_slots, tuple(requests)

    def evaluate(
        self,
        text: str,
        slots: Optional[Mapping[str, Any]] = None,
        *,
        context_flags: Optional[Mapping[str, bool]] = None,
        as_of_date: Optional[str] = None,
    ) -> RuleResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text 必须是非空字符串")

        normalized_text = self._normalize(text)
        route_rules = self.pack.spec.route_rules
        group_rules = (
            ("force_deliberative", route_rules.force_deliberative),
            ("force_hybrid_followup", route_rules.force_hybrid_followup),
            ("force_reactive", route_rules.force_reactive),
        )
        hits_by_group: Dict[str, Tuple[RuleHit, ...]] = {}
        for group_name, rules in group_rules:
            hits = []
            for rule in rules:
                terms = self._match_rule(normalized_text, rule)
                if terms:
                    hits.append(RuleHit(rule.id, rule.task_id, group_name, rule.desc, terms))
            hits_by_group[group_name] = tuple(hits)

        deliberate_hits = hits_by_group["force_deliberative"]
        hybrid_hits = hits_by_group["force_hybrid_followup"]
        reactive_hits = hits_by_group["force_reactive"]
        all_hits = deliberate_hits + hybrid_hits + reactive_hits
        candidates = self._candidate_matches(normalized_text)

        explicit_task_ids = tuple(dict.fromkeys(hit.task_id for hit in all_hits))
        selected_ids = explicit_task_ids or self._select_candidate_tasks(candidates)
        selected_tasks = self._ordered_tasks(selected_ids)

        upgrade_terms_by_task = {
            task.id: self._hit(normalized_text, task.force_upgrade_any_of)
            for task in selected_tasks
        }
        upgrade_terms = tuple(dict.fromkeys(
            term for task in selected_tasks for term in upgrade_terms_by_task[task.id]
        ))
        route = self._resolve_route(
            deliberate_hits, hybrid_hits, reactive_hits, selected_tasks, upgrade_terms,
        )

        risk_rank = {"low": 0, "medium": 1, "high": 2}
        effective_risks = []
        for task in selected_tasks:
            risk = task.risk
            if upgrade_terms_by_task[task.id] and risk == "low":
                risk = "medium"
            effective_risks.append(risk)
        risk_level = max(effective_risks, key=risk_rank.__getitem__) if effective_risks else None

        workers = list(dict.fromkeys(worker for task in selected_tasks for worker in task.workers))
        if route == "deliberative" and upgrade_terms and not workers:
            # 兼容当前通用医疗安全 Worker；未来可由独立疫苗安全 Worker 替代。
            workers.append("medication")

        roles = {task.reviewer_role for task in selected_tasks if task.reviewer_role}
        if upgrade_terms:
            roles.add("medical_doctor")
        role_order = {"medical_doctor": 0, "medical_insurance_specialist": 1, "insurance_specialist": 2}
        reviewer_roles = tuple(sorted(roles, key=role_order.__getitem__))

        normalized_slots = self._normalize_slots(slots or {}, selected_tasks, as_of_date)
        missing_slots, clarifications = self._build_clarifications(
            selected_tasks, normalized_slots, context_flags or {},
        )
        intent = self._resolve_intent(selected_tasks, risk_level, upgrade_terms)
        hitl_required = bool(upgrade_terms) or any(
            task.hitl == "required" for task in selected_tasks
        )

        if all_hits:
            basis = "命中规则 " + ",".join(self._ordered_rule_ids(all_hits))
        elif candidates:
            basis = "未命中强制规则，采用候选任务最高命中数及同分并集"
        else:
            basis = "未命中L1规则或候选任务，交由L2评估"
        if upgrade_terms:
            basis += "；任务级风险词触发强制升级 " + ",".join(upgrade_terms)
        route_reason = f"{basis}；最终L1路由为 {route or 'None'}"

        return RuleResult(
            forced_route=route,
            intent=intent,
            task_ids=tuple(task.id for task in selected_tasks),
            matched_rules=all_hits,
            candidate_matches=candidates,
            required_workers=tuple(workers),
            missing_slots=missing_slots,
            clarify=clarifications,
            risk_level=risk_level,
            high_risk=risk_level == "high",
            hitl_required=hitl_required,
            conditional_review_triggers=tuple(dict.fromkeys(
                trigger for task in selected_tasks for trigger in task.confirm_before
            )),
            reviewer_roles=reviewer_roles,
            upgrade_terms=upgrade_terms,
            scene_id=self.pack.metadata.name,
            scene_version=self.pack.metadata.version,
            route_reason=route_reason,
        )

    def clarifications_for(
        self,
        task_ids: Sequence[str],
        slots: Optional[Mapping[str, Any]] = None,
        *,
        context_flags: Optional[Mapping[str, bool]] = None,
        as_of_date: Optional[str] = None,
    ) -> Tuple[Tuple[str, ...], Tuple[ClarificationRequest, ...]]:
        """为L1/L2合成后的任务并集重新计算缺槽，避免L2新增任务绕过澄清。"""

        selected_tasks = self._ordered_tasks(task_ids)
        normalized_slots = self._normalize_slots(slots or {}, selected_tasks, as_of_date)
        return self._build_clarifications(selected_tasks, normalized_slots, context_flags or {})

    def _ordered_rule_ids(self, hits: Sequence[RuleHit]) -> List[str]:
        # 规则本身按路由优先级及 YAML 声明顺序输出，不按描述排序。
        return [hit.rule_id for hit in hits]


if __name__ == "__main__":
    from .scene_pack import load_scene_pack_by_name

    engine = RuleEngine(load_scene_pack_by_name("elderly_t2dm"))
    result = engine.evaluate(
        "乙肝疫苗第几针什么时候打？请介绍国家免疫程序。",
        as_of_date="2026-12-07",
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
