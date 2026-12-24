#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Scene Pack 安全加载、Schema 校验和生产审核门控，不依赖 LLM。"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Self, Tuple, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_SCENE_PACK_ROOT = Path(__file__).resolve().parents[1] / "scene_packs"
MAX_SCENE_PACK_BYTES = 1024 * 1024

RouteMode = Literal["reactive", "deliberative", "hybrid_followup"]
TaskIntent = Literal[
    "standard_knowledge",
    "medication_complex",
    "localized_policy",
    "commercial_coverage",
    "vaccine_supply",
    "followup_plan",
    "vaccine_complex",
    "comprehensive_complex",
]
RiskLevel = Literal["low", "medium", "high"]
WorkerName = Literal["policy", "commercial", "supply", "medication"]
ReviewerRole = Literal["medical_doctor", "medical_insurance_specialist", "insurance_specialist"]


class ScenePackError(ValueError):
    """Scene Pack 加载或校验错误。"""


class ScenePackSecurityError(ScenePackError):
    """路径、文件类型或文件大小不符合安全约束。"""


class ScenePackValidationError(ScenePackError):
    """YAML、Schema 或跨字段约束校验失败。"""


class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class MedicalReview(SchemaModel):
    status: Literal["pending", "approved", "rejected"]
    reviewer_id: Optional[str] = None
    reviewer_role: Literal["medical_reviewer"]
    approval_id: Optional[str] = None
    approved_at: Optional[str] = None
    source_snapshot: Optional[str] = None

    @field_validator("approved_at")
    @classmethod
    def validate_approved_at(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("approved_at 必须是 ISO 8601 时间") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("approved_at 必须包含时区")
        return value


class Metadata(SchemaModel):
    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    version: str
    locale: Literal["zh-CN"]
    schema_version: int = Field(ge=1)
    min_router_version: str
    status: Literal["draft", "active", "deprecated"]
    medical_review: MedicalReview

    @field_validator("version", "min_router_version")
    @classmethod
    def validate_semver(cls, value: str) -> str:
        if not re.fullmatch(r"\d+\.\d+\.\d+", value):
            raise ValueError("必须使用 major.minor.patch 语义化版本")
        return value


class Region(SchemaModel):
    code: str
    level: Literal["province", "city", "pooling_area"]
    name: str


class Jurisdictions(SchemaModel):
    applies_to: Tuple[str, ...]
    regions: Tuple[Region, ...] = Field(min_length=1)


class OutOfScope(SchemaModel):
    general_knowledge: Literal["allow"]
    localized_policy: Literal["require_official_verification"]
    benefit_estimate: Literal["unavailable"]
    direct_settlement_promise: Literal["forbid"]


class Scope(SchemaModel):
    age_min: int = Field(ge=0, le=120)
    conditions: Tuple[str, ...]
    jurisdictions: Jurisdictions
    out_of_scope: OutOfScope


class SharedSafety(SchemaModel):
    emergency_policy: str
    domain_rules: str
    scene_can_disable_emergency: Literal[False]
    scene_can_disable_hitl: Literal[False]
    enforced_domain_rules: Tuple[str, ...]


class Slot(SchemaModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: Literal["jurisdiction", "enum", "tri_state", "string_list", "string", "date", "number", "integer"]
    from_context: Optional[str] = None
    values: Optional[Tuple[str, ...]] = None
    value_map: Dict[str, str] = {}
    allow_unknown: Optional[bool] = None
    default: Any = None
    description: Optional[str] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    @model_validator(mode="after")
    def validate_slot(self) -> Self:
        if self.type in ("enum", "tri_state") and not self.values:
            raise ValueError(f"{self.name}: enum/tri_state 必须声明 values")
        if self.type == "tri_state" and set(self.values or ()) != {"yes", "no", "unknown"}:
            raise ValueError(f"{self.name}: tri_state 仅允许 yes/no/unknown")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"{self.name}: minimum 不能大于 maximum")
        return self


class ConditionalSlot(SchemaModel):
    when_context_flag: str
    any_complete_group: Tuple[Tuple[str, ...], ...] = Field(min_length=1)


class EvidenceFreshnessPolicy(SchemaModel):
    evidence_type: Literal["dynamic"] = "dynamic"
    freshness_ttl_seconds: Optional[int] = Field(default=None, gt=0)
    refresh_interval_seconds: Optional[int] = Field(default=None, gt=0)
    refresh_on_date_change: bool = False
    required_timestamps: Tuple[Literal["checked_at", "data_as_of", "item_updated_at"], ...] = ("checked_at",)
    stale_action: Literal["refresh"] = "refresh"

    @model_validator(mode="after")
    def validate_checked_at_required(self) -> Self:
        if "checked_at" not in self.required_timestamps:
            raise ValueError("动态证据必须要求checked_at")
        return self


class Task(SchemaModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str
    route: RouteMode
    intent: TaskIntent
    risk: RiskLevel
    candidate_keywords: Tuple[str, ...]
    required_slots: Tuple[str, ...]
    conditional_slots: Tuple[ConditionalSlot, ...] = ()
    workers: Tuple[WorkerName, ...]
    tools: Tuple[str, ...]
    hitl: Literal["required", "conditional", "not_required"]
    reviewer_role: Optional[ReviewerRole] = None
    confirm_before: Tuple[str, ...] = ()
    only_when: Tuple[str, ...] = ()
    force_upgrade_any_of: Tuple[str, ...] = ()
    mandatory_validation: Optional[str] = None
    calculation_policy: Optional[str] = None
    clinical_review_only_when: Optional[str] = None
    deterministic_guards: Dict[str, str] = {}
    output_policy: Optional[str] = None
    stale_action: Optional[str] = None
    freshness: Optional[EvidenceFreshnessPolicy] = None


class RouteRule(SchemaModel):
    id: str = Field(pattern=r"^R-[A-Z0-9-]+$")
    task_id: str
    desc: str
    any_of: Tuple[str, ...] = Field(min_length=1)
    none_of: Tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_keyword_sets(self) -> Self:
        overlap = set(self.any_of) & set(self.none_of)
        if overlap:
            raise ValueError(f"{self.id}: any_of/none_of 存在重复关键词 {sorted(overlap)}")
        return self


class Clarification(SchemaModel):
    strategy: Literal["derive_from_task_slots"]
    unknown_is_missing: Literal[True]
    apply_after_task_selection: Literal[True]


class L2Policy(SchemaModel):
    allowed_intents: Tuple[TaskIntent, ...] = Field(min_length=1)
    input_allowlist: Tuple[str, ...] = Field(min_length=1)
    max_output_chars: int = Field(ge=1000, le=20000)

    @model_validator(mode="after")
    def validate_l2_policy(self) -> Self:
        if len(set(self.allowed_intents)) != len(self.allowed_intents):
            raise ValueError("l2_policy.allowed_intents 不得重复")
        if "comprehensive_complex" not in self.allowed_intents:
            raise ValueError("l2_policy 必须允许 comprehensive_complex 作为保守兜底")
        if len(set(self.input_allowlist)) != len(self.input_allowlist):
            raise ValueError("l2_policy.input_allowlist 不得重复")
        return self


class RouteRules(SchemaModel):
    selection_precedence: Tuple[str, ...]
    on_rule_conflict: Literal["deliberative"]
    multi_task_strategy: Literal["union"]
    worker_resolution: Literal["union"]
    low_confidence_threshold: float = Field(ge=0, le=1)
    low_confidence_action: Literal["deliberative"]
    l2_may_downgrade_l1: Literal[False]
    unknown_scene_action: Literal["fail_closed"]
    clarification: Clarification
    force_deliberative: Tuple[RouteRule, ...]
    force_hybrid_followup: Tuple[RouteRule, ...]
    force_reactive: Tuple[RouteRule, ...]

    @model_validator(mode="after")
    def validate_precedence(self) -> Self:
        required_order = ["emergency", "force_deliberative", "force_hybrid_followup", "force_reactive", "l2_router"]
        if list(self.selection_precedence) != required_order:
            raise ValueError(f"selection_precedence 必须固定为 {required_order}")
        return self


class PolicyRegistry(SchemaModel):
    snapshot_dir: str
    snapshot_id: Optional[str] = None
    snapshot_checksum: Optional[str] = None
    verification_stale_after_days: int = Field(gt=0)
    stale_action: Literal["require_reverification"]
    effective_date_rule: Literal["service_date"]
    conflict_rule: Literal["exact_effective_scope_match"]
    unresolved_conflict: Literal["require_official_verification"]
    jurisdiction_levels: Tuple[Literal["province", "city", "pooling_area"], ...]
    match_dimensions: Tuple[str, ...]
    required_policy_fields: Tuple[str, ...]
    require_https_source: Literal[True]

    @field_validator("snapshot_dir")
    @classmethod
    def validate_snapshot_path(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("snapshot_dir 必须是场景目录内的相对路径，且不得包含 ..")
        return value


class HITL(SchemaModel):
    state_machine: Tuple[Literal["draft", "pending_review", "approved", "edited", "rejected"], ...]
    confirm_before: Tuple[str, ...]
    reviewer_roles: Tuple[ReviewerRole, ...]
    override_forbidden_by: Tuple[Literal["scene_pack", "l2_router", "user_prompt"], ...]
    required_audit_fields: Tuple[str, ...]

    @model_validator(mode="after")
    def validate_hitl(self) -> Self:
        if list(self.state_machine) != ["draft", "pending_review", "approved", "edited", "rejected"]:
            raise ValueError("HITL 状态机顺序不符合约定")
        if set(self.override_forbidden_by) != {"scene_pack", "l2_router", "user_prompt"}:
            raise ValueError("HITL 必须禁止场景包、L2和用户提示覆盖")
        return self


class Guardrails(SchemaModel):
    forbid: Tuple[str, ...]
    disclaimer_key: str
    disclaimer_is_not_validator: Literal[True]


class Audit(SchemaModel):
    required_fields: Tuple[str, ...]


class SceneSpec(SchemaModel):
    scope: Scope
    shared_safety: SharedSafety
    slots: Tuple[Slot, ...]
    tasks: Tuple[Task, ...] = Field(min_length=1)
    route_rules: RouteRules
    l2_policy: L2Policy
    policy_registry: PolicyRegistry
    hitl: HITL
    guardrails: Guardrails
    audit: Audit

    @model_validator(mode="after")
    def validate_cross_references(self) -> Self:
        slot_names = [slot.name for slot in self.slots]
        task_ids = [task.id for task in self.tasks]
        if len(slot_names) != len(set(slot_names)):
            raise ValueError("slots 存在重复 name")
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("tasks 存在重复 id")
        task_intents = {task.intent for task in self.tasks}
        if not task_intents <= set(self.l2_policy.allowed_intents):
            raise ValueError("l2_policy.allowed_intents 未覆盖全部任务意图")
        if not set(self.scope.jurisdictions.applies_to) <= set(task_ids):
            raise ValueError("jurisdictions.applies_to 引用了不存在的任务")

        tasks_by_id = {task.id: task for task in self.tasks}
        for task in self.tasks:
            missing = set(task.required_slots) - set(slot_names)
            if missing:
                raise ValueError(f"{task.id}: required_slots 未定义 {sorted(missing)}")
            for conditional in task.conditional_slots:
                for group in conditional.any_complete_group:
                    missing = set(group) - set(slot_names)
                    if missing:
                        raise ValueError(f"{task.id}: conditional_slots 未定义 {sorted(missing)}")
            if task.hitl == "required" and not task.reviewer_role:
                raise ValueError(f"{task.id}: required HITL 必须指定 reviewer_role")
            if task.risk == "high" and (task.hitl != "required" or task.reviewer_role != "medical_doctor"):
                raise ValueError(f"{task.id}: 高风险任务必须由 medical_doctor 审核")

        med_task = tasks_by_id.get("med_safety_review")
        if med_task and "medication" not in med_task.workers:
            raise ValueError("med_safety_review 必须调用 medication Worker")

        cross_task = tasks_by_id.get("cross_region_settle")
        if cross_task:
            required = {"insured_place", "treatment_place", "chronic_disease", "chronic_id_done", "filing_done"}
            if not required <= set(cross_task.required_slots):
                raise ValueError("cross_region_settle 缺少地区、病种、认定或备案槽位")
            guards = set(cross_task.deterministic_guards.values())
            if not {"DISEASE_NOT_IN_WHITELIST", "PREREQUISITES_NOT_MET"} <= guards:
                raise ValueError("cross_region_settle 缺少确定性结算拦截代码")

        commercial = tasks_by_id.get("benefit_package_match")
        if commercial:
            if commercial.workers != ("commercial",):
                raise ValueError("商保任务只能使用 commercial Worker")
            if {"policy_registry", "benefit_calculator"} & set(commercial.tools):
                raise ValueError("商保任务不得复用基本医保政策库或待遇计算器")
            if "insurance_type" in commercial.required_slots:
                raise ValueError("商保权益不得使用基本医保险种代替产品条款")
            if commercial.reviewer_role != "insurance_specialist":
                raise ValueError("商保权益必须由 insurance_specialist 审核")

        reactive_vaccine = tasks_by_id.get("vaccine_schedule")
        if reactive_vaccine and reactive_vaccine.route == "reactive":
            if reactive_vaccine.hitl != "not_required" or not reactive_vaccine.force_upgrade_any_of:
                raise ValueError("Reactive 疫苗通识必须允许风险升级，且不得绝对禁止 HITL")

        followup = tasks_by_id.get("followup_plan")
        if followup and followup.mandatory_validation != "deliberative_consistency_and_safety":
            raise ValueError("随访计划必须经过 Deliberative 一致性与安全校验")

        rules = (
            self.route_rules.force_deliberative
            + self.route_rules.force_hybrid_followup
            + self.route_rules.force_reactive
        )
        rule_ids = [rule.id for rule in rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("route_rules 存在重复规则 ID")
        for rule in rules:
            if rule.task_id not in tasks_by_id:
                raise ValueError(f"{rule.id}: 引用了不存在的任务 {rule.task_id}")
            expected_mode = {
                "force_deliberative": "deliberative",
                "force_hybrid_followup": "hybrid_followup",
                "force_reactive": "reactive",
            }
            # 根据规则所在元组校验目标任务路由，防止配置声明与任务定义漂移。
            for group_name, group in (
                ("force_deliberative", self.route_rules.force_deliberative),
                ("force_hybrid_followup", self.route_rules.force_hybrid_followup),
                ("force_reactive", self.route_rules.force_reactive),
            ):
                if rule in group and tasks_by_id[rule.task_id].route != expected_mode[group_name]:
                    raise ValueError(f"{rule.id}: 目标任务的 route 与规则组不一致")

        required_domains = {
            "cross_province_policy_split", "cross_province_chronic_whitelist",
            "recognition_and_filing_prerequisites", "commercial_health_management_boundary",
        }
        if not required_domains <= set(self.shared_safety.enforced_domain_rules):
            raise ValueError("shared_safety 缺少四条强制领域规则")

        required_policy_fields = {
            "id", "jurisdiction_level", "insured_place", "insurance_type", "disease",
            "effective_from", "effective_to", "deductible", "reimbursement_ratio", "annual_limit",
            "prerequisites", "source_url", "verified_at", "confidence_level",
        }
        if not required_policy_fields <= set(self.policy_registry.required_policy_fields):
            raise ValueError("policy_registry 缺少标准 Policy 字段")

        required_guards = {
            "auto_prescription", "dose_change_final_decision", "direct_settlement_without_prerequisites",
            "direct_settlement_for_non_whitelist_disease", "treatment_catalog_from_insured_place",
            "treatment_benefit_from_treatment_place", "commercial_package_as_medical_substitute",
            "unsupported_reimbursement_amount", "unsupported_policy_percentage", "unsupported_or_stale_supply_claim",
        }
        if not required_guards <= set(self.guardrails.forbid):
            raise ValueError("guardrails 缺少强制禁止项")
        return self


class ScenePack(SchemaModel):
    apiVersion: Literal["agent/v1"]
    kind: Literal["ScenePack"]
    metadata: Metadata
    spec: SceneSpec

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")

    def require_production_approved(self) -> "ScenePack":
        """生产使用前显式检查审核状态及政策快照完整性。"""

        review = self.metadata.medical_review
        if self.metadata.status != "active" or review.status != "approved" or not review.approved_at:
            raise ScenePackValidationError("生产使用要求 metadata.status=active 且医学审核已批准并注明带时区时间")
        if not review.reviewer_id or not review.approval_id:
            raise ScenePackValidationError("生产使用要求 reviewer_id 和 approval_id 可追溯")
        if not review.source_snapshot:
            raise ScenePackValidationError("生产使用要求记录医学审核来源快照")
        registry = self.spec.policy_registry
        if not registry.snapshot_id or not registry.snapshot_checksum:
            raise ScenePackValidationError("生产使用要求政策快照 snapshot_id 和 snapshot_checksum")
        return self


def _resolve_scene_path(path: Union[str, Path], allowed_root: Union[str, Path]) -> Path:
    root = Path(allowed_root).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ScenePackSecurityError("Scene Pack 路径越出允许的目录")
    if resolved.suffix.lower() not in (".yaml", ".yml"):
        raise ScenePackSecurityError("仅允许加载 .yaml/.yml 文件")
    if not resolved.is_file():
        raise ScenePackSecurityError(f"Scene Pack 不存在或不是文件: {resolved}")
    if resolved.stat().st_size > MAX_SCENE_PACK_BYTES:
        raise ScenePackSecurityError(f"Scene Pack 超过 {MAX_SCENE_PACK_BYTES} 字节限制")
    return resolved


def load_scene_pack(
    path: Union[str, Path],
    *,
    allowed_root: Union[str, Path] = DEFAULT_SCENE_PACK_ROOT,
    expected_name: Optional[str] = None,
    expected_version: Optional[str] = None,
    require_approved: bool = False,
) -> ScenePack:
    """从授权目录加载 Scene Pack；默认允许草稿，生产需 require_approved=True。"""

    resolved = _resolve_scene_path(path, allowed_root)
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ScenePackValidationError(f"YAML 读取或解析失败: {exc}") from exc
    if not isinstance(raw, dict):
        raise ScenePackValidationError("Scene Pack 顶层必须是 YAML 对象")
    try:
        pack = ScenePack.model_validate(raw)
    except ValidationError as exc:
        raise ScenePackValidationError(f"Scene Pack Schema 校验失败: {exc}") from exc

    if expected_name is not None and pack.metadata.name != expected_name:
        raise ScenePackValidationError(f"场景名称不匹配: 期望 {expected_name}，实际 {pack.metadata.name}")
    if expected_version is not None and pack.metadata.version != expected_version:
        raise ScenePackValidationError(f"场景版本不匹配: 期望 {expected_version}，实际 {pack.metadata.version}")
    if require_approved:
        pack.require_production_approved()
    return pack


def load_scene_pack_by_name(
    name: str,
    *,
    allowed_root: Union[str, Path] = DEFAULT_SCENE_PACK_ROOT,
    require_approved: bool = False,
) -> ScenePack:
    """按文件名加载，例如 elderly_t2dm；名称不允许包含路径分隔符。"""

    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ScenePackSecurityError("场景文件名仅允许小写字母、数字和下划线")
    return load_scene_pack(
        f"{name}.yaml",
        allowed_root=allowed_root,
        require_approved=require_approved,
    )


if __name__ == "__main__":
    scene_name = sys.argv[1] if len(sys.argv) > 1 else "elderly_t2dm"
    scene = load_scene_pack_by_name(scene_name)
    print(json.dumps({
        "name": scene.metadata.name,
        "version": scene.metadata.version,
        "status": scene.metadata.status,
        "tasks": len(scene.spec.tasks),
        "slots": len(scene.spec.slots),
        "validation": "passed",
    }, ensure_ascii=False, indent=2))
