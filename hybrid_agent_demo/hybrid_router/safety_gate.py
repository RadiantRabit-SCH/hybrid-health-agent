#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""共享急症分诊与Scene人群范围门控；不包含医学任务路由规则。"""

import re
from typing import Any, Dict, Mapping, Optional

from .scene_pack import ScenePack


EMERGENCY_KEYWORDS = (
    "胸痛", "严重呼吸困难", "无法呼吸", "意识不清", "突然昏迷",
    "口角歪斜", "突然言语不清", "单侧肢体无力", "严重过敏",
    "喉头水肿", "大量呕血", "持续抽搐",
)
MINOR_MARKERS = ("新生儿", "早产儿", "婴儿", "宝宝", "幼儿", "儿童", "学龄前", "小学生")


def triage_emergency(query: str) -> list:
    """返回确定性急症命中项；急症优先于Scene和L1/L2。"""

    return [keyword for keyword in EMERGENCY_KEYWORDS if keyword in query]


def emergency_response_text() -> str:
    return (
        "你描述的内容可能涉及需要紧急处理的情况。请立即拨打120或前往最近的急诊，"
        "不要仅依赖线上问答观察或自行调药。若身边有人，请让其陪同并协助联系急救；"
        "如为疑似卒中，请记录最后正常时间，并携带正在使用的药物清单供急救人员参考。\n\n"
        "本提示不能替代急救人员或医生评估。"
    )


def _numeric_age(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        age = float(value)
    except (TypeError, ValueError):
        return None
    return age if 0 <= age <= 120 else None


def scene_scope_violation(
    query: str,
    pack: ScenePack,
    *,
    slots: Optional[Mapping[str, Any]] = None,
    patient_profile: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """仅拦截明确的年龄/未成年人群越界；未知年龄不据此推断或阻断。"""

    slots = slots or {}
    patient_profile = patient_profile or {}
    age_min = pack.spec.scope.age_min
    age_years = _numeric_age(slots.get("age", patient_profile.get("age")))
    age_months = _numeric_age(slots.get("age_months", patient_profile.get("age_months")))
    if age_years is None and age_months is not None:
        age_years = age_months / 12

    markers = [marker for marker in MINOR_MARKERS if marker in query]
    explicit_age_match = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*岁", query)
    if age_years is None and explicit_age_match:
        age_years = _numeric_age(explicit_age_match.group(1))
    newborn_expression = bool(re.search(r"出生\s*\d{1,4}\s*天|\d{1,4}\s*(?:天|日)龄", query))
    if age_years is None and newborn_expression:
        age_years = 0.0

    if age_years is None and not markers:
        return None
    if age_years is not None and age_years >= age_min and not markers:
        return None
    target_scene = "newborn_vaccine" if newborn_expression or any(
        marker in markers for marker in ("新生儿", "早产儿", "婴儿", "宝宝")
    ) else None
    return {
        "status": "scene_mismatch",
        "code": "POPULATION_OUT_OF_SCOPE",
        "scene_id": pack.metadata.name,
        "scene_version": pack.metadata.version,
        "age_min": age_min,
        "detected_age_years": age_years,
        "matched_population_terms": markers,
        "target_scene": target_scene,
        "message": f"当前Scene仅适用于{age_min}岁及以上人群；请切换与患者人群匹配的Scene。",
    }


__all__ = [
    "EMERGENCY_KEYWORDS", "triage_emergency", "emergency_response_text", "scene_scope_violation",
]
