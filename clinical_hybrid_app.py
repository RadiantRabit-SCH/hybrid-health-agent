#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""临床 Hybrid Agent 组合根。

负责连接模块化 Router、真实旧医学 Handlers 与 Reactive/Deliberative 子图。入口图强制
执行急症分诊和Scene门控；Hybrid Follow-up 必须经过随访校验和轻量合规后才能发布。
"""

from typing import Any, Optional

from hybrid_agent_demo.hybrid_router.deliberative_graph import (
    DeliberativeHandlers,
    create_deliberative_subgraph,
)
from hybrid_agent_demo.hybrid_router.graph import create_router_entry_graph
from hybrid_agent_demo.hybrid_router.llm_router import LLMClient
from hybrid_agent_demo.hybrid_router.models import RouterConfig
from hybrid_agent_demo.hybrid_router.reactive_graph import ReactiveHandlers, create_reactive_subgraph
from hybrid_agent_demo.hybrid_router.router import HybridRouter
from hybrid_agent_demo.hybrid_router.scene_pack import load_scene_pack_by_name

import medical_hybrid_health_advisor_langgraph as legacy_medical


def create_clinical_hybrid_graph(
    llm_client: LLMClient,
    *,
    scene_name: str = "elderly_t2dm",
    router_config: Optional[RouterConfig] = None,
    checkpointer: Optional[Any] = None,
    max_clarification_rounds: int = 3,
):
    """装配临床图；生产调用方负责注入持久化checkpointer和已审核Scene。"""

    scene = load_scene_pack_by_name(scene_name)
    router = HybridRouter(scene, llm_client, config=router_config)
    handlers = DeliberativeHandlers(
        worker=legacy_medical.adapt_modular_medical_worker,
        resolve_conflicts=legacy_medical.adapt_modular_resolve_conflicts,
        synthesize=legacy_medical.adapt_modular_synthesize_plan,
        compliance=legacy_medical.adapt_modular_compliance_check,
    )
    deliberative_graph = create_deliberative_subgraph(handlers)
    reactive_graph = create_reactive_subgraph(ReactiveHandlers(
        react=legacy_medical.adapt_modular_reactive_agent,
        validate_followup=legacy_medical.adapt_modular_validate_followup,
        compliance=legacy_medical.adapt_modular_compliance_check,
    ))
    return create_router_entry_graph(
        router,
        reactive_graph=reactive_graph,
        deliberative_graph=deliberative_graph,
        checkpointer=checkpointer,
        max_clarification_rounds=max_clarification_rounds,
    )


__all__ = ["create_clinical_hybrid_graph"]
