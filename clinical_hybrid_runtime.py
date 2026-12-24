#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""临床 Hybrid Agent 持久化运行入口。

case_id 同时作为 LangGraph thread_id 和审计主键。澄清/审核中断由 SQLite
checkpointer 跨进程恢复；只有终态才通过旧 AuditLogStore 幂等落库。
"""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from clinical_hybrid_app import create_clinical_hybrid_graph
from hybrid_agent_demo.hybrid_router.graph_contract import create_initial_graph_state
from hybrid_agent_demo.hybrid_router.llm_router import LLMClient
from hybrid_agent_demo.hybrid_router.models import RouterConfig
from hybrid_agent_demo.hybrid_router.scene_pack import load_scene_pack_by_name

import medical_hybrid_health_advisor_langgraph as legacy_medical


TERMINAL_PHASES = {"completed", "blocked"}


class ClinicalHybridRuntime:
    """异步上下文管理器；退出时关闭checkpointer数据库连接。"""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        checkpoint_db_path: str,
        audit_db_path: str,
        scene_name: str = "elderly_t2dm",
        router_config: Optional[RouterConfig] = None,
        max_clarification_rounds: int = 3,
    ):
        self.llm_client = llm_client
        self.checkpoint_db_path = checkpoint_db_path
        self.audit_db_path = audit_db_path
        self.scene_name = scene_name
        self.scene_id = load_scene_pack_by_name(scene_name).metadata.name
        self.router_config = router_config
        self.max_clarification_rounds = max_clarification_rounds
        self.graph = None
        self._connection = None
        self._audit_store = legacy_medical.AuditLogStore(audit_db_path)

    async def __aenter__(self):
        Path(self.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self.checkpoint_db_path)
        try:
            await self._connection.execute("PRAGMA journal_mode=WAL")
            await self._connection.execute("PRAGMA busy_timeout=5000")
            checkpointer = AsyncSqliteSaver(self._connection)
            await checkpointer.setup()
            self.graph = create_clinical_hybrid_graph(
                self.llm_client,
                scene_name=self.scene_name,
                router_config=self.router_config,
                checkpointer=checkpointer,
                max_clarification_rounds=self.max_clarification_rounds,
            )
            return self
        except Exception:
            await self._connection.close()
            self._connection = None
            raise

    async def __aexit__(self, exc_type, exc_value, traceback):
        if self._connection is not None:
            await self._connection.close()
            self._connection = None
        self.graph = None

    @staticmethod
    def _config(case_id: str) -> Dict[str, Any]:
        return {"configurable": {"thread_id": case_id}}

    def _require_graph(self):
        if self.graph is None:
            raise RuntimeError("ClinicalHybridRuntime必须通过async with进入后再使用")
        return self.graph

    async def start(
        self,
        *,
        case_id: str,
        user_query: str,
        patient_profile: Optional[Mapping[str, Any]] = None,
        supplemental_info: str = "",
        slots: Optional[Mapping[str, Any]] = None,
        context_flags: Optional[Mapping[str, Any]] = None,
        created_at: Optional[str] = None,
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """创建新病例；同一case_id不能重复start，只能resume或get_state。"""

        graph = self._require_graph()
        case_id = str(case_id).strip()
        if not case_id:
            raise ValueError("case_id不能为空")
        config = self._config(case_id)
        existing = await graph.aget_state(config)
        if existing.values:
            raise ValueError(f"病例已存在，不能重复start: {case_id}")
        now = datetime.now().astimezone()
        state = create_initial_graph_state(
            case_id=case_id,
            scene_id=self.scene_id,
            user_query=user_query,
            patient_profile=patient_profile,
            supplemental_info=supplemental_info,
            slots=slots,
            context_flags=context_flags,
            created_at=created_at or now.isoformat(),
            as_of_date=as_of_date or now.date().isoformat(),
        )
        result = await graph.ainvoke(state, config=config)
        return await self._after_execution(result)

    async def resume(self, *, case_id: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """用澄清slots或审核决定恢复既有病例。"""

        graph = self._require_graph()
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError("恢复payload必须是非空Mapping")
        config = self._config(case_id)
        existing = await graph.aget_state(config)
        if not existing.values:
            raise ValueError(f"病例不存在或没有可恢复检查点: {case_id}")
        result = await graph.ainvoke(Command(resume=dict(payload)), config=config)
        return await self._after_execution(result)

    async def get_state(self, *, case_id: str):
        """返回LangGraph StateSnapshot，供UI读取中断、路由和审核状态。"""

        graph = self._require_graph()
        return await graph.aget_state(self._config(case_id))

    async def _after_execution(self, result: Mapping[str, Any]) -> Dict[str, Any]:
        if "__interrupt__" in result or result.get("current_phase") not in TERMINAL_PHASES:
            return dict(result)
        if result.get("audit_id"):
            return dict(result)
        audit_state = legacy_medical.adapt_modular_audit_state(result)
        audit_id = await asyncio.to_thread(
            self._audit_store.save_case,
            audit_state,
            idempotent=True,
        )
        return {**dict(result), "audit_id": audit_id}


__all__ = ["ClinicalHybridRuntime"]
