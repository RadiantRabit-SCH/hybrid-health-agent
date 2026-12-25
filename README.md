# 中老年慢病管理（随访，疫苗接种，用药推荐，血糖检测，医保政策查询） Hybrid Agent 项目交付说明

## 当前状态

当前版本是**离线功能验收基线**，不是生产发布版本，也不能替代医生诊断、医保官方核验或接种点实时查询。

| 项目 | 当前基线 |
| --- | --- |
| Scene Pack | `elderly-t2dm@0.5.0`，仍为 `draft/pending` |
| Graph State | `1.4.0` |
| 模块化离线回归 | 136 项通过，最近执行结果为 `Ran 136 tests ... OK` |
| 旧医学实现回归 | 9 项通过，最近执行结果为 `Ran 9 tests ... OK` |
| SQLite 恢复 | 已使用独立进程验证刷新成功、失败及终态审计 |
| 真实模型与外部服务 | 尚未验收 |
| 生产医学审批 | 尚未完成 |

## 架构边界

主流程为：

`急症/Scene 强制门控 → L1+L2 HybridRouter → Supervisor → Reactive / Hybrid Follow-up / Deliberative → 合规与 HITL → SQLite 检查点和审计`

- L1 规则与槽位定义是唯一事实来源，L2 只能在安全下限上升级，不能降级高风险任务。
- Deliberative 复用旧医学 Worker、冲突消解、合成和合规适配器，不维护第二套业务规则。
- 动态政策和库存证据按 Scene Pack 策略检查 `checked_at`、`data_as_of` 和库存逐条 `updated_at`。
- 草案刷新或编辑后生成新版本，旧批准失效并归档，新草案重新合规、重新会签。
- `hybrid_wealth_advisor_langgraph.py` 是独立投研示例，不属于临床 Router 主链路。

## 主要入口

- `clinical_hybrid_app.py`：临床图组合根。
- `clinical_hybrid_runtime.py`：SQLite 跨进程运行入口。
- `hybrid_agent_demo/hybrid_router/`：路由、门控、子图和状态契约。
- `hybrid_agent_demo/scene_packs/elderly_t2dm.yaml`：Scene、槽位、审核和新鲜度策略。
- `medical_hybrid_health_advisor_langgraph.py`：旧医学能力适配与 SQLite 审计。
- `hybrid_agent_demo/tests/`：模块化离线回归与独立进程验收。

## 环境与离线回归

推荐使用 Python 3.12。直接依赖版本已固定在 `requirements.txt`，其中 `langgraph` 与 `langgraph-prebuilt` 必须保持一致。

```bash
python -m pip install -r requirements.txt
```

运行模块化架构回归：

```bash
cd hybrid_agent_demo
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p "test_*.py"
```

运行旧医学实现回归：

```bash
DASHSCOPE_API_KEY=offline-dummy PYTHONDONTWRITEBYTECODE=1 python -m unittest test_medical_hybrid_health_advisor.py
```

离线测试不得被解释为真实模型、政策、库存或医学内容的生产验收。

## 真实环境验收清单

真实环境使用 `ClinicalHybridRuntime` 和 `LangChainLLMClient`，按环境配置以下变量；密钥不得写入仓库：

- `DASHSCOPE_API_KEY`
- `MEDICAL_INSURANCE_POLICY_API_URL` / `MEDICAL_INSURANCE_POLICY_API_KEY`
- `VACCINE_SUPPLY_API_URL` / `VACCINE_SUPPLY_API_KEY`
- `VACCINE_SUPPLY_STALE_AFTER_MINUTES`
- `MEDICAL_HYBRID_AUDIT_DB`

发布前逐项验收：

- [ ] Reactive 知识问答、RAG 检索和 Hybrid Follow-up 校验。
- [ ] 急症直接阻断、Scene 越界阻断、缺槽澄清及跨进程恢复。
- [ ] 真实 L2 的结构化输出、非法输出、超时和提供商异常。
- [ ] 真实政策响应包含可核验的 `checked_at/data_as_of`。
- [ ] 真实库存响应包含可核验的 `checked_at/data_as_of/records[*].updated_at`。
- [ ] Deliberative 并行取证、冲突消解、合成、合规和双角色会签。
- [ ] 跨天刷新成功与失败；失败时旧建议不得发布。
- [ ] 草案版本、hash、证据版本、旧批准和刷新历史与终态审计一致。

缺少 Scene Pack 要求的时间字段时，应保持“不可核验”语义，不得通过修改代码绕过刷新或发布阻断。

## 生产发布门禁

`elderly_t2dm.yaml` 当前仍为草稿，不能作为已审批生产配置。正式发布前必须：

1. 完成医学和政策内容审核，填写审核人、审批单、审核时间及来源快照。
2. 将 Scene Pack 状态按实际审批结果更新为正式状态。
3. 生产组合根使用 `RouterConfig(require_approved_scene=True)`，确保草稿无法加载执行。
4. 再运行真实环境验收和完整离线回归。

不得仅为了消除门禁错误而伪造审批字段或将草稿直接改为正式状态。

## 检查点迁移与运维边界

- Graph State `1.4.0` 之前的检查点需要迁移或新建病例，不能直接视为兼容。
- 升级前备份检查点和审计数据库；恢复演练应在停止写入后进行。
- SQLite 可使用在线备份命令，恢复后必须重新执行独立进程恢复验收：

```bash
sqlite3 checkpoints.db ".backup 'checkpoints-backup.db'"
sqlite3 medical_hybrid_audit.db ".backup 'medical-hybrid-audit-backup.db'"
```

- 当前 SQLite 方案适用于单实例或教学部署；多实例部署前应评估集中式检查点和审计存储，不能直接共享同一个本地数据库文件。
- 预算取消语义为 `local_wait_only`。同步线程和已发出的远端请求可能继续运行，真实客户端仍需配置自身超时、取消和幂等策略。
- 终态审计固定记录16类事件，包括 `draft_revisions`、`superseded_approvals` 和 `evidence_refresh_history`；发布检查应确认这些事件完整存在。

## 剩余外部事项

- 真实模型、政策和库存接口验收需要测试环境及凭证。
- Scene 正式激活需要真实医学审批记录。
- 远程 Git 推送需要用户提供仓库 URL；本地数据库、缓存、生成 HTML 和密钥不得提交。
