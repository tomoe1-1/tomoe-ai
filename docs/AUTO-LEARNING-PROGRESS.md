# 自动学习闭环 — 实施进度（以 F 盘为准）

> 工作区 C:\Users\12296\WorkBuddy\tomoe-bot 为空壳；所有实际产物在 F:\tomoe-ai。
> 训练主线：液态神经网络 Liquid/CfC（ncps）。用户授权自主推进直到能直接运行。

## 阶段一：新界面发现检测器 ✅
- `server/discovery.py`：vision HTTP(25071) 优先 + PIL 启发式兜底；conf<0.80 或 top1/top2 margin<0.10 判 OOD；sha256 去重；pending→confirmed/rejected 状态流。
- `server/app.py:441-443`（新增末尾挂载）：4 路由 observe/candidates/confirm/reject。
- `server/test_discovery.py`：7 项测试全过。
- 验证：selftest 离线兜底通过、已知页不误报；主 app OpenAPI 确认 4 路由存在。

## 阶段二：回执可信链（复用 GROK 旧作）✅
- 备份：`backups/stage2-20261124-135444/`（completion/isolated_model/mission/model_run_worker 原文件）。
- 新增：`server/cleanup_authority.py`、`server/cleanup_evidence.py`、`tools/worker_terminal.py`、`tools/worker_cleanup.py`。
- 原子替换：`tools/model_run_worker.py` + `server/isolated_model.py`（契约必须同时切换）。
- 替换：`server/completion.py`(v2→v5)、`server/mission.py`(+abandon +cleanup_verification 挂载)。
- 回归测试：`server/test_terminal_evidence_phase9.py`、`test_worker_terminal_phase9.py`、`test_bound_cleanup_phase10.py`、`test_cleanup_boundary_phase11.py`。
- 验证：80 新测试 + 120 既有测试全过；completion VERSION=5；abandon 路由生效；app 导入正常。
- **app.py 未用 Desktop 版覆盖**（否则丢失 discovery 挂载）。

## 阶段三：理解 + 安全探索 ✅（只读部分）
- `server/action_policy.py`：统一 fail-closed 动作安全策略（deny 充值/抽卡/购买/分解/不可逆；allow 导航/领取/进战斗）。deny 优先 allow；未知默认不放行。
- `server/explorer.py`：只读探索器——从 events.jsonl 构建带安全审计的轨迹 `data/exploration/trajectories.jsonl`，每步过 action_policy，硬标记 `execution_dispatched=False`；`--guide` 从 discovery confirmed 候选出采集引导；`--offline` 无设备输入。
- `server/app.py` 末尾挂载 exploration 3 路由：guide / trajectories / policy（均只读）。
- `server/test_explorer.py`：7 项测试全过。
- 全量回归：207 项测试全过（1 skip）。
- 待办（阶段五/授权后）：ScreenParser 结构化 VLM 界面解析（需 VLM 在线）；实机探索需 confirm_execution + 单独授权。

## 阶段四：CfC 学习 + 注册 ✅
- 关键事实：`training/liquid/auto_config.json` 的 `training_scope.tasks="all"`，新任务进 native_tasks.json 且有成功轨迹后 autotrain 自动纳入，无需改白名单。
- `server/learned_tasks.py`：`register_task()`（confirm 门禁 + 备份 + gate 占位 NO_DATA + 台账）、`bootstrap()`（安全轨迹→训练快照，不伪造专家标签）。
- `server/test_learned_tasks.py`：6 项测试全过。
- `server/app.py` 挂载 learned 3 路由：tasks / tasks/register / bootstrap。
- 全量回归：213 项测试全过（1 skip）。

## 端到端 HTTP 冒烟 ✅（真实服务）
- 启动 `run_server.py --port 22271`（仅控制服务，未拉 autotrain/chess/watchdog），health=ok。
- discovery/observe：真实截图 base64 上传→落盘候选（heuristic 兜底，ood=false）；candidates 返回 1。
- exploration/policy：I_AREA_BOSS→allow/pve_entry；I_S_BUY_UP→deny/purchase。
- learned/tasks/register：无 confirm→confirm_required；confirm→registered+gate NO_DATA；learned 列表+1。
- learned/bootstrap：无轨迹→no_trajectory 拒绝；gate verdict=NO_DATA。
- 冒烟后已清理 SmokeTestTask 与 discovery 候选，native/gate/learned JSON 完整。
- 服务已停止（测试用），恢复原「全关」状态。

## 阶段五：灰度（待实机授权，非代码阻塞）
- canary 通道；新任务默认 dry-run；人工确认后放量。
- 实机验证需 OAS(22270)在线 + confirm_execution + 单独授权（train shadow-only 不变）。
- 当前环境 OAS 未运行，无法做实机放量；代码侧前置（回执链 v5 + action_policy + gate 占位）已就绪。

## 阶段六：混合执行决策规则 ✅（决策层；实机派发待授权）
- 用户规则：液态小模型有把握 + 动作学过 + 当前画面真能点 → 本地直接点；否则免费大模型（额度用完自动换下一个、不走代理、只从当前画面可点动作里选、不能给坐标）；选不出就停下等人；大模型成功步骤按 OAS 日志格式归档回灌小模型，失败不记。
- `server/discrete_action_schema.py`：离散动作 JSON 严格校验（字段白名单 `selected`、必须在候选内；不合法/选不出 = abstain）；prompt 只暴露候选 id，明确禁止坐标/代码/已完成声明。
- `server/hybrid_router.py`：`route()` 三级决策。Tier1 复用 `liquid_legal.legal_labels_for`（当前画面可点）+ `action_policy` deny 过滤 + gate verdict(READY/PARTIAL) 判「学过」；Tier2 注入 LLM 链；Tier3 `stop_wait_human`。决策结果硬标记 `execution_dispatched=False`。
- `server/llm_provider_chain.py`：供应商级轮换（kilo 免费池 → ofm 本地兜底）+ 模型级顺延（复用 chat_server 重试词表）；`NO_PROXY_OPENER` 显式禁用 HTTP(S)_PROXY；可注入 send 离线测试。
- `webui/chat_server.py:183-203`：22300 大模型出网口改用 `NO_PROXY_OPENER`（覆盖 chat/completions 与上游 /models），满足「不走代理」全局生效。备份 `backups/chat_server-noproxy-*.bak.py`。
- `server/learning_archive.py`：只归档 `outcome=success` / `verified` 的步骤，失败进 rejected 审计；按 OAS 原生日志行（`trace/parse.py` 可解析）写入 `datasets/snap-auto-*/logs/` + manifest sha256，供 CfC 训练 `trace/liquid_data.py outcomes=("success",)` 直接消费；坐标只取 `step.tap`（本地模板命中），模型给的坐标一律拒绝。
- `server/app.py` 挂载 hybrid 2 路由（decide/policy）+ learning 2 路由（archive/policy）；decide 为本地决策/候选查询，不调真实 LLM、不派发设备输入。
- `server/test_hybrid.py`：15 项全过；全量回归 **228 项全过**（1 skip 为预期）。
- 端到端 HTTP 冒烟：policy 正确；Tier1 `local_liquid` 命中；无 LLM 注入 → Tier3 `stop_wait_human`；归档 1 成功 / 1 失败拒绝；冒烟快照已清理、服务已停止。

## 阶段七：43 项常规任务放行 + OAS 知识引导大模型教小模型闭环 ✅
- **任务准入范围（`server/task_scope.py` + `server/native_tasks.json`）**：按用户规则仅排除**限时活动**（`Activity Task` 组 12 项 + `MetaDemonTicket`）、**六道之门**（`SixRealms`）、**寮活动监控**（`GuildActivityMonitor`）及非游戏外部工具项（如 `AutoCheckinBigGod`），放行其余全部 **43 项**常规任务（御魂副本 5、日常任务 12、肝帝专属 8、阴阳寮 10、每周任务 8）。原任务表已备份至 `server/native_tasks.json.bak-scope-*`。
- **OAS 离线知识图谱提取（`server/oas_knowledge.py`）**：AST 解析 `oas_embedded/tasks` 提取全量 `Page.connect` 有向导航图、最短入口路线、任务专属安全 `RuleImage` 资产与中文释义，硬过滤活动大厅/六道之门入口与 `action_policy` `deny` 动作。
- **大模型教小模型实机策略（`server/teacher_student.py` + `tools/model_run_worker.py`）**：零侵入挂载 `LiveRunner(model=HybridTeacherPolicy(...))`（`trace/live.py` 零改动）：
  - Tier 1：优先使用已训练的 Liquid CfC 检查点（`experiments/liquid-*-<Task>/cfc`）或已认证 `PolicyModel`；
  - Tier 2：缺数据/低置信时实时扫描当前画面 `appear(rule)==True` 的离散安全按钮，注入 OAS 导航指南交由 `ProviderChain` 免费大模型挑选离散动作 ID（坐标严格来自 OAS 模板匹配框中心）；若上游限流且存在唯一明确可见 OAS 入口边则用 OAS 导航兜底；
  - 蒸馏回灌：经下一帧 `last_changed=True` 双帧差分验证后，调用 `learning_archive.archive_episode(..., sync_expert_logs=True)` 写入标准 OAS 起止日志至 `datasets/snap-auto-teacher-*/` 并追加同步到 `data/expert_logs/`，供 `autotrain` / `liquid_batch` 自动训练液态小模型。
- **对话与任务中心多步目标（`server/mission.py` + `server/grounded_chat.py` + `server/app.py`）**：`MAX_GOAL_STEPS` 扩至 64；支持中文并列否定句解析（如「限时活动的任务不跑，六道之门，寮活动监控任务不跑，其他的都可以跑」）；新增只读诊断端点 `/tomoe-ai/oas/guide/{task}` 与 `/tomoe-ai/teacher/scope`。

## 阶段八：遇到不会自动查阅多源资料二次兜底闭环 ✅
- **多源参考资料查阅器（`server/reference_lookup.py`）**：按四级优先级汇总（全程走 `NO_PROXY_OPENER` 免代理、自动脱敏坐标、带本地 `data/reference_cache.json` 24h 缓存与 `data/reference_consult_log.jsonl` 审计台账）：
  1. **OAS 源码条件分支精查**：扫描 `tasks/<Task>/*.py` 中针对当前可见 `I_*` 按钮的 `appear_then_click` / `click` / `while` 条件上下文及优先级顺序；
  2. **本地配置与排障文档**：提取 `config.py` 字段说明、`assets/i18n/zh-CN.json` 中文规则细则及 `OAS/docs/*.md`、`docs/*.md` 排障笔记；
  3. **历史专家成功轨迹先例**：检索 `data/expert_logs/*.txt` 中同任务/同页面的真实高频点击序列；
  4. **在线阴阳师 WIKI / 百科 API**：免代理检索 `wiki.biligame.com/yys/api.php`（及 `zh.wikipedia.org` 兜底）玩法说明并缓存。
- **混合路由与实机带教兜底（`server/hybrid_router.py` + `server/teacher_student.py`）**：
  - 当首轮大模型未能选出动作（`selected: null`）、遇到未知页面（`page_unknown`）或连续未生效（`last_changed=False` / `steps_in_page>=2`）时，自动补扫通用安全恢复按钮（返回/确认/关闭），查阅上述多源资料后二次研判（`reference_llm_fallback`）；若上游模型限流且当前可见按钮命中 OAS 任务脚本明确调用的安全动作，则由 `oas_code_reference_fallback` 兜底；验证生效后同样归档蒸馏进液态小模型。
- **在线接口与对话联动（`server/app.py` + `server/grounded_chat.py` + `server/test_reference_fallback.py`）**：新增只读接口 `GET /tomoe-ai/reference/lookup` 与 `POST /tomoe-ai/reference/consult`（硬标记 `execution_dispatched=False`）；对话空间支持直接提问查阅某任务玩法资料。

## 阶段九：43/43 常规任务液态 CfC 小模型 100% 蒸馏全覆盖 ✅
- **OAS 日志挖掘 + 源码解析带教蒸馏器（`tools/teacher_distill_oas.py`）**：
  - 针对 `tomoe2` / `tomoe1` 实机快照中缺成功轨迹的 **10 项零模型任务**（`BondlingFairyland`、`EternitySea`、`EvoZone`、`FallenSun`、`FindJade`、`Hyakkiyakou`、`MemoryScrolls`、`Orochi`、`OtherWorldTwilight`、`TrueOrochi`）及 **5 项少样本薄弱任务**（`Duel`、`Delegation`、`DemonRetreat`、`Exploration`、`TalismanPass`）：
  - 自动挖掘历史 OAS 实机日志已验证点击，结合 `oas_embedded/tasks/*` AST 提取精确 `RuleImage` 文件词干（`Path(file).stem.upper()`）与 `roi_front` 中心，经 `action_policy` 安全门禁过滤（新增拦截 `SWITCH_ACCOUNT` 切号登出高危动作，修正彼世逢魔 `OtherWorldTwilight` 町中→逢魔入口路由），生成独立教师蒸馏集 `datasets/teacher-oas-*/`（实例标识 `tomoe9`，与 `tomoe1`/`tomoe2` 实机快照严格隔离）。
  - 在 `training/liquid/.venv` 中批量调用 `tools/liquid_experiment.py` 完成 **15/15 项**专属 **Liquid CfC（`ncps`）** 小模型训练（测试集 `top1=1.0000`、`prec@0.85=1.0000`、`reload_verified=True`）。
- **智能检查点路由与全覆盖核验（`server/teacher_student.py` + `server/app.py`）**：
  - `find_latest_cfc_checkpoint(task)` 优先采用实机日志高置信检查点（`test top1 >= 0.55`），对零数据或实机少样本低准确任务自动挂载 `liquid-teacher-*-<Task>/cfc`，实现 **43 / 43 项常规任务 100% 具备可用液态 CfC 小模型**（28 项实机高准 CfC + 15 项 OAS 源码与日志带教 CfC）。

## 回滚要点
- 阶段二整体回滚：用 `backups/stage2-20261124-135444/` 覆盖 4 文件；isolated_model + model_run_worker 必须成对。
- 阶段六回滚：用 `backups/chat_server-noproxy-*.bak.py` 覆盖 `webui/chat_server.py`（还原 urlopen）；hybrid/learning 为纯新增，删对应文件 + app.py 末尾挂载即可。
- 移除 discovery：删 `server/discovery.py` 与 app.py 末尾 2 行挂载，删 `server/test_discovery.py`。

## 关键事实
- 所有服务当前未运行（22271/22300/25071/22270 全 CLOSED）。
- Python：`.playvenv`（无 torch，PIL 13）、`.stackvenv-313`（fastapi/httpx/torch/PIL 12）。
- 安全护栏不可越权：deny 付费动作；实机入口需 confirm_execution + request_id；训练 shadow-only。
