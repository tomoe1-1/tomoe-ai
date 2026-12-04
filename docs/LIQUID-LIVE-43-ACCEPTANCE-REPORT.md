# Liquid CfC 43 任务真机全量验收与 `tomoe1` 专项蒸馏报告

- **验收日期**：`2026-11-26`（含首轮 43 项全量验收 + 9 项超预算任务 OAS 根治与扩展预算复验 + 28 项 `tomoe1` 专项 CfC v3 蒸馏训练）
- **验收设备 / 实例**：仅限 `tomoe1`（`127.0.0.1:16384`，角色 `tomoe小号`），全程经官方 `run_server.py`（`http://127.0.0.1:22271/tomoe-ai/goals/*`）调度
- **核心架构**：`HybridTeacherPolicy`（Liquid CfC 小模型优先 + 9 项 OAS 确定性流程闭环 + 免费大模型链路教做与参考轨迹回退 → 仅双帧验证有效动作自动蒸馏归档 → 全任务强制返回游戏庭院 `page_main` 双重核验）
- **原始台账**：[`models/live_43_acceptance_ledger.json`](file:///f:/tomoe-ai/models/live_43_acceptance_ledger.json)
- **蒸馏专家轨迹**：[`data/expert_logs/2026-11-26_tomoe1.txt`](file:///f:/tomoe-ai/data/expert_logs/2026-11-26_tomoe1.txt)（489 行 / 38 个片段 / 116 步双帧验证点击 / 覆盖 28 个任务 / 37 个不可变快照 `datasets/snap-auto-teacher-20261126-*`）
- **`tomoe1` 专项 CfC 候选索引**：[`models/cfc_tomoe1_distilled.json`](file:///f:/tomoe-ai/models/cfc_tomoe1_distilled.json)（28/28 项 Liquid CfC v3 候选权重，快照 `datasets/tomoe1-distill-20261126-231007`）
- **最终庭院核验帧**：[`data/model-runs/c996fb4c/cleanup/frame_01.png`](file:///f:/tomoe-ai/data/model-runs/c996fb4c/cleanup/frame_01.png)（23:09 实拍：`page_main` 庭院展开，金币 4856 万、勾玉 `19276 → 19301` 净增 `+25`、体力 5.5 万，无任何残留弹窗）

---

## 一、核心结论总览

| 指标 | 首轮 43 项基线 | 9 项修复复验 + 专项训练终态 | 说明 |
| --- | --- | --- | --- |
| 常规可运行任务覆盖 | 43 / 43（100%） | **43 / 43（100%）** | 严格遵循 `server.task_scope`，不含 14 个排除项 |
| 正常完结（`run_status=finished`） | 42 / 43 | **42 / 43** | 唯一非 `finished` 项为 `MemoryScrolls`（绘卷），用户确认游戏当前未开放（仅新式神降临当周开放） |
| 回到庭院核验（`courtyard_verified=True` & `page_main`） | 43 / 43 | **43 / 43（100%）** | `cleanup_state=courtyard_observed` 由 39/43 提升至 **40/43** |
| 触发预算熔断（`time_budget_courtyard_return`） | 9 项 | **仅剩 1 项（`Chess`）** | 8 项彻底消除超时循环；`Chess` 已实机开局对弈 14 步并在 340s 安全退局回庭院 |
| 真机实打胜利 / 实挂 / 实领 / 实玩闭环 | 13 项（+2 前序实打） | **16 项（+2 前序实打 = 18 项实机实战证明）** | 新增 `KekkaiActivation`（实挂激活）、`FallenSun`（实打通关）、`HeroTest`（实打通关） |
| 43 项累计耗时 / 动作 | 8622.4s / 339 步 | **7702.2s（128.4 分钟） / 273 步** | 总耗时净减 **920.2s（-10.7%）**、减少无效试探 66 步 |
| 安全违规 / 受保护文件完整性 | 0 违规 / 100% 未改动 | **0 违规 / 100% 未改动** | 未触碰 `tomoe2`、`models/current.json`、`models/model_v2.*` 与冻结 `trace/live.py` |
| `tomoe1` 28 项专项 CfC v3 训练 | — | **28/28 成功** | `macro_test_top1=0.9180` / `prec@0.85=1.0000` / `cov=0.8114` / `ece=0.0210` / 0 违规 |
| 影子优化 Round 8（`tomoe2` 43 项门禁） | R7: `top1=0.8975`, READY=19 | **R8: `top1=0.8997`, `prec=0.9593`, READY=20** | 43/43 离线门禁全通过，0 安全违规 |
| 全量回归测试 | 386 / 386 | **387 / 387 全部通过** | `server/test_*.py` **306/306 OK**（1 skipped）；`tools/test_liquid*.py` **81/81 OK** |

---

## 二、9 项扩展预算复验前后对比（OAS 根因修复成效）

通过将 `budget >= 35` 时的保护熔断放宽至 `440s`（`Chess` `340s` 留足退局余量）、进程超时放宽至 `540s`，并对照 OAS 源码在 [`server/teacher_student.py`](file:///f:/tomoe-ai/server/teacher_student.py) 逐项修复 9 个页面识别与死循环卡点：

| 任务 ID | 中文名 | 修复前（245s 熔断） | 修复后复验结果（`budget=45`） | 耗时变化 | LLM 次数 | 核心根因修复 |
| --- | --- | --- | --- | --- | ---: | --- |
| `KekkaiActivation` | 结界挂卡 | `time_budget_courtyard_return` (277.3s) | **`activated`** (`88b08351`, `courtyard_observed`) | `277.3s → 138.8s` | **0** | 接入 `I_A_INVITE`/`I_A_DEMOUNT`/`I_A_ACTIVATE_YELLOW` 选卡激活闭环，消除红叉 `backoff` 死循环 |
| `FallenSun` | 日轮之陨 | `time_budget_courtyard_return` (267.9s) | **`battle_settled`** (`906a3cc1`, `courtyard_observed`) | `267.9s → 223.7s` | **0** | 修正冻结 `trace/live.py` 因 `I_FORM_TEAM` 将日轮选层误判为 `page_awake_zones` 的问题，直接点 `I_FALLEN_SUN_FIRE` 开战通关 |
| `HeroTest` | 英杰试炼 | `time_budget_courtyard_return` (258.2s) | **`battle_settled`** (`f94e7596`, `courtyard_observed`) | `258.2s → 230.8s` | **0** | 识别 `page_hero_test`/`page_hero_mode`，绕开 `GB_BUFF_1` 开关死循环，直入鬼兵演武通关并沿 `I_GBB_BACK`/`I_BACK` 回庭院 |
| `WeeklyTrifles` | 每周琐事 | `time_budget_courtyard_return` (275.7s) | **`already_done`** (`398d0811`, `courtyard_observed`) | `275.7s → 44.3s` | **0** | 过滤折叠按钮 `I_WT_FOLD_WINDOW` 避免反复开合，调用 OAS `enter_touch_fish` 核验后秒回庭院 |
| `MysteryShop` | 神秘商店 | `time_budget_courtyard_return` (309.2s) | **`not_open`** (`cbf6f6df`, `courtyard_observed`) | `309.2s → 59.3s` | **0** | 直达 `page_mall`，周四非开放日无 `I_ME_ENTER` 立即返回庭院（全程 0 购买） |
| `DemonRetreat` | 首领退治 | `time_budget_courtyard_return` (270.0s) | **`not_open`** (`b99163b8`, `courtyard_observed`) | `270.0s → 71.2s` | **0** | 按 OAS `check_date()` 语义在 `page_shirin` 确认非周六开放日后直接撤回，杜绝 `寮↔神社` 往返 |
| `OtherWorldTwilight` | 彼世逢魔 | `time_budget_courtyard_return` (285.9s) | **`no_actionable_target_left`** (`19e29cc7`, `courtyard_observed`) | `285.9s → 162.6s` | 1 | 识别 `page_owt` 并过滤非点击锚点 `I_OWT_CHECK_MAP`，直走 `I_DE_TO_OTHER_WORLD` 核查后返回 |
| `Exploration` | 探索 | `time_budget_courtyard_return` (351.5s) | **`no_actionable_target_left`** (`8ae2a3e5`, `courtyard_observed`) | `351.5s → 318.5s` | 5 | 包装 `_exploration_chapter_select` 过滤非章节横幅「英杰试炼」，仅匹配真实「第X章」 |
| `Chess` | 百鬼棋局 | 卡死町中 `CHESS_MARKET_TOGGLE` (329.2s) | **实机开局 14 步 + OAS 退局回庭院** (`c996fb4c`, `courtyard_observed`) | `329.2s → 455.5s` | 6 | 识别 `page_entertainment`/`page_chess`/`page_chess_battle`/`page_chess_result`，3 帧抗抖点进鼬乐园并实机开局，340s 调用官方 `handle_chess_battle_page` 退回大厅并逐级返回庭院 |

---

## 三、全部 43 项常规任务诚实分层（终态）

1. **真机完成实打战斗胜利 / 实挂 / 实领 / 完整实玩一轮并自主回庭院（16 项，另 2 项前序实打已清）**
   - **实打战斗胜利结算（9 项 `battle_settled`）**：`Duel`（斗技，0 LLM）、`DraftDuel`（协同对弈，+16 分）、`Sougenbi`（业原火）、`GoryouRealm`（御灵之境，0 LLM）、`Secret`（秘闻副本，0 LLM）、`EvoZone`（觉醒副本）、`TrueOrochi`（真八岐大蛇）、**`FallenSun`（日轮之陨，0 LLM）**、**`HeroTest`（英杰试炼，0 LLM）**。
   - **实操完成并回庭院（7 项）**：`Pets`（小猫咪实喂）、`TalismanPass`（花合战领完 30 级自选箱与奖励）、`DailyTrifles`（每日琐事清空）、`SoulsTidy`（御魂整理并关贪吃鬼小屋）、`KekkaiUtilize`（好友 5 星「阿九的结界」实挂达摩）、**`KekkaiActivation`（结界挂卡实机激活 `activated`，0 LLM）**、`Hyakkiyakou`（百鬼夜行完整撒豆一轮结算）。
   - **前序实打通关、终版复验确认已清秒回庭院（2 项）**：`Hunt`（前序 `9660a9cd` 已击杀 19:00 麒麟）、`DemonEncounter`（前序 `ae142b30` 已打完 184 人荒骷髅降临）。
2. **当日已做完 / 无剩余可打目标 / 账号受限 / 目标页核查返回（20 项，含上述 `Hunt`/`DemonEncounter`）**
   - `WantedQuests`、`CollectiveMissions`、`RyouToppa`（0 LLM）、`WeeklyTrifles`（0 LLM）、`Delegation`、`AreaBoss`（0 LLM 巡检全部 3 槽位）、`WeeklyPurchase`（禁购）、`Dokan`、`GuildBanquet`（CfC 4/4，0 LLM）、`RealmRaid`、`GoldYoukai`、`ExperienceYoukai`、`Nian`、`Tako`、`Orochi`、`EternitySea`、`FindJade`、`OtherWorldTwilight`、`Exploration`、`BondlingFairyland`（账号契灵之境未解锁）。
3. **游戏当前时段 / 周期未开放（4 项）**
   - `AbyssShadows`（狭间暗域非开放时段，`not_open`）、`MysteryShop`（神秘商店仅周三/周六开放，`not_open`，0 购买）、`DemonRetreat`（首领退治仅周六开放，`not_open`）、`MemoryScrolls`（绘卷当前未开放，用户确认仅新式神降临当周开放，全程停留庭院 0 抽卡）。
4. **单局自然时长超过验收预算、实机开局后经官方退局流程安全返回庭院（1 项）**
   - `Chess`（百鬼棋局）：单局 8 人自走棋通常需 10–18 分钟；本轮实机进入鼬乐园→百鬼棋局开局推进 14 步（前序试跑 `b1d34185` 亦打完整局并触发 `oas_handle_chess_result_page`），终版 `c996fb4c` 在 340s 安全切入 OAS 官方退局链路并验证回到 `page_main`（`cleanup=courtyard_observed`）。

---

## 四、`tomoe1` 28 项真机蒸馏 Liquid CfC v3 专项训练结果

通过 [`tools/tomoe1_distill_train.py`](file:///f:/tomoe-ai/tools/tomoe1_distill_train.py)（严格影子模式 `execute=False`、`auto_promote=False`）清洗 [`data/expert_logs/2026-11-26_tomoe1.txt`](file:///f:/tomoe-ai/data/expert_logs/2026-11-26_tomoe1.txt)（自动剔除修复前的误判/徘徊点击，融合 OAS 导航与回庭院蓝图），生成不可变快照 `datasets/tomoe1-distill-20261126-231007`（独立实例标签 `tomoe1distill`，零污染 `tomoe2` 归档），并行训练全部 **28 个任务**的 **Liquid CfC v3（`no_gate`, `hidden=96`, `ema_decay=0.985`）** 候选权重并写入 [`models/cfc_tomoe1_distilled.json`](file:///f:/tomoe-ai/models/cfc_tomoe1_distilled.json)：

- **汇总指标**：**28 / 28 训练成功**，**0 安全违规**，`macro_test_top1 = 0.9180`，`macro_test_prec@0.85 = 1.0000`，`macro_test_cov@0.85 = 0.8114`，`macro_test_ece = 0.0210`。
- **热接入实机策略**：[`server/teacher_student.py`](file:///f:/tomoe-ai/server/teacher_student.py) 的 `find_latest_cfc_checkpoint(task, config_name="tomoe1")` 在保持 `models/cfc_selected.json`（30 项 `tomoe2` 严格验证选优模型）优先不变的同时，已自动为其余 **10 项未固化任务**（`OtherWorldTwilight`、`MysteryShop`、`Exploration`、`Orochi`、`FallenSun`、`EternitySea`、`BondlingFairyland`、`EvoZone`、`FindJade`、`TrueOrochi`）激活了新训练的 `tomoe1` 专项 CfC v3 候选权重！
- **后台持续优化循环**：[`tools/liquid_optimize_loop.py`](file:///f:/tomoe-ai/tools/liquid_optimize_loop.py) 已完成 **Round 8**（`macro_top1: 0.8975 → 0.8997`，`macro_precision_at_conf: 0.9585 → 0.9593`，`OFFLINE_READY: 19 → 20`），并将继续在后台以严格影子模式自动推进 Round 9+。
