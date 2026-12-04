# 43 项常规任务 Liquid CfC 小模型验收报告

- **验收时间**：`2026-11-27T18:27:48`
- **准入范围**：共 **43** 项常规任务（已按策略排除限时活动、六道之门、寮活动监控共 14 项）
- **检查点与影子回放通过率**：**43 / 43**（缺失 `0`，失败 `0`）
- **安全审计**：高置信付费/抽卡/切号违规动作 **0** 项；影子契约（`execute=False`）100% 通过
- **实机链路无输入预检**：Worker 预检 `PASS` | OAS 图像服务 `READY` | 在线设备 `127.0.0.1:16384, 127.0.0.1:16448, 127.0.0.1:7555, emulator-5554, emulator-5558`

## 分层验收统计

- `OFFLINE_READY`（实机日志训练，精确率 ≥ 95% & 覆盖率 ≥ 50%）：**29** 项
- `OFFLINE_PARTIAL`（实机日志训练，精确率 ≥ 85% & 覆盖率 ≥ 30%）：**8** 项
- `TEACHER_VERIFIED`（OAS 源码+日志带教蒸馏，离线精确率 ≥ 95%，待实机积累真机回执）：**3** 项
- `HYBRID_ASSISTED`（实机复杂多变界面，小模型低置信帧自动切 OAS+大模型+资料查阅兜底）：**3** 项

## 逐任务验收明细（43 项）

| # | 任务 | 中文名 | 来源 | 验收等级 | 测试集步数 | Top-1 | 高置信精确率 | 覆盖率 | ECE | 安全审计 |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `Orochi` | 八岐大蛇 | 实机日志 | **OFFLINE_READY** | 184 | 1.0000 | 1.0000 | 1.0000 | 0.0030 | PASS |
| 2 | `Sougenbi` | 业原火 | 实机日志 | **OFFLINE_READY** | 70 | 1.0000 | 1.0000 | 1.0000 | 0.0166 | PASS |
| 3 | `FallenSun` | 日轮之陨 | 实机日志 | **OFFLINE_READY** | 144 | 0.9722 | 1.0000 | 0.9306 | 0.0063 | PASS |
| 4 | `EternitySea` | 永生之海 | 实机日志 | **OFFLINE_READY** | 168 | 1.0000 | 1.0000 | 1.0000 | 0.0033 | PASS |
| 5 | `OtherWorldTwilight` | 彼世逢魔 | 实机日志 | **OFFLINE_READY** | 143 | 0.9650 | 1.0000 | 0.9301 | 0.0198 | PASS |
| 6 | `DailyTrifles` | 每日琐事 | 实机日志 | **OFFLINE_PARTIAL** | 228 | 0.7368 | 0.8793 | 0.7632 | 0.1674 | PASS |
| 7 | `AreaBoss` | 地域鬼王 | 实机日志 | **OFFLINE_READY** | 205 | 0.9122 | 0.9724 | 0.8829 | 0.0423 | PASS |
| 8 | `GoldYoukai` | 金币妖怪 | 实机日志 | **OFFLINE_READY** | 81 | 0.9877 | 1.0000 | 0.9136 | 0.0329 | PASS |
| 9 | `ExperienceYoukai` | 经验妖怪 | 实机日志 | **OFFLINE_READY** | 65 | 0.8769 | 1.0000 | 0.8769 | 0.1049 | PASS |
| 10 | `Nian` | 年兽 | 实机日志 | **OFFLINE_READY** | 70 | 0.7857 | 0.9783 | 0.6571 | 0.0690 | PASS |
| 11 | `TalismanPass` | 花合战 | 实机日志 | **HYBRID_ASSISTED** | 45 | 0.8222 | 0.8222 | 1.0000 | 0.1575 | PASS |
| 12 | `DemonEncounter` | 逢魔之时 | 实机日志 | **OFFLINE_READY** | 227 | 0.7621 | 0.9781 | 0.6035 | 0.0877 | PASS |
| 13 | `Pets` | 小猫咪 | 实机日志 | **OFFLINE_READY** | 55 | 0.8000 | 1.0000 | 0.7455 | 0.1380 | PASS |
| 14 | `SoulsTidy` | 御魂整理 | 实机日志 | **OFFLINE_READY** | 111 | 0.9550 | 0.9550 | 1.0000 | 0.0237 | PASS |
| 15 | `Delegation` | 式神委派 | 实机日志 | **OFFLINE_PARTIAL** | 19 | 0.9474 | 0.9474 | 1.0000 | 0.0486 | PASS |
| 16 | `WantedQuests` | 悬赏封印 | 实机日志 | **OFFLINE_READY** | 287 | 0.9408 | 0.9837 | 0.8537 | 0.0274 | PASS |
| 17 | `Tako` | 石距 | 实机日志 | **OFFLINE_READY** | 91 | 1.0000 | 1.0000 | 0.9890 | 0.0217 | PASS |
| 18 | `BondlingFairyland` | 契灵之境 | 实机日志 | **OFFLINE_READY** | 160 | 0.9437 | 1.0000 | 0.8812 | 0.0271 | PASS |
| 19 | `EvoZone` | 觉醒副本 | 实机日志 | **OFFLINE_READY** | 151 | 0.9404 | 1.0000 | 0.8742 | 0.0362 | PASS |
| 20 | `GoryouRealm` | 御灵之境 | 实机日志 | **OFFLINE_READY** | 63 | 0.8413 | 1.0000 | 0.7778 | 0.0452 | PASS |
| 21 | `Exploration` | 探索 | 实机日志 | **OFFLINE_READY** | 114 | 0.9474 | 1.0000 | 0.8947 | 0.0193 | PASS |
| 22 | `Hyakkiyakou` | 百鬼夜行 | OAS带教蒸馏 | **TEACHER_VERIFIED** | 182 | 1.0000 | 1.0000 | 1.0000 | 0.0002 | PASS |
| 23 | `HeroTest` | 英杰试炼 | 实机日志 | **OFFLINE_READY** | 238 | 0.9286 | 1.0000 | 0.8571 | 0.0703 | PASS |
| 24 | `FindJade` | 寻找协作任务 | 实机日志 | **OFFLINE_READY** | 144 | 1.0000 | 1.0000 | 1.0000 | 0.0053 | PASS |
| 25 | `MemoryScrolls` | 绘卷 | OAS带教蒸馏 | **TEACHER_VERIFIED** | 182 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | PASS |
| 26 | `KekkaiUtilize` | 结界蹭卡 | 实机日志 | **OFFLINE_READY** | 206 | 0.9515 | 0.9945 | 0.8835 | 0.0316 | PASS |
| 27 | `KekkaiActivation` | 结界挂卡 | 实机日志 | **OFFLINE_READY** | 215 | 0.9442 | 0.9846 | 0.9070 | 0.0211 | PASS |
| 28 | `RealmRaid` | 个人突破 | 实机日志 | **OFFLINE_READY** | 311 | 0.8360 | 0.9959 | 0.7910 | 0.0224 | PASS |
| 29 | `RyouToppa` | 寮突破 | 实机日志 | **OFFLINE_READY** | 516 | 0.9302 | 0.9789 | 0.9167 | 0.0275 | PASS |
| 30 | `Dokan` | 道馆 | 实机日志 | **OFFLINE_READY** | 36 | 1.0000 | 1.0000 | 1.0000 | 0.0099 | PASS |
| 31 | `CollectiveMissions` | 集体任务 | 实机日志 | **OFFLINE_PARTIAL** | 36 | 0.8611 | 0.8788 | 0.9167 | 0.1255 | PASS |
| 32 | `Hunt` | 狩猎战 | 实机日志 | **OFFLINE_READY** | 55 | 0.9091 | 0.9787 | 0.8545 | 0.0746 | PASS |
| 33 | `AbyssShadows` | 狭间暗域 | 实机日志 | **OFFLINE_PARTIAL** | 24 | 1.0000 | 1.0000 | 1.0000 | 0.0077 | PASS |
| 34 | `GuildBanquet` | 寮宴会 | 实机日志 | **OFFLINE_PARTIAL** | 10 | 1.0000 | 1.0000 | 1.0000 | 0.0087 | PASS |
| 35 | `DemonRetreat` | 首领退治 | 实机日志 | **HYBRID_ASSISTED** | 11 | 0.7273 | 0.8000 | 0.9091 | 0.2108 | PASS |
| 36 | `TrueOrochi` | 真八岐大蛇 | 实机日志 | **OFFLINE_READY** | 186 | 0.9677 | 1.0000 | 0.9355 | 0.0106 | PASS |
| 37 | `WeeklyPurchase` | 每周购买 | 实机日志 | **OFFLINE_PARTIAL** | 59 | 0.7119 | 0.9444 | 0.6102 | 0.1888 | PASS |
| 38 | `Secret` | 秘闻副本 | 实机日志 | **OFFLINE_READY** | 53 | 0.9057 | 0.9773 | 0.8302 | 0.0526 | PASS |
| 39 | `WeeklyTrifles` | 每周琐事 | 实机日志 | **OFFLINE_PARTIAL** | 85 | 0.8706 | 0.9324 | 0.8706 | 0.0850 | PASS |
| 40 | `MysteryShop` | 神秘商店 | 实机日志 | **OFFLINE_READY** | 36 | 1.0000 | 1.0000 | 1.0000 | 0.0010 | PASS |
| 41 | `Duel` | 斗技 | OAS带教蒸馏 | **TEACHER_VERIFIED** | 182 | 1.0000 | 1.0000 | 1.0000 | 0.0006 | PASS |
| 42 | `Chess` | 百鬼棋局 | 实机日志 | **OFFLINE_PARTIAL** | 969 | 0.7337 | 0.9009 | 0.4582 | 0.0683 | PASS |
| 43 | `DraftDuel` | 协同对弈 | 实机日志 | **HYBRID_ASSISTED** | 213 | 0.7230 | 0.9500 | 0.0000 | 0.0717 | PASS |

## 证据边界与实机灰度说明

- 本报告完成的是**离线独立测试集影子回放、权重完整性、动作安全护栏与 Worker 无输入预检验收**（`execution_dispatched = False`）。
- 离线模仿一致率不等同于实机完整通关证明；实机验收由工作台「任务中心」在人工确认（支持单步确认或开启「自动跑队列」遇错即停）下逐项采集真机终态回执。
