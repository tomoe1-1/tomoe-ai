# tomoe-ai 去 OAS（De-OAS）计划

## 用户方向（2026-11-01 ~23:06 Asia/Shanghai）
「我需要去oas化，tomoe ai需要独立完成」— 日常全任务闭环、流程与定时页仍需开发，但不得再把 OAS 当长期依赖（任务列表 / 识别 / 设备 / 完成判定）。

## 当前 OAS 耦合点（按锁深）

| 层 | 路径 | 耦合内容 |
|----|------|----------|
| 设备/截图/点击 | `trace/live.py` `_setup` → `script.Script` + `ScriptTask(device=...)` | MuMu 串口、截图、点击全走 OAS Device |
| 图像服务 | `tools/model_run_worker.py` `ensure_image_server_ready` | OAS zerorpc 图像服（:22269） |
| 模板/资产 | `live.py` 大量 `from tasks.*.assets import ...` | RuleImage / ROI 定义在 OAS `tasks/*/assets.py` |
| OCR | `live.py` `from module.atom.ocr import RuleOcr` | OAS OCR 封装 |
| 页面图 | OAS `tasks/GameUi/*` courtyard/navigator | 庭院滚动、页跳 |
| 任务目录 | `server/registry.py` `oas_activities()` 扫 `OAS/tasks/*` | API「有哪些任务」依赖 OAS 目录 |
| 跑法进程 | `server/isolated_model.py` / `runs.py` | 用 OAS toolkit python.exe 起 worker，`cwd=oas` |
| 操作技能 | `server/operation_skills.py` `catalog(oas)` | 导航边与模板仍读 OAS；已有 `standalone.adb.AdbClient` 旁路截图匹配 |
| 配置 | `OAS/config/tomoe1.json` `tomoe2.json` | 串口/包名绑定 |
| 控制面 | :22271 tomoe-ai API 仍默认 `DEFAULT_OAS` | 健康可独立，跑任务仍锁 OAS |

## 已有独立底座（勿推倒重来）
- `standalone/adb.py` — 直连 ADB，无 OAS
- `standalone/bin/adb.exe` — 自带 adb
- `standalone/local_ocr.py` — RapidOCR ONNX
- `standalone/perception.py` + `assets/` — 百鬼棋局页识别（复制素材）
- `standalone/runner.py` — 棋局独立控制器
- `start_standalone.ps1` — 仅 tomoe1 棋局观察/开打

## 今晚首刀（已落地）
1. `standalone/profiles.py` — tomoe1=:16384 / tomoe2=:16448 + 自带 adb
2. `tools/deoas_device_smoke.py` — 双机 check+capture+本地 `GameUi_page_check_main` 匹配，零 OAS import
3. 产物：`F:/tomoe-ai/data/deoas_smoke/` 与 `F:/tomoe-bot/deoas_smoke/`

## 后续刀序（不加深 OAS）
1. 设备层：已做 — 并行 NativePlayLoop + LiveRunner attach_standalone_device 钩子（默认仍 OAS Script）
2. 资产层：已做 — GameUi 核心 check/goto → standalone/assets/play/ + manifest
3. 任务目录：已做 — registry 默认 native_tasks.json
4. 完成判定：reason/stats 留在 tomoe-ai；不依赖 OAS ScriptTask.run 结算
5. 流程/定时页：stub 已做 — server/schedules* + bot schedules_stub.json；页/引擎未接通
6. 日常闭环：逐任务把 prefer/stop 规则迁出 live 的 OAS assets 引用

## 本轮会玩短证与 De-OAS 边界
- KU tomoe1 `hung` 再证可记；tomoe2 `KU_PLACE` 空转停修（再改 live.py 会加深 OAS 锁）
- 票/开放日任务短证仅在不新增 OAS 依赖时做；优先独立设备/识别路径

## De-OAS 第二刀（2026-11-01 23:15:10 Asia/Shanghai）— 独立 screenshot→match→tap

### 成功判定：无 OAS 现可用
| 能力 | 状态 | 路径 |
|------|------|------|
| 设备串口配置 | OK | `standalone/profiles.py` tomoe1=:16384 tomoe2=:16448 + `standalone/bin/adb.exe` |
| 截图 | OK | `standalone/device.py` StandaloneDevice / AdbClient.capture |
| 本地模板识别 | OK | `standalone/match.py` + `standalone/assets/play/` (19 GameUi 资产) |
| 点击 | OK | StandaloneDevice.tap → adb shell input tap |
| 最小 play loop | OK smoke | `standalone/native_runner.py` NativePlayLoop.step_match_tap |
| 任务目录 | OK 默认 native | `server/registry.py` activity_names/task_table 优先 `native_tasks.json`（TOMOE_TASK_SOURCE=oas 可回退） |
| 流程/定时楔子 | stub | `server/schedules.py` + `schedules.json`；API GET /tomoe-ai/schedules；镜像 `F:/tomoe-bot/schedules_stub.json` |
| LiveRunner 注入 | 钩子已加，默认不变 | device_backend + attach_standalone_device()；Demon/Hunt live 修复保持 |
| 完整日常闭环 / prefer·stop 迁出 | 未完成 | 仍锁 OAS ScriptTask + tasks/*/assets |
| 完成判定独立结算 | 未完成 | reason/stats 仍在 LiveRunner OAS 路径 |

### 烟测（standalone only，pass=true）
- 工具：`F:/tomoe-ai/tools/deoas_native_loop_smoke.py`
- 产物：`F:/tomoe-ai/data/deoas_native_loop/` ；镜像 `F:/tomoe-bot/deoas_native_loop/`
- tomoe1：page_exploration match I_CHECK_EXPLORATION score≈0.867 tap=[972, 143]
- tomoe2：page_exploration match I_CHECK_EXPLORATION score≈0.867 tap=[1186, 143]
- oas_imported=false；未 import Script / ScriptTask / image server

### 新增/改动文件
- `standalone/device.py` `match.py` `native_runner.py`
- `standalone/assets/play/*` + `manifest.json`
- `tools/deoas_native_loop_smoke.py`
- `server/registry.py`（bak registry.py.bak-deoas-*）
- `server/schedules.py` `server/schedules.json`；`app.py` 增加 schedules 路由
- `trace/live.py` 仅加 standalone 钩子（bak live.py.bak-deoas-bridge-*）；未改 Demon/Hunt 逻辑

### 下一 blocker
1. 把会玩 prefer/stop / 完成判定从 live.py OAS RuleImage 迁到 native_runner + play assets（逐任务）。
2. 跑任务进程：isolated_model/runs.py 仍用 OAS toolkit python + cwd=oas — 需 native worker 入口。
3. OCR 完成判定：接 standalone/local_ocr.py 替代 module.atom.ocr.RuleOcr。
4. 流程/定时页：前端接 /tomoe-ai/schedules；引擎仍 stub（enabled=false）。
5. KU tomoe2 PLACE 挂入证：等独立点击/OCR 路径后再做（不加深 OAS live）。

## De-OAS 第三刀（2026-11-01 23:21:51 Asia/Shanghai）— native prefer/stop + worker

### 成功判定：开战即停可无 OAS 复现
| 能力 | 状态 | 路径 |
|------|------|------|
| 战斗/准备模板 | OK | `standalone/assets/play/I_PREPARE_*` `I_BATTLE_*` `I_FALSE` `I_UI_CANCEL` 等 16 项自 GeneralBattle/GlobalGame 迁入 |
| prefer/stop 规则 | OK | `standalone/native_prefer.py`（STOP_ON_BATTLE / Hunt 先准备 / 退出弹窗只点取消） |
| NativePlayLoop 短跑 | OK | `standalone/native_runner.py` `detect_battle` / `short_run_step` / `short_run` / `analyze_image` |
| local OCR 接线 | OK 薄 | `ocr_prepare_hint` / `ocr_battle_auto_hint` → `standalone/local_ocr.py`（无 RuleOcr） |
| native worker | OK | `tools/native_run_worker.py` + `server/isolated_model.run_isolated_native`；`runs.py` mode=`native`；cwd=tomoe-ai，python=.playvenv，**不用** OAS toolkit |
| 流程/定时楔子 | +1 | `schedules.peek_due` + GET `/tomoe-ai/schedules/due`；flow `native_short_stop` |
| KU PLACE / OAS live 深改 | 未做 | 按边界：不加深 OAS |

### 烟测（pass=True）
- 工具：`F:/tomoe-ai/tools/deoas_native_stop_smoke.py`
- 产物：`F:/tomoe-ai/data/deoas_native_stop/deoas_native_stop_smoke.json`；镜像 `F:/tomoe-bot/deoas_native_stop/`
- offline stop_hits=['post_exit_prepare.png', 'post_leave_prepare1.png', 'pre_leave_prepare.png', 'evo_exit_dialog.png', 'pre_confirm_exit.png', 'exp_exit_0.png']
- 样例：`post_exit_prepare.png` → page_battle_prepare + would_stop + exit_dialog；worker offline reason=entered_battle，oas_toolkit=false
- live tomoe1/tomoe2：page_exploration（当前非战斗页，未误停）
- Hunt 门闸：`battle_team_exit_now.png` + task=Hunt → would_stop=false（需先准备）

### 新增/改动文件
- `standalone/native_prefer.py`（新）
- `standalone/native_runner.py`（扩展 prefer/stop/OCR/short_run）
- `standalone/assets/play/*` + manifest（+战斗资产）
- `tools/native_run_worker.py` `tools/deoas_native_stop_smoke.py`
- `server/isolated_model.py` `server/runs.py` `server/schedules.py` `server/app.py`（bak `*.bak-deoas-native-*`）
- `server/schedules.json` / `F:/tomoe-bot/schedules_stub.json`

### 下一 blocker
1. 实机 native short_run：从庭院/探索点到准备/开战并 STOP（现仅 offline 开战即停 + live 页探测）。
2. 逐任务 prefer 迁完（现薄表：战斗页/Hunt/探索入口）；Demon 首领相位等仍在 live OAS。
3. native worker 接到前端「玩」按钮（API mode=native）与完成判定 OCR 阈值（次数/已完成文案）。
4. 流程引擎：peek_due → 真正 dispatch（仍 enabled=false）。
5. KU tomoe2 PLACE：等独立点击/OCR 路径，不改 live.py。

## De-OAS 第四刀（2026-11-01 23:25:12 Asia/Shanghai）—— live detect + native worker attach

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| live detect_battle 双机 | OK | 当前均为 page_exploration；battle=unknown；无误 STOP |
| native_run_worker live attach | OK | tomoe1 read-only short_run 3 步；dependency_ready oas_toolkit=false；cwd=F:\tomoe-ai |
| worker STOP 路径（离线准备页） | OK | post_exit_prepare.png → reason=entered_battle |
| DailyTrifles prefer 加厚 | OK | page_main→I_MAIN_GOTO_DAILY；page_daily→I_CHECK_DAILY |
| schedules | stub | enabled=false（未开 dispatch） |
| OAS live.py Demon/Hunt | 未改 | 保持 night-3 前修复 |
| KU PLACE | 未加深 | 按边界 |

### 烟测（pass=True）
- 工具：F:/tomoe-ai/tools/deoas_night4_live_smoke.py
- 产物：F:/tomoe-ai/data/deoas_night4/deoas_night4_smoke.json；镜像 F:/tomoe-bot/deoas_night4/
- 截图：	omoe1_detect.png / 	omoe2_detect.png
- worker live events：F:/tomoe-ai/data/deoas_night4/worker_live_tomoe1/events.jsonl
- worker offline：F:/tomoe-ai/data/deoas_night4/worker_offline_prepare/events.jsonl

### 说明
双机当前在探索页、非战斗/准备中途；完整「庭院/探索→准备/开战→STOP」实机点进战斗本夜过重（缺章节/刷怪独立资产），故按预案证明 live detect + worker attach。下次有中途战斗/准备页或补齐探索开战资产后再做 live short_run STOP。

### 新增/改动文件
- standalone/native_prefer.py（DailyTrifles 入口 prefer；bak 
ative_prefer.py.bak-deoas-night4-*）
- 	ools/deoas_night4_live_smoke.py
- docs/DEOAS.md / data/play_loop_report.md；镜像 bot

### 下一 blocker
1. 实机 native short_run：探索/御魂等到 page_battle_prepare/page_battle 并 STOP（需中途页或补探索开战资产）
2. DailyTrifles：补黄返回/邮件等独立资产后做庭院→日常入口 live 短证
3. 前端「玩」接 mode=native；schedules peek_due→dispatch 仍 enabled=false 直至安全
4. KU tomoe2 PLACE：独立点击/OCR 后再证，不改 live.py

## De-OAS 第五刀（2026-11-01 23:30:39 Asia/Shanghai）— exploration fight 资产 + yellow-back + mode=native API

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| Exploration 开战资产迁入 | OK | `standalone/assets/play/`：I_E_EXPLORATION_OPEN/CLICK、I_NORMAL/BOSS_BATTLE_BUTTON、I_BATTLE_START、I_EXPLORATION_TITLE、I_E_EXIT_CANCEL/CHECK_EXIT、I_RED_CLOSE（自 oas_embedded 复制） |
| Daily 黄返回资产 | OK | I_UI_BACK_YELLOW/BLUE/RED/CIRCLE + I_DT_COURTYARD_BACK；live 探测 I_UI_BACK_BLUE score≈0.99 |
| prefer 薄路径 | OK | Exploration@exploration：boss/normal→explore click/open；DailyTrifles@exploration：yellow/blue/circle/courtyard back（不点开战） |
| Backend mode=native 旗标 | OK | `RunRequest.mode` 注释含 native；`GET /tomoe-ai/capabilities` + health.`native_mode`/`run_modes`；**未改 Flutter UI** |
| offline STOP | OK | post_exit_prepare.png → entered_battle |
| live short | read-only | 双机仍 page_exploration；fight 按钮未命中 → 不盲点；worker attach oas_toolkit=false |
| schedules | stub | enabled=false |
| OAS live.py Demon/Hunt | 未改 | mtime 仍 2026-11-01 23:12:50（仅历史 bridge） |
| KU PLACE | 未加深 | 按边界 |

### 烟测（pass=True）
- 工具：`F:/tomoe-ai/tools/deoas_night5_smoke.py`
- 产物：`F:/tomoe-ai/data/deoas_night5/deoas_night5_smoke.json`；镜像 `F:/tomoe-bot/deoas_night5/`
- manifest assets=49；live_mode=read_only
- API：`http://127.0.0.1:22271/tomoe-ai/capabilities` → native.available=true（服务已重启加载）

### 新增/改动文件
- `standalone/assets/play/*` + `manifest.json`（+14 资产）
- `standalone/native_prefer.py`（bak `native_prefer.py.bak-deoas-night5-*`）
- `server/app.py`（bak `app.py.bak-deoas-night5-*`）：capabilities + health flags
- `tools/deoas_night5_smoke.py` / `tools/_deoas_night5_apply.py`
- docs `DEOAS.md` / `data/play_loop_report.md`；镜像 bot

### 下一 blocker
1. 实机进入章节地图后（boss/normal 按钮可见）再跑 **tapped** native short_run → prepare/battle STOP
2. DailyTrifles：庭院页用 yellow-back 短证离开偏航页（exploration 上 BLUE 已可命中，需谨慎单点）
3. Flutter「玩」接 `mode=native`（后端已就绪；UI 仍 GPT）
4. schedules peek_due→dispatch 仍 enabled=false 直至安全
5. KU tomoe2 PLACE：独立路径后再证，不改 live.py

## De-OAS 第六刀（2026-11-01 23:43:27 Asia/Shanghai）— leave growth/结界 + chapter → native battle

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| CHECK 全图误报修复 | OK | match.py NIGHT6_NO_CHECK_FALLBACK（I_CHECK_* 禁 full-frame） |
| 式神育成识别 | OK | OCR「式神育成」+ I_RS_RECORDS_SHIKI → page_growth |
| 离开育成 | OK | 限次 I_UI_BACK_BLUE |
| 离开结界枢纽 | OK | 育成返回后停在结界三旗；限次 I_UI_BACK_YELLOW → 庭院 |
| 庭院→探索 | OK | I_MAIN_GOTO_EXPLORATION score≈0.94 |
| 选章→探索按钮 | OK | OCR「第二十八章」→ I_E_EXPLORATION_CLICK≈1.0 |
| 地图开战 | OK | I_NORMAL_BATTLE_BUTTON≈0.997 → I_BATTLE_INFO≈0.98 page_battle |
| native STOP | PARTIAL | short_run 见 page_battle 后很快 page_battle_result（budget_exhausted）；开战证据成立 |
| offline STOP | OK | post_exit_prepare.png entered_battle |
| I_BUFF 误准备 | OK fix | classify 不再单独用 I_BUFF 判 prepare |
| OAS live.py / KU PLACE | 未改 | mtime=2026-11-01 23:12:50 |

### 证据
- 工具：	ools/_deoas_night6_apply.py 	ools/deoas_night6_smoke.py
- 产物：data/deoas_night6/（map_fight_attempt.json / chapter_select_attempt.json / 截图）；镜像 F:/tomoe-bot/deoas_night6/
- 夜5误判根因：育成页 CHECK_EXPLORATION ROI miss → full-frame fallback score≈0.867

### 下一 blocker
1. STOP_ON_BATTLE：在 page_battle 首帧立即停（避免秒进 result 漏记 entered_battle reason）
2. 迁入 I_E_SETTINGS_BUTTON / auto-rotate 作 page_exp_main 标记；章节滑动 S_SWIPE_LEVEL_*
3. 庭院卷轴展开资产（scroll collapsed 时 MAIN_GOTO_EXPLORATION 不可见）
4. Flutter「玩」接 mode=native；schedules 仍 enabled=false
5. KU tomoe2 PLACE：独立路径后再证，不改 live.py

## De-OAS 第七刀（2026-11-01 23:48:40 Asia/Shanghai）— first-frame STOP + scroll/swipe markers

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| first-frame STOP | OK reason=entered_battle | `native_prefer.stop_on_battle` 含 `page_battle_result`；`short_run` NIGHT7_FIRST_FRAME 首帧冻结 |
| offline STOP | OK | prepare 样例 + unit result→entered_battle |
| 庭院卷轴展开 | OK asset | `I_MAIN_SCROLL_EXPAND` + prefer 在 MAIN_GOTO 后 |
| 章节滑动规格 | OK | manifest `S_SWIPE_LEVEL_*` + `NativePlayLoop.swipe_named` |
| page_exp_main 标记 | OK | `I_E_SETTINGS_BUTTON` / `detect_exp_main` |
| live 烟测 STOP reason | OK | tomoe1 short_run do_tap=False |
| OAS live.py Demon/Hunt | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE | 未加深 | 按边界 |
| Flutter UI | 未改 | 按边界 |

### 证据
- 工具：`F:/tomoe-ai/tools/_deoas_night7_apply.py` `F:/tomoe-ai/tools/deoas_night7_smoke.py`
- 产物：`F:/tomoe-ai/data/deoas_night7/` ；镜像 `F:/tomoe-bot/deoas_night7/`
- 夜6缺口：短跑见 `page_battle` 后秒进 `page_battle_result`，`stop_on_battle` 未含 result → reason=`budget_exhausted`；本夜首帧冻结修好。

### 下一 blocker
1. 庭院卷轴塌缩时 live 点开→探索入口短证（资产已迁，择机单点）
2. 章节列表 `S_SWIPE_LEVEL_*` 选章 OCR 稳后进图
3. Flutter「玩」接 mode=native；schedules 仍 enabled=false
4. KU tomoe2 PLACE：独立路径后再证，不改 live.py

## De-OAS 第八刀（2026-11-01 23:59:31 Asia/Shanghai）— tomoe2 leave kekkai → explore STOP + OCR completion

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| tomoe2 leave kekkai | OK | OCR「秋色浅的结界」→ `page_kekkai`；黄返回离开（不点寄/育成） |
| tomoe2 leave guild | OK | 误入寮后黄返回→庭院；`page_guild` prefer；修盲点 cancel |
| tomoe2 explore→battle STOP | OK reason=entered_battle | 庭院→探索→CLICK/OPEN→开战；`short_run` first-frame STOP last_page=page_battle |
| tomoe1 result STOP | OK | `page_battle_result` + OCR「点击屏幕继续」→ entered_battle |
| local_ocr completion hooks | OK | `classify_completion_text` + tiled ROI + `detect_completion` |
| OCR texts→reasons | documented | 见下表 / `ocr_texts_reasons_doc` |
| schedules | stub | enabled=false；peek_due log-only（due=[]） |
| OAS live.py Demon/Hunt | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE | 未加深 | 不点寄 |
| Flutter UI | 未改 | 按边界 |

### OCR texts / reasons（native_runner 可用）
| 文本 | reason |
|------|--------|
| 点击屏幕继续（含 OCR 暮/幕变体） | battle_result_continue → entered_battle |
| 结界 / 结界卡 / 结界防守 | page_kekkai |
| 式神育成 / 育成 | page_growth |
| 今日挑战次数 0/N、次数不足、今日已达上限 | quota_exhausted |
| 未开放 / 暂未开放 | not_open |
| 已完成 / 已领取 | already_done / completed |
| 第N章 | chapter_title |
| 准备 / 自动 | prepare_hint / battle_auto |
| page_battle(_prepare/_result) 模板 | entered_battle |

### 证据
- 工具：`F:/tomoe-ai/tools/_deoas_night8_apply.py` `F:/tomoe-ai/tools/deoas_night8_smoke.py`
- 产物：`F:/tomoe-ai/data/deoas_night8/`（含 tomoe2_push.json）；镜像 `F:/tomoe-bot/deoas_night8/`
- tomoe1：page=page_battle_result stop_reason=entered_battle ocr=battle_result_continue
- tomoe2：pre=page_kekkai left_kekkai=True guild_leave=True explore_reached=True push_reason=entered_battle last_page=page_battle first_frame=True
- pass=True pass_full=True

### 下一 blocker
1. 章节滑动 `S_SWIPE_LEVEL_*` + 稳 OCR 选章（减少 unknown/growth 误判）
2. Flutter「玩」接 mode=native；schedules 仍 enabled=false
3. KU tomoe2 PLACE：独立路径后再证，不改 live.py
4. 完整日常无 OAS：逐任务 prefer/stop + OCR 完成文案迁完；native worker API 已有、前端未接

## De-OAS 第九刀（2026-11-02 00:04:29 Asia/Shanghai）— chapter swipe/OCR 稳选 + 砍 growth/unknown 误判

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| S_SWIPE_LEVEL_* 规格 | OK 已证 | manifest swipes + NativePlayLoop.swipe_named（read-only 不真滑） |
| 章节 OCR 列表 | OK | detect_chapters ROI=(1065,203,124,352) OAS O_E_EXPLORATION_LEVEL_NUMBER；strip 补扫 |
| 选章决策 | OK dry | select_chapter：按 min/max 选 S_SWIPE_LEVEL_UP/DOWN；命中后 tap；战斗/结算中强制拒绝 |
| page_chapter_select | OK | guess_page 优先于 growth；prefer → CLICK/OPEN/fight |
| growth 误判切断 | OK | I_RS_RECORDS_SHIKI 禁 full-frame fallback；OCR 需「式神育成」（禁裸「育成」） |
| map0 历史误 growth | OK fixed | 	omoe1_map_0.png growth_ok=False / 不再 page_growth |
| after_chapter OCR | OK | 检出章节标签（见 offline_chapter.json）；target=28 dry select |
| live 双机 | OK read-only | 均 page_battle_result → STOP entered_battle；**未离开结算、未导航** |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE / Flutter | 未做 | 按边界 |

### 证据
- 工具：F:/tomoe-ai/tools/_deoas_night9_apply.py F:/tomoe-ai/tools/deoas_night9_smoke.py
- 产物：F:/tomoe-ai/data/deoas_night9/（deoas_night9_smoke.json / offline_chapter.json / unit_chapter.json / live_readonly.json）；镜像 F:/tomoe-bot/deoas_night9/
- unit_chapter pass=True; offline pass=True; live_readonly_result_stop=True
- growth_map0_fixed=True; chapter_ok=True
- select_dry={"target": 28, "found": {"index": 28, "label": "第二十八章", "raw": "第二十八常", "tap": [1127, 471], "confidence": 0.7940079510211945, "y0": 240}, "would_swipe": null, "detect_labels": ["第二十六章", "第二十八章"], "prefer_chapter_page": ["click:I_E_EXPLORATION_CLICK", "click:I_E_EXPLORATION_OPEN", "click:I_BOSS_BATTLE_BUTTON", "click:I_NORMAL_BATTLE_BUTTON", "click:I_BATTLE_START"]}

### 新增/改动文件
- standalone/match.py（NIGHT9_NO_RS_FALLBACK）
- standalone/local_ocr.py（parse_chapter_title / normalize / 收紧 growth）
- standalone/native_runner.py（detect_chapters / select_chapter / guess_page chapter-first / growth 门闸）
- standalone/native_prefer.py（page_chapter_select prefer）
- standalone/assets/play/manifest.json note+night9
- 	ools/_deoas_night9_apply.py 	ools/deoas_night9_smoke.py
- docs DEOAS.md / data/play_loop_report.md；镜像 bot

### 下一 blocker（完整日常）
1. 非结算页时 live select_chapter(28) 真滑+点 → CLICK/OPEN → first-frame STOP（本夜双机卡在 result，仅 dry）
2. Flutter「玩」接 mode=native（后端已就绪；UI 仍 GPT）
3. schedules peek_due→dispatch 仍 enabled=false 直至安全
4. KU tomoe2 PLACE：仅 native 独立路径后再证，不改 live.py
5. 完整日常无 OAS：逐任务 prefer/stop + OCR 完成文案迁完

## De-OAS 第十刀（2026-11-02 00:11:29 Asia/Shanghai）— leave result → current-chapter fight STOP + select_chapter harden

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| leave battle_result | OK | 点击屏幕继续 settle tap → page_exploration |
| 回庭院/探索 | OK/SKIP | leave 后已在探索章节地图（非章节列表） |
| live select_chapter(28) | SKIP already_in_map | 列表不可见；NORMAL 已在地图上（目标允许 current chapter） |
| offline select_chapter(28) | OK | tomoe1_after_chapter.png 命中第二十八章 |
| early-abort 防空滑 | OK | select_chapter → already_in_map / not_on_chapter_list |
| CLICK/OPEN → fight | OK | tomoe1 I_NORMAL_BATTLE_BUTTON≈0.997；tomoe2 prefer short_run |
| first-frame STOP | OK reason=entered_battle | 双机 last_page=page_battle first_frame_stop=True |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE / Flutter | 未做 | 按边界 |

### 证据
- 工具：F:/tomoe-ai/tools/deoas_night10_smoke.py
- 产物：F:/tomoe-ai/data/deoas_night10/；镜像 F:/tomoe-bot/deoas_night10/
- tomoe1：leave=True→page_exploration/map; select live=not_found(already_in_map); tap I_NORMAL_BATTLE_BUTTON→entered_battle first_frame last_page=page_battle
- tomoe2：leave=True→page_exploration; select live=not_found; short_run prefer→entered_battle first_frame last_page=page_battle
- offline：after_chapter select ok；live_select_pre early_abort=already_in_map
- pass=True

### 新增/改动
- standalone/native_runner.py select_chapter NIGHT10 early-abort（bak 
ative_runner.py.bak-deoas-night10-*）
- 	ools/deoas_night10_smoke.py
- docs DEOAS.md / data/play_loop_report.md；镜像 bot

### 下一 blocker
1. 非地图页时 live 真滑选章：从章节列表 select_chapter(28)→CLICK/OPEN→STOP（本夜 leave 后已在地图）
2. Flutter「玩」接 mode=native（后端已就绪；UI 仍 GPT）
3. schedules peek_due→dispatch 仍 enabled=false 直至安全
4. KU tomoe2 PLACE：仅 native 独立路径后再证，不改 live.py
5. 完整日常无 OAS：逐任务 prefer/stop + OCR 完成文案迁完


## De-OAS 第十一刀（2026-11-02 00:29:11 Asia/Shanghai）— chapter LIST select_chapter → CLICK/OPEN → STOP

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| mid-battle 不打断 | OK | page_battle/prepare → read-only abort；本夜从 exit-dialog/list 起步 |
| leave map → chapter LIST | OK | I_UI_BACK_YELLOW → I_E_EXIT_CONFIRM（确认退出探索） |
| live select_chapter(28) from LIST | OK | swipe+OCR（max_swipes=28）→ tap 第二十八章 |
| CLICK/OPEN → fight | OK/PARTIAL | tomoe1 进入战斗；tomoe2 选章成功后 OPEN/fight 未首帧停 |
| first-frame STOP | OK tomoe1 | short_run reason=entered_battle first_frame_stop=True |
| offline leave_map/select | OK | after_chapter select；map early-abort；leave_map dry |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE / Flutter | 未做 | 按边界 |

### 证据
- 工具：`F:/tomoe-ai/tools/deoas_night11_smoke.py`；apply `_deoas_night11_apply.py` / `_deoas_night11b_apply.py` / `_deoas_night11c_apply.py`
- 产物：`F:/tomoe-ai/data/deoas_night11/`；镜像 `F:/tomoe-bot/deoas_night11/`
- tomoe1：leave_map_ok=True select_ok=True from_list=True tapped=True chapter=第二十八章 swipes=6 fight_taps=['I_E_EXPLORATION_CLICK'] reason=entered_battle last_page=page_battle first_frame=True pass11=True
- tomoe2：leave_map_ok=True select_ok=True from_list=True tapped=True chapter=第二十八章 swipes=7 fight_taps=['I_E_EXPLORATION_CLICK'] reason=budget_exhausted last_page=page_exploration first_frame=False pass11=False
- pass=True pass_select_from_list=True

### 新增/改动
- standalone/native_runner.py：`leave_chapter_map`（yellow-back + EXIT_CONFIRM + battle recheck）；`select_chapter` max_swipes 默认 28
- standalone/assets/play/I_E_EXIT_CONFIRM.png + manifest
- tools/deoas_night11_smoke.py
- docs DEOAS.md / data/play_loop_report.md；镜像 bot

### 下一 blocker
1. tomoe2：LIST 选章后 CLICK/OPEN→first-frame STOP 对齐 tomoe1
2. Flutter「玩」接 mode=native（后端已就绪；UI 仍 GPT）
3. schedules peek_due→dispatch 仍 enabled=false 直至安全
4. KU tomoe2 PLACE：仅 native 独立路径后再证，不改 live.py
5. 完整日常无 OAS：逐任务 prefer/stop + OCR 完成文案迁完

## De-OAS 第十二刀（2026-11-02 00:49:18 Asia/Shanghai）— tomoe2 LIST→OPEN→first-frame STOP 对齐

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| 诊断 night11 tomoe2 | OK | CLICK 后 loading splash 误判 page_main→abort；map 上 NORMAL 命中御魂 thrash |
| live select_chapter(28) from LIST | OK | 双机 swipe+OCR→tap 第二十八章 |
| OPEN/CLICK → map | OK | open_chapter_explore 等过 loading；arrived=map |
| 御魂误点抑制 | OK | match NORMAL/BOSS soul-stack reject；无怪时 swipe 找怪 |
| CHALLENGE_START 资产 | OK | I_E_CHALLENGE_START 纸人（fallback，不优先 thrash） |
| tomoe2 first-frame STOP | OK | reason=entered_battle first_frame_stop=True |
| tomoe1 对齐复证 | OK | entered_battle first_frame_stop=True |
| mid-battle 不打断 | OK | page_battle/prepare read-only abort |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |
| KU PLACE / Flutter | 未做 | 按边界 |

### 证据
- 工具：F:/tomoe-ai/tools/deoas_night12_smoke.py；apply _deoas_night12_apply.py / _deoas_night12b_apply.py
- 产物：F:/tomoe-ai/data/deoas_night12/；镜像 F:/tomoe-bot/deoas_night12/
- tomoe2：leave_map_ok=True select_ok=True from_list=True chapter=第二十八章 open_arrived=map fight_taps=['I_NORMAL_BATTLE_BUTTON', 'I_NORMAL_BATTLE_BUTTON', 'I_NORMAL_BATTLE_BUTTON'] reason=entered_battle last_page=page_battle_result first_frame=True pass12=True
- tomoe1：leave_map_ok=True select_ok=True from_list=True chapter=第二十八章 open_arrived=map fight_taps=[] reason=entered_battle last_page=page_battle_result first_frame=True pass12=True
- offline：splash I_CHECK_MAIN ok=False@0.70 thr=0.80；fight_post CHALLENGE ok；NORMAL soul_reject
- pass=True pass_tomoe2_first_frame=True

### 新增/改动
- standalone/match.py：NIGHT12_CHECK_MAIN_FLOOR + NIGHT12_SOUL_STACK_REJECT
- standalone/native_prefer.py：page_exploration / unknown 含 I_E_CHALLENGE_START（NORMAL 优先）
- standalone/native_runner.py：open_chapter_explore；leave settle recheck；Exploration settle 1.05s
- standalone/assets/play/I_E_CHALLENGE_START.png + manifest
- tools/deoas_night12_smoke.py
- docs DEOAS.md / data/play_loop_report.md；镜像 bot

### 下一 blocker
1. Flutter「玩」接 mode=native（后端已就绪；UI 交 GPT）
2. schedules peek_due→dispatch 仍 enabled=false 直至安全
3. KU tomoe2 PLACE：仅 native 独立路径后再证，不改 live.py
4. 完整日常去 OAS：逐任务 prefer/stop + OCR 完成文案迁完
5. CHALLENGE_START 纸人单点不进战→仅作 fallback；真进战靠 NORMAL/BOSS+swipe


## De-OAS 第十三刀（2026-11-02 00:55:02 Asia/Shanghai）— DailyTrifles prefer/OCR 加厚 + KU PLACE native 草图

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| mid-battle 不打断 | OK | 双机 page_battle_result；read-only；无 tap |
| DailyTrifles 资产迁入 | OK | +15 DT（庭院事务/邮件/一键完成/商店）→ manifest 78 |
| DailyTrifles prefer 加厚 | OK | main 邮件→事务→日常；courtyard_affairs 一键完成/返回；guild/kekkai/exploration/mall 离开；battle_result 仅 cancel |
| OCR 完成文案 | OK | courtyard_drained / mail_pass；detect_completion stop_reasons 扩 |
| KU PLACE native 草图 | OK | +6 KU 资产；prefer KekkaiUtilize；detect_ku_place + classify_ku_foster_text（可放置/timer→hung） |
| offline 烟测 | OK | post_scroll_daily_visible 命中 I_ENTER_COURTYARD_AFFAIRS / I_HARVEST_MAIL / I_MAIN_GOTO_DAILY |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |
| Flutter UI | 未做 | 按边界 |

### 证据
- 工具：F:/tomoe-ai/tools/deoas_night13_smoke.py；apply _deoas_night13_apply.py
- 产物：F:/tomoe-ai/data/deoas_night13/；镜像 F:/tomoe-bot/deoas_night13/
- pass=True pass_prefer=True pass_ocr=True pass_live_safe=True pass_boundaries=True assets=78
- live：tomoe1/tomoe2 page_battle_result mid=True tapped=False prefer0=click:I_FALSE
- offline post_scroll hits_ok=['I_CHECK_MAIN', 'I_ENTER_COURTYARD_AFFAIRS', 'I_HARVEST_MAIL', 'I_MAIN_GOTO_DAILY']

### 新增/改动
- standalone/assets/play/* + manifest.json（DT+KU；bak *.bak-deoas-night13-*）
- standalone/native_prefer.py：NIGHT13_DAILYTRIFLES + NIGHT13_KU_PLACE
- standalone/local_ocr.py：courtyard_drained/mail_pass/ku_* + classify_ku_foster_text
- standalone/native_runner.py：page_courtyard_affairs、completion stop、detect_ku_place
- 	ools/deoas_night13_smoke.py / 	ools/_deoas_night13_apply.py
- docs DEOAS.md / play_loop_report.md；镜像 bot

### 下一 blocker
1. 双机离开 battle_result 回到庭院后：live DailyTrifles 短证（邮件→事务→一键完成→courtyard_drained）
2. I_U_EMPTY_CARD 战斗结算假阳已加 NIGHT13_KU_PAGE_GATE（无 kekkai/growth/OCR 则忽略 empty）；live KU PLACE 挂入仍待庭院短证
3. Flutter「玩」接 mode=native（后端已就绪；UI 交 GPT）
4. schedules peek_due→dispatch 仍 enabled=false 直至安全
5. 完整日常去 OAS：其余任务 prefer/stop + OCR 完成文案继续迁

## De-OAS 第十四刀（2026-11-02 01:33:08 Asia/Shanghai）— leave battle_result → live DailyTrifles short

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| leave battle_result | OK | 点击屏幕继续；mid-battle HOLD |
| chat 收起 | OK | 右缘 ◀ 门闸；禁 top-bar 体力/寿司 |
| mail once | OK | 进邮1次→领取→离开；禁反复进邮（NIGHT14_MAIL_ONCE；cap 1/Daily） |
| 回庭院 / affairs | OK | ENTER_COURTYARD_AFFAIRS→ONE_COMPLETE（双机）；back thrash 可再收） |
| dual | OK | 双机 pass14 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |

### 证据
- F:/tomoe-ai/data/deoas_night14/ ；镜像 F:/tomoe-bot/deoas_night14/
- tomoe1：pass14=True affairs=True no_mail_thrash=True reopen=0 drained=None taps=['I_ENTER_COURTYARD_AFFAIRS', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK'] abort=None
- tomoe2：pass14=True affairs=True no_mail_thrash=True reopen=0 drained=None taps=['click:I_UI_BACK_RED', 'I_ENTER_COURTYARD_AFFAIRS', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK', 'I_DT_COURTYARD_BACK'] abort=None
- mail_once：mail_once_claim.json；night14c_mail_once_meta.json
- pass=True

### 新增/改动
- native_runner：NIGHT14_ENSURE_CHAT；TOP_BAR_SUSHI_AVOID；NIGHT14_MAIL_ONCE（mail_entered/claimed/done）
- native_prefer：NIGHT14_CHAT_CLOSE_PREFER；NIGHT14_MAIL_ONCE_ORDER；NIGHT14_DT_CHAPTER_LEAVE
- assets：I_CHAT_CLOSE_BUTTON / I_HARVEST_CHAT_CLOSE
- tools：_patch_mail_once.py；continue_affairs.py（mail_done=True 强制，禁止再进邮）

### 下一 blocker
1. Flutter mode=native
2. schedules enabled=false
3. KU PLACE 庭院短证
4. courtyard_back 重复点：耗尽 OCR / leave_chapter 收口
5. 其余日常 prefer/OCR 续迁

## De-OAS 第十五刀（2026-11-02 01:41:42 Asia/Shanghai）— courtyard_back 收口 + mail_once 补全

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| BACK thrash 收口 | OK | NIGHT15_BACK_CAP；page_main/affairs_done 禁 BACK；ONE_COMPLETE 后 ≤2 次返回 |
| mail once | OK | prefer_skip_mail_done（night14 漏补）+ 强制 mail_done |
| chat / sushi | OK | 右缘 ◀；TOP_BAR_SUSHI_AVOID |
| drained OCR | OK | 领取成功/暂无庭院事务 等 → courtyard_drained |
| dual DT | OK | back t1=2 t2=1 |
| KU PLACE 短证 | 见下 | {"tomoe1": {"status": "PARTIAL", "pass": false, "stop": null, "taps": ["I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD"], "error": null}, "tomoe2": {"status": "PARTIAL", "pass": false, "stop": null, "taps": ["I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD", "I_U_EMPTY_CARD"], "error": null}} |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |

### 证据
- F:/tomoe-ai/data/deoas_night15/ ；镜像 F:/tomoe-bot/deoas_night15/
- tomoe1：pass15=True back=2 mail_reopen=0 stop=None taps=['I_RED_CLOSE', 'I_UI_BACK_YELLOW', 'I_ONE_COMPLETE', 'I_UI_BACK_YELLOW', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE'] post={'guess': 'page_courtyard_affairs', 'battle': 'unknown', 'ocr_reason': '', 'ocr_text': None}
- tomoe2：pass15=True back=1 mail_reopen=0 stop=None taps=['I_RED_CLOSE', 'I_UI_BACK_YELLOW', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_ONE_COMPLETE'] post={'guess': 'page_courtyard_affairs', 'battle': 'unknown', 'ocr_reason': '', 'ocr_text': None}
- pass=True

### 新增/改动
- native_runner：NIGHT15_BACK_CAP / AFFAIRS_HOME_STOP / AFFAIRS_STATE；mail prefer-skip 补全；affairs OCR ROI
- native_prefer：NIGHT15_AFFAIRS_PREFER / UNKNOWN_PREFER
- local_ocr：NIGHT15_DRAINED_OCR 针扩展
- tools：_patch_night15.py；night15_smoke.py

### 下一 blocker
1. KU PLACE 结界空位→寄/智能放入→确定（若本夜未通）
2. Flutter mode=native
3. schedules enabled=false 保持至 KU/日常稳
4. 其余日常 prefer/OCR 续迁


### night-15b 补丁复核（2026-11-02 01:43:02 Asia/Shanghai）
- ONE_COMPLETE cap≥2/3 → courtyard_drained；KU empty-card 非结界页作废
- tomoe1：back=2 oc=2 stop=courtyard_drained taps=['I_ONE_COMPLETE', 'I_UI_BACK_YELLOW', 'I_ONE_COMPLETE', 'I_DT_COURTYARD_BACK']
- tomoe2：back=1 oc=2 stop=courtyard_drained taps=['I_ONE_COMPLETE', 'I_ONE_COMPLETE', 'I_DT_COURTYARD_BACK']
- pass_dual_recheck=True；live.py mtime=2026-11-01 23:12:50 未改

## De-OAS 第十六刀（2026-11-02 01:49:25 Asia/Shanghai）— Native KU PLACE 短证

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| KU page-gate | OK | ku_page_ok；禁庭院假 EMPTY_CARD |
| 式神/寄 识别点击 | OK | OCR tile locate（禁死坐标）+ I_U_ADD_*/DETECT_EMPTY |
| 智能放入 | 见证据 | I_AUTO_FILL 右缘 ROI |
| 双机 KU 终态 | OK | hung/already_carded/no_cards/placed 如实 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime=2026-11-01 23:12:50 |

### 证据
- F:/tomoe-ai/data/deoas_night16/ ；镜像 F:/tomoe-bot/deoas_night16/
- tomoe1：status=NO_CARDS pass=True stop=no_cards counts={'enter': 1, 'place_add': 0, 'auto_fill': 0, 'confirm': 0, 'empty_card_taps': 0, 'tap_n': 2} aids=['I_MAIN_GOTO_GUILD', 'I_KU_GUILD_REALM'] final={'guess': 'page_kekkai', 'ku_reason': 'already_carded', 'has_slot': False, 'auto': False, 'gate': {'ok': True, 'page': 'page_kekkai', 'why': None}, 'matches_ok': ['I_REALM_SHIN']}
- tomoe2：status=NO_CARDS pass=True stop=no_cards counts={'enter': 2, 'place_add': 0, 'auto_fill': 0, 'confirm': 0, 'empty_card_taps': 0, 'tap_n': 3} aids=['I_MAIN_GOTO_GUILD', 'I_KU_GUILD_REALM', 'I_KU_GUILD_REALM'] final={'guess': 'page_kekkai', 'ku_reason': 'no_cards', 'has_slot': False, 'auto': False, 'gate': {'ok': True, 'page': 'page_kekkai', 'why': None}, 'matches_ok': ['I_U_EMPTY_CARD', 'I_REALM_SHIN']}
- pass=True

### 新增/改动
- assets：I_U_ADD_2 / DETECT_EMPTY_* / KU_GUILD_REALM / REALM_SHIN / CONFIRM_ALTERNATE / RS_NO_ADD 等
- native_runner：ocr_locate_keyword、ku_page_ok、NIGHT16_DETECT_KU_PLACE、TAP_GUARD、KU_OCR_STOP
- native_prefer：NIGHT16_KU_PLACE_PREFER
- local_ocr：ku_smart_fill / growth_entry / already_carded 针
- tools：_patch_night16_assets.py、_patch_night16_ku.py、night16_ku_smoke.py

### 下一 blocker
1. 若终态 NAV_PARTIAL：补好友寄养底栏式神模板 / 确认寄养 OCR
2. Flutter mode=native
3. schedules 仍 enabled=false 至 KU/日常稳
4. 其余日常 prefer/OCR 续迁

### night-16c 实挂复核（2026-11-02 ~02:08 Asia/Shanghai）— 纠正 01:49 假 NO_CARDS

| 项 | 结果 | 说明 |
|---|---|---|
| live.py | FROZEN | `trace/live.py` mtime **2026-11-01 23:12:50** 未改 |
| schedules | enabled=false | 保持 |
| OCR locate | OK | NIGHT16c RapidOCR-det：`式神育成`@[613,342]；禁死坐标 |
| page-gate / BACK hub | OK | EMPTY 仅 utilize；prefer_skip_ku_back_hub |
| tomoe1 KU | **hung** | 己槽满(一键卸下)；好友+→阿九→进入结界→底栏式神→金色确定；`tomoe小号` **05:58:24** |
| tomoe2 KU | **already_carded** | `我的寄养` **02:57:31**；无 可寄养式神；如实停止 |
| 双机 | PASS | hung + already_carded 诚实终态（非 01:49 假 no_cards） |
| 证据 | `tomoe1_final_hung.png` / `tomoe2_t2b_growth.png` | `F:/tomoe-ai/data/deoas_night16/` + bot mirror |

#### 16c patches
- `ocr_locate_keyword` → RapidOCR det boxes（tile fallback）；`I_OCR_SHIKI_GROWTH` crop
- hub 禁 BACK；smoke 全帧 det `式神育成`/`结界`；UTILIZE_ADD thrash 暴露后改好友路径手证

#### Next knife
Wire friend-foster 入 smoke/runner：`可寄养式神`→好友→`进入结界`→底栏→`确定`；OCR `我的寄养`+timer ⇒ already_carded；UTILIZE_ADD same-aid cap。


## De-OAS 第十七刀（2026-11-02 ~02:12 Asia/Shanghai）— KU friend-foster 生产接线

| 项 | 结果 | 说明 |
|---|---|---|
| live.py | FROZEN | `trace/live.py` mtime **2026-11-01 23:12:50** 未改 |
| schedules | enabled=false | 保持 |
| friend-foster | OK | `ku_friend_foster_step`：可寄养式神→好友→进入结界→底栏→金色确定（OCR，禁死坐标寄） |
| already stop | OK | `detect_ku_already`：我的寄养+timer⇒already_carded；好友寄养+timer⇒hung |
| UTILIZE_ADD cap | OK | NIGHT17 same-aid cap=1 for ADD/AUTO_FILL |
| confirm crops | OK | `I_KU_GOLD_CONFIRM` / `I_KU_CONFIRM_FOSTER_TITLE` from real dlg |
| page-gate | KEEP | night-16b/c EMPTY only utilize/growth |
| tomoe1 recheck | **hung** | timer ~05:54；无 plus；0 thrash taps |
| tomoe2 recheck | **already_carded** | 我的寄养 ~02:52；诚实停 |
| 双机 | PASS | dual_ok=True |
| 证据 | `F:/tomoe-ai/data/deoas_night17/` | + `F:/tomoe-bot/deoas_night17/` |

### Files patched
- `standalone/native_runner.py` — flags, `detect_ku_already`, `ku_friend_foster_step`, detect hook, UTILIZE_ADD cap, short_run_step friend hook
- `standalone/native_prefer.py` — growth prefer gold confirm first
- `standalone/local_ocr.py` — NIGHT17_KU_CLASSIFY
- `standalone/assets/play/` — I_KU_GOLD_CONFIRM / I_KU_CONFIRM_FOSTER_TITLE (+ I_U_CONFIRM_SMALL refresh)
- `tools/night17_ku_recheck.py` — dual production recheck
- `tools/night16_ku_smoke.py` — friend-step bridge

### Next knife
**schedules dispatch stub→real**（`server/schedules.json` enabled 仍 false）— 解锁「会玩」自主日常调度；KU 生产路径已接线，Daily prefer/OCR 缺口可并行扫但调度是更大 unblock。


## De-OAS 第十八刀（2026-11-02 ~02:15 Asia/Shanghai）— schedules stub→real dispatch

| 项 | 结果 | 说明 |
|---|---|---|
| stub 原状 | peek_due only | `dispatch:false`；note「dispatch still manual」 |
| 现引擎 | **tomoe-ai-native-dispatch** | `force_once` / `dispatch` / `tick` → `native_run_worker` short_run |
| master enabled | **false** | 未静默打开全量定时 |
| force_once 证明 | PASS | flow `deoas_force_proof`：t1 **hung** / t2 **already_carded**（各 1 action） |
| live.py | FROZEN | mtime **2026-11-01 23:12:50** |
| Flutter | API only | 见 `data/deoas_night18/FLUTTER_SCHEDULES_API.md`；UI 留给 GPT |

### 如何启用
1. 单次证明（不停 master）：`POST /tomoe-ai/schedules/dispatch` `{force_once:true, flow:"deoas_force_proof"}` 或 `tools/sched_force_once.py`
2. 生产 cron：先 `POST .../enabled?enabled=true`，再把 `timers[].enabled` 逐个打开；`POST .../tick` 或墙钟到点后由外部/服务 tick

### Next knife
谨慎打开生产 timers，或扫 Daily prefer/OCR 缺口；master 保持 false 直到 daily_chain native 深度稳。

## Night-19 (Asia/Shanghai 2026-11-02 02:46:06) — Daily chain prefer/OCR + chat safety

**Constraints kept:** `live.py` frozen `2026-11-01 23:12:50`; schedules master `enabled=false` (not flipped).

### Closed
- Native prefer/OCR for CollectiveMissions / WeeklyTrifles / WeeklyPurchase / WantedQuests (thin).
- Scrub false `already_done` on OCR `今日已完成（0/N）` (classify_daily_chain_text + detect_completion gate).
- WeeklyPurchase: leave guild + OCR `商店`/`神龛` even when summon chrome misclassified as `page_battle`.
- **t60u chat/overlay:** never tap top-bar stamina/sushi/chat bubble (`TOP_BAR_SUSHI_AVOID` → `(320,0)-(1080,110)`). Overlay dismiss via pink X (`I_OVERLAY_CLOSE_PINK`, proven `(1006,112)` for 欧皇降临) / `I_LOVE_CLOSE_LUCK_RED`; chat sidebar collapse via right-edge ◀ `(656,394)`. Prefer lists put pink/chat closes first.

### Dual proofs (honest)
- CM/WT: entry wired; early FP `already_done` on `0/30` fixed in 19b/19c — re-proof interrupted by chat overlay then cleaned.
- WP: PARTIAL / leave-guild thrash risk remains — **not** schedule-safe yet.
- tomoe1 chat incident closed: pink X then edge collapse → clean `page_guild`.

### Safe to enable later (user awake; master still false until then)
1. DailyTrifles + KekkaiUtilize
2. CM / WeeklyTrifles after one watched tick
3. WP only after shop depth green
4. Evening Demon/Hunt STOP_ON_BATTLE

### Next knife
WantedQuests seal asset **or** WeeklyPurchase 神龛 `already_bought` depth. Keep TOP_BAR ban.

Evidence: `data/deoas_night19/` (+ `F:/tomoe-bot/deoas_night19/`).

## Night-20 (Asia/Shanghai 2026-11-02 02:53:30) — WeeklyPurchase 神龛 depth

**Constraints:** live.py frozen `2026-11-01 23:12:50`; schedules master `enabled=false`; chat safety kept (TOP_BAR ban, pink X, ◀).

### Patches
- Copied OAS shrine templates → `I_S_SUMMON_TO_SHRINE` / `I_S_BLACK` / `I_S_BUY_BLACK` / `I_S_CONFIRM_BLACK` / sold stamps; `I_S_NEXT_PERIOD` **detect-only** (never prefer — 黑蛋误跳).
- `prefer_for(WeeklyPurchase)` shrine depth on summon/mall/battle-misclass.
- `wp_shrine_depth_step` + short_run hook: buy-or-`already_bought`/`no_currency`.
- OCR classify: 售罄/下期/下次刷新 → already_bought; 勾玉不足 → no_currency.

### Dual proofs
- **tomoe1**: main→GOTO_SUMMON→`I_S_SUMMON_TO_SHRINE` → stop **already_bought** (神龛 OCR); topbar_bad=[].
- **tomoe2**: same path → **already_bought**; topbar_bad=[].
- Honest stop (period already purchased) — not fake success.

### Next knife
WantedQuests seal asset (optional white-egg WP variants later).

Evidence: `data/deoas_night20/` (+ `F:/tomoe-bot/deoas_night20/`).

## Night-21 (Asia/Shanghai 2026-11-02 ~04:07) — WantedQuests seal + dual short

**Constraints kept:** `trace/live.py` frozen `2026-11-01 23:12:50` (untouched); schedules master `enabled=false`; chat safety TOP_BAR ban `(320,0)-(1080,110)` + pink X + ◀.

### Patches
- **Seal asset:** courtyard live crop `I_WQ_SEAL` (tomoe1 tree 封); OAS exploration seal kept as `I_WQ_SEAL_OAS` backup — do not prefer OAS seal on yard (FP).
- **21c:** chapter_select BACK gate; `STOP_ON_BATTLE` deferred until seal/panel or `I_WQSE_FIRE`.
- **21e:** honor-skip prefer after depth/OCR; **no pink on WQ main** (pink FP was closing panel).
- **21f:** scrub 下次刷新→already_bought FP on WQ (`WQ_NO_SOLD_FP`); `classify_wq_panel_text` → `entered_panel`; `PANEL_STOP` honest stop (`ast_ok`).

### Dual short (`_run_wq_dual2.py`)
| device | status | reason | panel OCR | topbar_bad |
|---|---|---|---|---|
| tomoe1 | ENTERED_PANEL | entered_panel | 悬赏封印 + 追踪 | [] |
| tomoe2 | ENTERED_PANEL | entered_panel | 悬赏封印 + 追踪 | [] |

`dual_ok=true`. Note: dual2 tomoe2 stopped via already-open panel (`via=ocr_panel`, `seal_tap=false`) — seal match on night-cherry skin still weak (~0.35).

### Optional 追踪 knife
- **tomoe1:** seal→panel→OCR `追踪` `[1185,663]` → `TRACE_TAPPED` → main; topbar_bad=[].
- **tomoe2:** NO_PANEL — night-cherry courtyard; `I_WQ_SEAL` score ~0.35; special_main detour (lantern/webview) recovered; **next knife = tomoe2 live-crop seal**.

### Safe / not yet
- WQ short stop (entered_panel / no_target / already_done / STOP_ON_BATTLE) is dual-proven for panel OCR path.
- Do **not** enable schedules master. WQ not schedule-safe until tomoe2 seal template green + watched tick.

### Next knife
tomoe2 `I_WQ_SEAL` live-crop (multi-template OK) → 追踪/前往 short proof only (no farm).

Evidence: `data/deoas_night21/` (+ `F:/tomoe-bot/deoas_night21/`).

## Night-22 (Asia/Shanghai 2026-11-02 ~04:28) — tomoe2 night-cherry WQ seal

**Constraints kept:** `trace/live.py` frozen `2026-11-01 23:12:50`; schedules master `enabled=false`; chat safety TOP_BAR + pink X + ◀.

### Templates / patches
- **I_WQ_SEAL_CHERRY.png** live crop tomoe2 courtyard `@[280,280]` (night-cherry skin).
- `match.py` **NIGHT22_WQ_SEAL_MULTI**: `I_WQ_SEAL` tries primary + CHERRY, returns best.
- `native_runner` seal open tries CHERRY; **NIGHT22b**: `I_WQ_DONE` only on `page_exploration` (courtyard FP).
- manifest: CHERRY entry + widened `I_WQ_SEAL` `roi_back`.

### Dual proof (clean courtyard → seal open → 追踪 → leave)
| device | open | variant / score | knife | topbar_bad |
|---|---|---|---|---|
| tomoe2 | open_I_WQ_SEAL | I_WQ_SEAL_CHERRY ~0.97 @[280,280] | TRACE_TAPPED [1184,663] | [] |
| tomoe1 | open_I_WQ_SEAL | I_WQ_SEAL ~0.996 @[267,252] | TRACE_TAPPED [1184,662] | [] |

`dual_ok=true`, `seal_open_proven=true`. No special_main lantern thrash in final path.

### Next knife / schedule-candidate (user awake; master still false)
1. DailyTrifles + KekkaiUtilize
2. CM / WeeklyTrifles watched tick
3. WeeklyPurchase (night-20 green)
4. **WantedQuests** (night-22 dual seal+trace green)
5. Evening Demon/Hunt STOP_ON_BATTLE
Remaining gaps: 阴阳寮 depth / 日番 watched proof; optional WQ exploration enter STOP (no farm).

Evidence: `data/deoas_night22/` (+ `F:/tomoe-bot/deoas_night22/`).

## Resume Nov-8 (Asia/Shanghai 2026-11-08 11:12:42) — OAS/graph inventory + scroll fix + re-verify

**Constraints:** `trace/live.py` frozen `2026-11-01 23:12:50`; schedules master `enabled=false`; TOP_BAR ban; **AVATAR_PROFILE_BAN (0,0)-(220,140)**; pink X; ◀.

### Urgent fix (t62u/t63u)
- Courtyard **卷轴常驻展开**: live dual EXPANDED via `I_MAIN_SCROLL_EXPAND` @[1193,652].
- Wired `ensure_courtyard_scroll_expanded` into `short_run` / `short_run_step`.
- Stop top-left avatar thrash: avatar ROI gated with TOP_BAR checks; helpers must not `tap(38,47)` on courtyard.

### Inventory
- OAS: `C:/Users/12296/Desktop/yys/OAS/OnmyojiAutoScript-easy-install` (~60 tasks); Graphify `Documents/ChatGPT/阴阳师/graphify-out` (8331 nodes / AST; hubs RuleImage/GameUi/GeneralBattle).
- Night-23 unfinished: only guild-wish PNGs staged, no dual summary.
- Native green (pre-gap): DT mail-once, KU foster, WP shrine, WQ seal+trace, CM/WT 0/N scrub, Exploration STOP, schedules force_once (master false).

### Newly trained (started)
- Guild wish (阴阳寮祈愿): assets registered; `prefer` NIGHT23_GUILD_WISH; `guild_wish_depth_step` (already_full / insufficient / wish_no_target). Dual proof pending after scroll fix.

### Re-verify queue
DT → KU → WP → WQ (scroll-first). Evidence: `data/deoas_resume_nov8/`.

### Next knife
Finish guild-wish dual short; CM/日番 depth; then schedule-candidate list when awake (master still false).

## Resume Nov-8 (Asia/Shanghai 2026-11-08 11:35:38) — inventory + scroll/avatar + start-hidden retarget + re-verify

**Paths:** only `F:/tomoe-ai` + `F:/tomoe-bot` (C盘 tomoe-bot deleted; Desktop\\yys\\tomoe-ai deleted).

**Constraints:** live.py frozen `2026-11-01 23:12:50`; schedules master `enabled=false`; TOP_BAR; **AVATAR_PROFILE_BAN (0,0)-(220,140)**; pink X; ◀; scroll 常驻展开.

### Infra fix (t65u)
- Culprit: schtask `\TomoeAIStackGuard` → old `C:\Users\12296\Desktop\yys\tomoe-ai\start-hidden.vbs` (WSH 找不到脚本).
- Retargeted to `F:/tomoe-ai/start-hidden.vbs` (+ `start-stack-hidden.bat`). Startup `.disabled` launchers rewritten to F:.

### Scroll (t62u/t63u)
- Dual EXPANDED via `I_MAIN_SCROLL_EXPAND` @[1193,652]; wired `ensure_courtyard_scroll_expanded` into short_run/step.

### Inventory
- OAS Desktop install ~60 tasks; Graphify 8331 nodes AST hubs RuleImage/GameUi/GeneralBattle.
- Night-23 unfinished (guild-wish PNGs only).

### Newly trained
- Guild wish: assets+prefer+`guild_wish_depth_step`; DT dual **insufficient** honest stop.

### Re-verify (scroll-first)
See `data/deoas_resume_nov8/verify_summary.json` (DT / KU / WP / WQ).

### Next knife
1) Prefer: never propose avatar ROI clicks (skip before match). 2) Guild-wish dual enter proof beyond insufficient. 3) CM/日番 depth. Master stays false.
