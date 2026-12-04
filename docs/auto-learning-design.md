# 新活动自动学习闭环 — 技术方案

> 目标：让阴阳师出现新活动/新副本时，系统能「发现 → 理解 → 探索 → 学习 → 注册 → 验证」自动推进。
> 训练主线：**液态神经网络 Liquid / CfC（ncps）**，MLP/GRU 仅作对照（用户 2026-11-24 明确）。
> 本文基于对 F 盘当前代码与 GROK 旧作（Desktop 副本）的实测评估，路线按「可运行」分阶段。

---

## 0. 结论先行

当前系统在**已知任务的受控执行、安全护栏、回执验证、离线训练飞轮**上扎实；但「自动学习新活动」的核心闭环是断的：

1. **发现层缺失**：页面识别是 15 类闭集分类器（`vision/page_classes.json`），低置信度被当兜底丢弃，没有「未知页」事件。
2. **教学→执行被冻结**：`server/runs.py:90-91` 的 `start_skill()` 首行 `raise PermissionError`，技能永远拿不到实机证据。
3. **训练只认预定义白名单**：`autotrain` 的 `training_tasks` 是 35 个手工任务，8 个卡在 `needs_data`，新任务没有数据入口。
4. **注册不可写**：任务表是只读静态 JSON，没有 `POST /tomoe-ai/tasks`，即使学会新任务前端也看不到。
5. **回执有口子（GROK 已修）**：F 盘 `completion.py` 为 v2，GROK 是 v5（terminal done 校验 + 清理边界），F 盘缺 cleanup/terminal 链。

GROK 旧作里可直接拿来补齐 2/5 的件：`cleanup_authority.py`、`cleanup_evidence.py`、`worker_cleanup.py`、`worker_terminal.py`、`completion.py(v5)`、新版 `model_run_worker.py` + `isolated_model.py`。**注意：completion v5 必须与 worker/terminal 链成组原子升级，单独替换会语义错位。**

---

## 1. 六环节现状与改造映射

| 环节 | 现状 | 关键证据 | 改造 |
|---|---|---|---|
| ① 发现 | 无 | `trace/vision_page.py:115-127` 低置信归 `symbolic_wins`；`semantic_navigation.py:12` 拒绝「副本/挑战」词 | **新增 discovery.py**（阶段一） |
| ② 理解 | 极窄，仅两步导航 | `semantic_navigation.py:6,17-45` 强制唯一意图 `navigation_roundtrip` | 扩展结构化 ScreenParser（阶段三） |
| ③ 探索 | 护栏强、探索缺 | `trace/live.py:2069-2080` 硬编码禁充值/抽卡；`native_run_worker.py` 支持 `--read-only/--no-tap` | 抽象 action_policy + 只读探索器（阶段三） |
| ④ 学习 | 飞轮成熟、只认白名单 | `tools/autotrain.py:381-440`；`autotrain_status.json:31-66` 35 任务白名单；CfC 默认、shadow-only | bootstrap-new-task 模式（阶段四） |
| ⑤ 注册 | 只读 | `server/app.py:212-217` 仅 GET；无写入端点 | `POST /tomoe-ai/tasks`（阶段四） |
| ⑥ 验证 | 已知任务严谨、新任务无灰度 | `completion.py` v2；`replay.py:41-50` 新任务返回 `no logged data` | cleanup/terminal 链 + canary（阶段二/五） |

---

## 2. 总体架构

```
实机/模拟器 (OAS 22270)
        │ 截图 PNG（只读）
        ▼
[阶段一] discovery.py  ── OOD 判定 ──► data/discovery/candidates.jsonl
        │ 人工确认新类 / 自动打标
        ▼
[阶段三] explorer (--read-only/--no-tap) ──► trajectory.jsonl + 前后帧回执
        │ action_policy 护栏（deny 充值/抽卡/购买/分解/不可逆）
        ▼
[阶段四] autotrain bootstrap ──► CfC checkpoint (liquid_experiment.py)
        │ gate（precision/coverage/ECE）─ shadow-only
        ▼
[阶段四] POST /tomoe-ai/tasks ──► native_tasks.json + gate_report 占位
        ▼
[阶段五] canary 发布 ──► 有界真机验证（completion v5 + cleanup evidence）──► 回滚/放量
        ▼
前端 tomoe-bot（Flutter, goals 面板）可见可调
```

**不变量**：训练不自动发布（`training/liquid/README.md:151`）；实机入口需 `confirm_execution=true` + 唯一 `request_id`（`mission.py:88-113`）；发现/探索阶段全程只读、不派发游戏输入。

---

## 3. 液态神经网络的角色（训练主线）

- 训练入口不变：`tools/autotrain.py` → 隔离环境 `training/liquid/.venv` → `tools/liquid_experiment.py`。
- 新任务 bootstrap 复用同一协议：`success` 完整轨迹、`train<val<test` 跨日切分、特征词表仅训练构造、`log1p(Δt)` 时间特征、CfC 真实 Δt。
- 阶段四只做两件事：① 把新任务轨迹转成冻结快照喂给现有训练器；② 扩展 `training_scope.tasks` 白名单。不改训练算法本身。
- MLP/GRU 继续只作对照，不参与发布候选。
- 影子回放（`liquid_shadow.py`）是唯一评估入口，`--events` 观察接口输出 `action=null, execute=false`。

---

## 4. GROK 旧作复用策略

| 档位 | 文件 | 用途 |
|---|---|---|
| 直接复制 | `server/cleanup_authority.py`、`cleanup_evidence.py`、`tools/worker_cleanup.py`、`worker_terminal.py`、phase9–11 测试 | 堵「worker 结束≠任务完成」回执口子 |
| 成组原子升级 | `server/completion.py`(v2→v5) + `tools/model_run_worker.py` + `server/isolated_model.py` | terminal done 语义必须一致 |
| 小幅改造 | `server/mission.py`（+abandon +cleanup_verification 挂载）、`tools/watchdog/*`（改硬编码路径为 F 盘） | 常驻自愈 + 目标放弃 |
| 不复制（F 盘已有） | `vision/*`、`web/console.html`、`docs/agent-phase2.md`、飞轮 md | 逐字节相同 |

---

## 5. 分阶段实施路线（每阶段以「可运行」为验收）

### 阶段一：新界面发现检测器（本次交付，纯离线可验证）
- 新增 `server/discovery.py`：对截图算 OOD 分数，落盘 `data/discovery/candidates.jsonl`。
- 挂载 `POST /tomoe-ai/discovery/observe`、`GET /tomoe-ai/discovery/candidates`、确认/拒绝端点。
- 用 `datasets/screenshots` 现有已知页截图验证：已知页不告警；构造未知页能告警。
- **验收**：离线命令能跑通，API 能返回候选列表。

### 阶段二：回执可信链（复用 GROK）
- 成组升级 completion v5 + worker/terminal + cleanup 链，跑 phase9–11 回归。

### 阶段三：理解 + 安全探索
- ScreenParser 结构化解析；action_policy 泛化；`--read-only` 探索器产出 trajectory。

### 阶段四：CfC 学习 + 注册
- autotrain bootstrap；`POST /tomoe-ai/tasks` 写入任务表；同步前端。

### 阶段五：灰度验证与放量
- canary 通道；新任务默认 dry-run；人工确认后放量。

---

## 6. 安全护栏（不可越权）

- deny：充值、抽卡、购买、分解、不可逆操作（`trace/live.py:2069-2080`、`semantic_navigation.py:12`）。
- 所有实机入口 `confirm_execution=true` + 唯一 `request_id` 幂等（`mission.py:88-113`）。
- discovery/explorer 默认只读，不派发输入；STOP 文件可熔断（`liquid_live_collect.py`）。
- 训练 shadow-only，不自动发布、不刷新实机执行认证。
- 用户「不必再问」= 方案推进不打断；**不等于**解除上述硬护栏。

---

## 7. 运行方式（全阶段）

```powershell
# 控制服务
powershell -NoProfile -ExecutionPolicy Bypass -File F:\tomoe-ai\start.ps1
# 验证
curl http://127.0.0.1:22271/tomoe-ai/health
curl http://127.0.0.1:22271/tomoe-ai/discovery/candidates
# 阶段一离线自测
& F:\tomoe-ai\.playvenv\Scripts\python.exe F:\tomoe-ai\server\discovery.py --selftest
```
