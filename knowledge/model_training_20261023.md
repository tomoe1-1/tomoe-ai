# 模型训练记录（2026-10-23）

- 范围：通用 OAS 任务策略模型 + 百鬼棋局专用模型
- 状态：**训练继续运行；未晋升任何新模型**
- 结论：当前瓶颈不是“训练轮数不够”，而是**新任务数据不足 + 校准/分布漂移**。在现有数据上继续跑同配置，候选模型仍会被门禁拒绝。

---

## 1. 自动训练循环

- 进程：`tools/autotrain.py --interval 900`，PID 20712，正在运行。
- 最近完成：cycle 227，`run-cycle0227-20261023-184444`（18:45:35 完成）；下一轮 19:00。
- 状态：`waiting`，等待下一轮。日志有新内容时会自动训练，没有新数据时跳过。
- cycle 227 使用快照 `snap-2026-10-23-1b20f652`；cycle 223–227 均为 `keep_current`。
- 17:34/18:00/18:05 watchdog 因 PowerShell 枚举超时误判“进程不存在”，重复拉起 autotrain/auto_chess；已清理重复进程，并修复 `tools/watchdog.py`：枚举失败返回 `None`，跳过本轮检查而不是重启。18:16 重启 watchdog，PID 42592。

cycle 227 结果：

| 指标 | 候选 | 当前 | 门禁 |
|---|---:|---:|---|
| top-1 | 0.6006 | 0.5869 | 通过 |
| macro top-1 | 0.7182 | 0.6654 | 通过 |
| precision@0.7 | 0.8117 | 0.9165 | **失败** |
| coverage@0.7 | 0.5670 | 0.4034 | — |
| ECE | 0.1219 | 0.1143 | 通过 |
| certified | 3 | 5 | **失败**（当前 5，允许 4） |
| eligible | 0 | 1 | **失败**（不能更低） |

- 决策：`keep_current`，未晋升。
- cycle 227 的 top-1/macro 继续小幅上升，但 precision 仍是 81.2%，离 90% 门禁很远；certified 3、eligible 0 也没过。
- cycle 226（18:29）：候选 top-1 0.5965 / macro 0.7156 / precision 0.8094 / ECE 0.1243 / certified 3，`keep_current`。
- cycle 225（18:13）：候选 top-1 0.5800 / macro 0.7118 / precision 0.8016 / ECE 0.1370 / certified 2，`keep_current`。
- cycle 224（17:57）：候选 top-1 0.5751 / macro 0.7099 / precision 0.7995 / ECE 0.1428 / certified 2，`keep_current`。
- cycle 223（17:34/17:40，重复跑了两次）：候选 top-1 0.5751 / macro 0.7099 / precision 0.7995 / ECE 约 0.1428 / certified 2，同样 `keep_current`。
- cycle 222（17:00）：候选 top-1 0.5649 / macro 0.7094 / precision 0.7910 / ECE 0.1468 / certified 2，`keep_current`。
- cycle 221（16:44）也是同样结论：候选 top-1 0.5549 / macro 0.7118 / precision 0.7846 / ECE 0.1502 / certified 2，当前模型保留。
- cycle 220（15:43）：候选 top-1 0.5398 / macro 0.7106 / precision 0.7732 / ECE 0.1584 / certified 2，当前模型保留。
- 当前通用模型仍是 `models/model_v2`（`run-cycle0024-20261021-212347`），没有换。

### 1.1 今天 vs 昨天

先说明：两天的测试集不是同一批数据，绝对指标不能直接当成模型退化。

| 口径 | 2026-10-22 | 2026-10-23 |
|---|---:|---:|
| 训练周期数 | 191 | 38 |
| 候选平均 top-1 | 0.7225 | 0.6151 |
| 当前模型平均 top-1 | 0.7167 | 0.6039 |
| 候选相对当前 top-1 | +0.58pp | +1.12pp |
| 候选平均 macro | 0.7585 | 0.6948 |
| 当前模型平均 macro | 0.7366 | 0.6629 |
| 候选相对当前 macro | +2.19pp | +3.19pp |
| 候选平均 precision@0.7 | 0.8843 | 0.7729 |
| 候选平均 coverage@0.7 | 0.5001 | 0.6361 |

- 相对提升：今天候选相对当前模型的 top-1/macro 提升略大于昨天，说明训练在“排序能力”上有一点点进步。
- 绝对变化：最新 cycle 227 的测试集里 `Exploration` 967 条（39.2%）、`Chess` 300 条（12.2%）、`DraftDuel` 49 条（2.0%）；cycle 225 时 `Exploration` 占 43.5%、`Chess` 仅 5.7%。Chess 样本占比上升、Exploration 占比下降，是绝对 top-1 从 0.5800 回到 0.6006 的主要原因，不等于泛化能力突然变好。
- 安全性：今天候选平均 precision 0.7729，仍低于昨天；最新 cycle 227 的 precision 0.8117、certified 3（当前 5），precision/certified/eligible 三项仍未过，所以**没有可上线的进步**。

---

## 2. 手动 MLP 候选

由于自动循环只跑 softmax，手动跑了一个 MLP 候选，未加 `--promote`：

- run：`experiments/run-manual-mlp-20261023-1636`
- snapshot：`datasets/snap-2026-10-23-mlp-1636`
- 超参：`hidden=256, epochs=60, batch=256, lr=1e-3, l2=1e-4, seed=0`
- 训练/验证/测试：11060 / 3687 / 1947 pairs

| 指标 | MLP 候选 | 当前 softmax |
|---|---:|---:|
| top-1 | 0.5439 | 0.5239 |
| macro top-1 | 0.7266 | 0.6540 |
| precision@0.7 | 0.6908 | 0.9145 |
| coverage@0.7 | 0.5465 | 0.3426 |
| ECE | 0.2200 | 0.1299 |
| certified | 2 | 4 |

- 排名能力更好（macro +7.3pp），但**过度自信、校准差**，precision/ECE 都不过门禁。
- 决策：`keep_current`，未晋升。

### 2.1 集成试验（未上线）

把当前模型和 MLP 概率按权重混合：

- 在**验证集**上选权重 `w_current=0.3`（验证 precision 0.9318，coverage 0.4177，ECE 0.0379）。
- 在测试集上：
  - top-1 0.5439
  - macro 0.7246
  - precision@0.7 0.8741（低于 0.90，失败）
  - coverage 0.4078
  - ECE 0.1142（通过）
  - certified 3（通过）
- 结论：验证集上看起来可行，但测试集 precision 不够；**不能作为上线依据**。
- 如果以后要做集成，必须先在验证集选权重，再看测试集；不能在测试集调权重。

---

## 3. 百鬼棋局专用模型

运行 `tools/chess_brain.py --no-save`（只报告，不晋升）：

- 数据：30 局、5242 个 traced events、confirmed policy n=149。
- 候选：`models/chess_brain/candidates/run_1792744535/model_v13.*`
- 当前服务：v12。

| 指标 | 候选 v13 | 当前 v12 |
|---|---:|---:|
| policy test top-1 | 0.8161 | 0.8378 |
| policy test macro | 0.7895 | 0.8421 |
| value test Brier | 0.2959 | 0.2680 |
| value test accuracy | 0.2904 | 0.5182 |

- 候选在 policy 和 value 两项都低于 v12，尤其 value 准确率明显退化。
- 决策：**保留 v12**；候选只保存用于检查，不晋级。
- 原因：新棋局样本太少（30 局，confirmed 149 条），不足以覆盖阵容/阶段分布。

---

## 4. 结论与下一步

### 现在不要做

- 不要因为 cycle 227 的 top-1 比当前高就手动晋级；precision/certified/eligible 都不过。
- 不要用测试集调集成权重；那是泄漏。
- 不要用 30 局棋局数据继续硬训 v13；value 头已经明显过拟合/漂移。

### 建议顺序

1. **继续让 autotrain 跑**：它会在日志有新数据时自动训练；没有新数据时跳过是正确的，不要强行刷同一个快照。
2. **补数据优先于调参**：
   - 通用模型：多跑有 `success` 标签、episode 独立的任务；
   - 百鬼棋局：至少再收集 30-50 局完整对局，再重训；
   - 协同对弈：先修 trace 战斗序列，否则胜负标签不可靠。
3. 如果要做集成/蒸馏，先实现离线评估器，并严格用验证集选权重；当前 serving 只支持单模型，不能直接上线。
4. 任何晋级仍需显式授权；当前通用模型和 Chess v12 都保持不变。

---

## 5. 产物

- `experiments/run-manual-mlp-20261023-1636/`：MLP 候选、result、report。
- `datasets/snap-2026-10-23-mlp-1636/`：冻结快照。
- `models/chess_brain/candidates/run_1792744535/`：v13 候选（未晋级）。
- `experiments/manual-mlp-20261023-1636.log`：训练输出。
- `knowledge/online_learning_20261023.md`：S4 百鬼棋局/协同对弈在线学习记录（含来源、置信度、OCR 限制）。
