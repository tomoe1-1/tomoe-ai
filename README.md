# Tomoe AI

> 集成引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV 5.0** + **百鬼棋局（Chess Pro S4）** + **液态小模型（CfC）与教师蒸馏**
>
> 本仓库仅发布 **Tomoe AI 后端引擎（含完整源码与核心推理模型）**，不再捆绑桌面端。如需桌面客户端，请前往独立仓库 [**tomoe-bot**](https://github.com/tomoe1-1/tomoe-bot/releases/latest) 下载，安装后自动连接本地 `127.0.0.1:22271` / `:22300`。

---

## 一、免安装绿色便携版（推荐 · 含完整源码，解压即用）

前往本仓库 [**Releases 页面**](https://github.com/tomoe1-1/tomoe-ai/releases/latest) 下载 **`TomoeAI-Release-win64.zip`**（自带隔离 Python 3.13 运行时 + 完整 `.py` 源码 + 全部模型权重，**无需安装 Python 和 Git**）：

1. 解压到任意目录（例如 `D:\TomoeAI\`）；
2. 启动安卓模拟器（设为 **1280×720 横屏、开启 ADB 调试**），双击 **`配置模拟器.bat`** 自动探测并保存端口；
3. 双击 **`启动TomoeAI.bat`**（或静默版 **`后台启动TomoeAI.bat`**），等待预热后自动打开 Web 控制台 `http://127.0.0.1:22271/`；
4. 若配合独立版 **Tomoe Bot** 使用，在 Tomoe Bot 中选择该解压目录作为 `Tomoe AI 目录` 即可。

---

## 二、Git 源码方式（随时 `git pull` 秒更新）

### 环境要求
- Windows 10 / 11（64 位）
- **Python 3.13（64 位）** 与 **Git**
- 安卓模拟器（MuMu 12/15、雷电、蓝叠等，设为 **1280×720 横屏、开启 ADB 调试**）

### 首次使用（3 步）
1. **克隆仓库**：
   ```bash
   git clone https://github.com/tomoe1-1/tomoe-ai.git
   cd tomoe-ai
   ```
2. **安装运行环境（仅首次）**：
   - 双击根目录 **`一键安装环境.bat`**，自动创建 `.stackvenv-313` 虚拟环境、安装 `requirements.txt` 并初始化本地默认配置（默认使用 Kilo 免费池，零密钥开箱即用）。
   - *（可选）* 如需运行 `.pt` 格式 CfC 权重，可额外安装 CPU 版 PyTorch：
     ```bat
     .stackvenv-313\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu
     ```
3. **绑定模拟器并启动**：
   - 启动模拟器后，双击 **`配置模拟器.bat`** 自动探测并保存 ADB 端口；
   - 双击 **`启动TomoeAI.bat`**，自动拉起本地视觉与控制引擎（`:22271`）及对话网关（`:22300`），并打开 Web 控制台。

### 日常更新
- Git 源码用户：直接双击根目录 **`一键更新.bat`**（或执行 `git pull --ff-only`）即可同步最新代码、策略与模型权重。
- 绿色便携版用户：双击根目录 **`检查更新.bat`**（或在 Web 控制台 / Tomoe Bot「自动学习 → 协同进化 · 更新」点击检查更新）即可一键拉取最新版源码与模型。
- 本地模拟器配置（`data/profiles.json`、`oas_embedded/config/tomoe1.json`）与大模型密钥（`webui/llm_config.json`）均受保护，更新绝不覆盖。

---

## 三、快捷脚本速查

| 脚本 | 用途 |
| --- | --- |
| `一键安装环境.bat` | （Git 源码版）创建 `.stackvenv-313`、安装 `requirements.txt` 并初始化默认配置 |
| `配置模拟器.bat` | 自动探测 MuMu / 雷电 / 蓝叠 ADB 端口并测试 1280×720 截屏 |
| `启动TomoeAI.bat` | 一键启动后台控制与视觉引擎（`:22271`）与对话网关（`:22300`）并打开 Web 控制台 |
| `一键更新.bat` | （Git 源码版）执行 `git pull --ff-only` 同步最新代码与模型 |
| `停止全部服务.bat` | 仅停止本目录启动的后端引擎进程 |

详细部署与接口说明可参阅 [部署说明.md](./部署说明.md)。
