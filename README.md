# Tomoe AI + Tomoe Bot

> 集成引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV 5.0** + **百鬼棋局（Chess Pro S4）** + **液态小模型（CfC）与教师蒸馏** + **Tomoe Bot Flutter 桌面端**
>
> 本仓库现已开放源码与核心推理模型，支持直接 `git clone` / `git pull` 秒级同步更新；也保留了免安装 Windows 绿色便携包在 [Releases 页面](https://github.com/tomoe1-1/tomoe-ai/releases/latest)。

---

## 一、推荐方式：直接 Git 拉取（随时 `git pull` 秒更新）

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
   - 双击 **`启动TomoeBot.bat`**，自动拉起本地视觉与控制后端（`http://127.0.0.1:22271/`）并打开 **Tomoe Bot** 桌面客户端。

### 日常更新
- 直接双击根目录 **`一键更新.bat`**（或在终端执行 `git pull --ff-only`）即可瞬间拉取最新代码、策略与模型权重。
- 本地模拟器配置（`data/profiles.json`、`oas_embedded/config/tomoe1.json`）与大模型密钥（`webui/llm_config.json`）均已加入 `.gitignore`，`git pull` 绝不会覆盖或冲突。

---

## 二、快捷脚本速查

| 脚本 | 用途 |
| --- | --- |
| `一键安装环境.bat` | 创建 `.stackvenv-313`、安装 `requirements.txt` 并初始化本地默认配置 |
| `配置模拟器.bat` | 自动探测 MuMu / 雷电 / 蓝叠 ADB 端口并测试 1280×720 截屏 |
| `启动TomoeBot.bat` | 一键启动后台控制与视觉引擎（:22271 / :22300）并打开 Tomoe Bot 桌面端 |
| `一键更新.bat` | 执行 `git pull --ff-only` 同步最新代码与模型 |
| `停止全部服务.bat` | 仅停止本目录启动的后端引擎与桌面端进程 |

---

## 三、免安装绿色便携版（可选）

如果不想在电脑上安装 Python 和 Git，仍可前往 [**Releases 页面**](https://github.com/tomoe1-1/tomoe-ai/releases/latest) 下载 `TomoeAI-Release-win64.zip` 解压即用。

详细部署与客户端说明可参阅 [部署说明.md](./部署说明.md)。
