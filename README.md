# Tomoe AI + Tomoe Bot（绿色发行版）

> 当前最新版本：**`v1.0.3`**（发布时间：`2026-11-30T20:30:59+08:00`）
> 集成引擎：**PP-OCRv6_medium (ONNX)** + **OpenCV 5.0.0** + **Tomoe Bot Flutter 桌面控制端**
> 本仓库提供 Windows 绿色便携发行包、部署文档与模型迭代更新清单，支持客户端一键在线热更新。

---

## 一、快速下载与使用（Windows 10 / 11 64 位）

1. 前往本仓库 [**Releases 页面**](https://github.com/tomoe1-1/tomoe-ai/releases/latest) 下载 **`TomoeAI-Release-win64.zip`**（约 **467.3 MB**）。
   - SHA256：`ed3f9f44425f12e8196b26c6d8570bb1a6dd598c393e7a4fe07551c4e3c6f0b6`
2. 解压到任意目录（例如 `D:\TomoeAI\`），**无需安装 Python，解压即用**。
3. 启动安卓模拟器（设为 **1280×720 横屏、开启 ADB 调试**），双击 **`配置模拟器.bat`** 自动绑定端口。
4. 双击 **`启动TomoeBot.bat`**，自动预热本地 PP-OCRv6 + OpenCV 引擎并打开 **Tomoe Bot** 桌面客户端。

---

## 二、后续自动拉取更新（零重新解压）

发行包已内置本仓库 Releases 自动更新源：
`https://github.com/tomoe1-1/tomoe-ai/releases/latest/download/latest.json`

当本仓库发布新版后：
- 在 **Tomoe Bot →「自动学习」→「协同进化 · 更新」** 点击 **「检查最新更新」→「拉取并应用更新」**（或双击根目录 **`检查更新.bat`**）；
- 完整更新包同时更新 Tomoe AI 引擎和 Tomoe Bot 客户端。应用后，在发行包根目录先运行 **`停止全部服务.bat`**，再运行 **`启动TomoeBot.bat`** 切换到新版；
- 自动校验 SHA256、自动备份旧版（支持一键回滚），且绝不覆盖你的模拟器端口、大模型密钥与勾选设置。

---

## 三、用户自主勾选协同优化（默认关闭）

- 在 **Tomoe Bot →「自动学习」→「协同进化 · 更新」** 中，默认**关闭**数据上传；
- 仅在用户主动勾选同意后，才上传脱敏后的操作轨迹与本地训练改进的模型权重至中转服务，汇入本仓库 `contrib/incoming` 分支用于持续优化下一代模型（严禁上传账号密码、API 密钥、本机路径或未脱敏截图）。

---

详细排障与快捷键说明请参阅 [部署说明.md](./部署说明.md)。
