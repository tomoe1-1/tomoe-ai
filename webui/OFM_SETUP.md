# Tomoe 对话服务 · 当前默认直连 Kilo

## 现状（2026-10）

- **默认 provider = `kilo`**：直连 `https://api.kilo.ai/api/gateway`，免费池 **无需 API Key**。
- `GET /models` 只列上游 `isFree: true` 的模型；`models` 为空时启动后自动拉列表填默认降级链（视觉模型优先）。
- `POST /chat` 支持 `body.model` 作为起点；遇 **429 / 503 / quota / unavailable** 自动顺延 `models` 链，响应含 `used_model`、`tried_models`。
- 本地 **our-free-model 独立服务** 仍可作为可选通道：把 `llm_config.json` 的 `provider` 改为 `ofm` 即可（需先装好并启动 OFM）。
- 上游免费通道 **可能记录 prompt**，测试时勿塞密码账号。

## 一键启动（Kilo 直连，无需 OFM）

```powershell
python F:\tomoe-ai\webui\chat_server.py
# 或：
powershell -ExecutionPolicy Bypass -File F:\tomoe-ai\webui\start_ofm_chat.ps1
```

前端：`http://127.0.0.1:22300`（页头有模型下拉，选中后随 `/chat` 发送 `model`）。

## 配置：`F:\tomoe-ai\webui\llm_config.json`

| 字段 | 说明 |
|------|------|
| `provider` | `kilo`（默认直连）或 `ofm`（本地独立服务） |
| `base_url` | kilo 默认 `https://api.kilo.ai/api/gateway`；ofm 时用 `ofm_base_url` |
| `api_key` | kilo 可留空；ofm 留空则读 `ofm_settings_path` 的 `forwardKey` |
| `model` | 默认起点；空则启动后从免费列表填 |
| `models` | 有序降级链；空则启动后自动填充 |
| `timeout` | 上游超时秒数，默认 120 |
| `supports_vision` | 是否按多模态传图 |
| `ofm_base_url` | 本地 OFM，默认 `http://127.0.0.1:18900/v1` |
| `ofm_settings_path` | OFM `settings.json` 路径 |

环境变量覆盖：`TOMOE_LLM_PROVIDER`、`TOMOE_LLM_BASE_URL`、`TOMOE_LLM_API_KEY`、`TOMOE_LLM_MODEL`、`TOMOE_LLM_TIMEOUT`、`TOMOE_LLM_SUPPORTS_VISION`。

## 切回本地 OFM（日后装上独立服务）

1. 启动独立服务：

```powershell
cd F:\dsh-our-free-model
npm run start:standalone -- --port 18900 --data-dir F:\ofm-data
```

2. 改 `llm_config.json`：`"provider": "ofm"`（并确认 `ofm_base_url` / `ofm_settings_path`）。

3. 重启 `chat_server.py`。

## API 契约

- `GET /health` → `provider`、`model`、`reachable` / `upstream_reachable`
- `GET /models` 或 `/v1/models` → `data` / `ids` / `default` / `provider` / `chain`
- `POST /chat` → 可选 `"model"`；返回 `reply`、`used_model`、`tried_models`、`provider`
- `/game/*` 仍转发 `127.0.0.1:22271`

### 前端选择模型

网页 `index.html` 下拉拉 `/models`，请求体带 `"model": "<id>"`。  
Flutter / tomoe-bot 同样：启动时 `GET /models`，聊天时把选中 id 放进 `/chat` 的 `model` 字段即可；**额度用尽换模由服务端自动完成**，前端无需自己重试。

## 自检

```powershell
# 直连 Kilo 列表（无需 Key）
Invoke-WebRequest https://api.kilo.ai/api/gateway/models -Headers @{ 'User-Agent'='dsh-our-free-model' } -UseBasicParsing

Invoke-WebRequest http://127.0.0.1:22300/health -UseBasicParsing
Invoke-WebRequest http://127.0.0.1:22300/models -UseBasicParsing

$body = '{"messages":[{"role":"user","content":"你是谁，用一句话中文回答"}],"execute_commands":false,"max_tokens":64}'
Invoke-WebRequest http://127.0.0.1:22300/chat -Method POST -ContentType 'application/json' -Body $body -UseBasicParsing
```

## 备份

- 本地 Qwen 旧实现：`chat_server.qwen_local.bak.py`
- OFM 代理版：`chat_server.ofm_18900.bak.py`
