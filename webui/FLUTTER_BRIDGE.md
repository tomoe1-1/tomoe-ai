# tomoe-bot <-> chat_server

| Use | URL | Note |
|-----|-----|------|
| models | GET http://127.0.0.1:22300/models | BotApi.listModels(); VL/omni first |
| chat | POST http://127.0.0.1:22300/chat | body.model start; auto rotate on 429/quota; used_model/tried_models |
| health | GET http://127.0.0.1:22300/health | provider/model/chain |
| tasks | GET http://127.0.0.1:22271/tomoe-ai/tasks | Flutter controlBase |
| run/stop | POST/GET .../tasks/{task}/run|stop | no live play unless asked |

Default model: `nvidia/nemotron-3.5-super-vl:free` (llm_config.json).

Flutter files:
- F:/tomoe-bot/src/lib/api.dart
- F:/tomoe-bot/src/lib/main.dart
- F:/tomoe-bot/src/test/api_test.dart

Control (F: grounded forward model):
- F:/tomoe-ai/server/grounded_chat.py

Docs also: F:/tomoe-bot/README.md section 对话模型选择.
