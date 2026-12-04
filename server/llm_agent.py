"""基于 OpenAI Function Calling 的实干型 Bot 代理引擎（API 不仅能对话，更能真正干活与带小模型）。

设计原则：
1. 使用统一 `ProviderChain.call_with_tools`（默认走 `webui/llm_config.json` 配置的 `agent_model`，
   如 `kilo-auto/free` 或自定义 OpenAI 兼容模型，并支持故障自动顺延模型链）；
2. 暴露 13 项真实可执行的后端工具：观测/识图、查攻略、安全护栏校验、大模型带教选动作、
   多步目标编排、授权内实机开跑与遇卡自愈、后台大模型带教蒸馏训练液态小模型（CfC）；
3. 所有实机操作严格遵守 fail-closed 安全边界：
   - 永久受 `action_policy`（禁充值/购买/抽卡/分解/切号/限时活动/六道之门）与单设备锁约束；
   - `inspect_screen` 需 `screenshot_vision`；`self_heal_screen` / `start_goal_execution` 需 `direct_game_op`；
   - 未授予直接操作权限时，自动退化为保存已暂停目标并给出气泡内一键确认按钮，绝不静默绕过门禁；
4. 所有工具执行均产出结构化 `tool_traces` 审计记录，杜绝编造状态。
"""
from __future__ import annotations

import importlib.util
import json
import py_compile
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from . import action_policy, emulator_manager, registry, training_status
from .bot_permissions import (
    capture_and_recognize,
    get_permissions as get_bot_permissions,
    self_heal_screen,
)
from .hybrid_router import route as hybrid_route
from .llm_provider_chain import (
    DEFAULT_KILO_MODELS,
    NO_PROXY_OPENER,
    activate_llm_profile,
    build_default_chain,
    circuit_breaker_snapshot,
    clear_shared_demotions,
    load_llm_config,
    public_llm_config,
    save_llm_config,
    test_llm_endpoint,
)
from .oas_knowledge import candidate_labels_for_page, oas_guide_summary
from .reference_lookup import lookup_references
from .task_scope import order_runnable_tasks
from .teacher_distill_api import distill_manager, list_distillable_tasks, select_auto_weak_tasks
from .teacher_student import find_latest_cfc_checkpoint

MAX_TOOL_ROUNDS = 6
MAX_TOOL_CALLS = 12

_WORKSPACE_AI = Path(__file__).resolve().parents[1]
_WORKSPACE_BOT = Path(r"F:\tomoe-bot")
_ALLOWED_EDIT_FORBIDDEN_NAMES = frozenset({
    "action_policy.py",
    "bot_permissions.py",
    "device_guard.py",
})
_SECRET_LINE_RE = re.compile(
    r'(?i)("?(?:api_key|token|secret|password|upload_key|github_token|forward_key|forwardkey)"?\s*[:=]\s*"?)([^"\s,}]{6,})',
)

TOOL_LABELS: dict[str, str] = {
    "list_tasks": "查询任务目录与带教范围",
    "list_emulators": "查看多开模拟器与阴阳师运行状态",
    "launch_emulator_and_game": "检测并拉起模拟器与阴阳师游戏",
    "get_runtime_status": "检查运行状态与权限",
    "get_small_model_status": "诊断液态小模型(CfC)与训练飞轮",
    "inspect_screen": "实时截屏与本地视觉识图",
    "lookup_game_guide": "查阅OAS源码与攻略资料",
    "check_action_safety": "安全护栏校验",
    "hybrid_teach_decide": "大模型带教离散决策研判",
    "prepare_goal": "编排并保存任务目标",
    "start_goal_execution": "确认并启动实机执行(含大模型带教)",
    "stop_active_run": "停止运行中任务",
    "self_heal_screen": "大模型辅助安全自愈处理",
    "start_teacher_distill": "启动大模型带教蒸馏训练小模型",
    "get_distill_status": "查看带教蒸馏作业进度",
    "diagnose_system": "全面排查API、日志、目标与运行环境",
    "test_and_switch_llm_api": "体检并修复/切换大模型API配置",
    "manage_stuck_goal": "清理或搁置阻塞的旧任务目标",
    "inspect_workspace_file": "查看项目日志、配置或源码",
    "repair_environment_or_service": "修复Python依赖、ADB或本地服务",
    "patch_workspace_file": "受控修复项目代码或配置(含备份与校验)",
}

AGENT_SYSTEM_PROMPT = (
    "你是 tomoe-bot（阴阳师智能工作台）的实干型 AI 执行与排障代理，由大模型 API 驱动。"
    "你不仅能对话，更能直接调用工具去完成游戏任务、深度排查报错根因、修复环境/API/配置/脚本问题，以及带教液态小模型（Liquid CfC）。\n"
    "工作准则：\n"
    "1. 遇到需要排查问题、诊断报错、检查状态/日志/API/依赖的请求，必须优先调用 diagnose_system（必要时配合 inspect_workspace_file / test_and_switch_llm_api / inspect_screen / list_emulators）查明真实根因，绝不空口瞎猜。\n"
    "2. 遇到用户要求『修复问题』时，先诊断定位，再按问题类型调用对应修复工具：\n"
    "   - 主 API 失效/401 吊销/模型下架 → 调用 test_and_switch_llm_api（如 switch_to_healthy_kilo 或 activate_profile）；\n"
    "   - 旧目标停在 needs_verification / failed 阻塞新任务 → 调用 manage_stuck_goal(action='abandon') 清理后再重新编排；\n"
    "   - 缺 Python 依赖（如 websockets）、ADB 异常或 22300 网关未重载 → 调用 repair_environment_or_service；\n"
    "   - 明确定位到工作台源码/配置 Bug → 先用 inspect_workspace_file 核对源码上下文，再用 patch_workspace_file 做最小精确修复（自动备份+语法校验）；\n"
    "   - 游戏画面卡弹窗/结算页 → 调用 self_heal_screen。\n"
    "3. 涉及『完成/执行某个任务』或『带小模型玩』时：若遇到旧目标阻塞可先用 manage_stuck_goal 清理（绝不强删 running 目标），再调用 prepare_goal；若用户明确要求执行且 direct_game_op=true，可接着调用 start_goal_execution 派发实机运行；若 direct_game_op=false 则保持 paused 并提示用户确认。\n"
    "4. 涉及『带教蒸馏 / 训练小模型 / 强化薄弱小模型』时：先用 get_small_model_status / get_distill_status 查薄弱项，再调用 start_teacher_distill。\n"
    "5. 涉及『查看模拟器 / 启动模拟器 / 拉起游戏』或发现设备离线时：调用 list_emulators 与 launch_emulator_and_game（必要时先 repair_environment_or_service(action='restart_adb')）。\n"
    "6. 必须严格依据工具返回的真实 JSON 汇报，绝不编造「已修复」「已启动」「已完成」；永久遵守 action_policy（禁充值/购买/抽卡/分解/切号/限时活动/六道之门）；始终用简洁清晰的简体中文给出最终答复。"
)

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "查询阴阳师工作台任务目录、可跑状态、小模型验收等级与是否需要大模型带教。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {
                        "type": "string",
                        "enum": ["all", "runnable", "needs_teacher", "small_model_ready", "excluded"],
                        "description": "筛选条件：all=全部，runnable=可跑常规任务，needs_teacher=缺数据/需大模型带教，small_model_ready=小模型已认证，excluded=策略排除。",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "可选按中文名或英文任务ID筛选。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_runtime_status",
            "description": "查看当前任务目标队列、最近一次运行记录、执行状态以及当前 Bot 权限和已配置的 LLM API 状态。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_small_model_status",
            "description": "查看 43 项常规任务的 Liquid CfC 液态小模型就绪度、验收指标、训练飞轮心跳以及最需要大模型带教强化的薄弱任务清单。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_screen",
            "description": "截取模拟器实时画面并调用本地 ONNX PP-OCRv6 + OpenCV 识别当前游戏页面、OCR 文字与可见安全按钮（需已授予 screenshot_vision 权限）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "description": "实例名，默认 tomoe1"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_game_guide",
            "description": "查阅指定阴阳师任务的 OAS 页面导航路线、脚本源码线索与在线 WIKI 攻略参考。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "任务英文 ID 或中文名，如 FallenSun / 日轮之陨 / AreaBoss / 地域鬼王"},
                    "page": {"type": "string", "description": "可选当前页面名，如 page_main"},
                    "enable_web": {"type": "boolean", "description": "是否同时查询在线 WIKI，默认 true"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_action_safety",
            "description": "通过 action_policy 安全护栏检查某个按钮或动作是否安全放行（拦截充值/购买/抽卡/分解/切号等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "动作或按钮标识，如 click:I_FALLEN_SUN_FIRE"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hybrid_teach_decide",
            "description": "执行一次三级混合带教决策（Tier1 液态小模型 -> Tier2 当前配置的大模型 API 结合 OAS 指南选离散动作 -> Tier3 安全停下），可选择实时截屏识别画面或使用给定模拟画面。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "目标任务英文 ID 或中文名，如 FallenSun / AreaBoss / RyouToppa"},
                    "profile": {"type": "string", "description": "目标模拟器窗口实例名（如 tomoe1 / tomoe2 / ld-0），默认使用当前会话窗口"},
                    "page": {"type": "string", "description": "当前页面（如 page_main / page_exploration）；若 use_live_screen=true 则自动从实时画面识别"},
                    "use_live_screen": {"type": "boolean", "description": "是否先实时截屏识别画面和可见安全按钮，默认 false"},
                    "visible_candidates": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选显式可见安全按钮候选列表",
                    },
                    "user_goal": {"type": "string", "description": "可选补充目标说明"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_goal",
            "description": "为一个或多个模拟器窗口创建并保存单步或多步任务目标队列（默认保存为 paused 等待确认；支持多窗口并行编排）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "任务中文名或英文 ID 列表；也可传 ['all_runnable'] 表示全部可跑常规任务，或 ['needs_teacher'] 表示缺数据/需大模型带教任务。",
                    },
                    "profile": {"type": "string", "description": "单个目标窗口实例名（如 tomoe1 / tomoe2 / ld-0）"},
                    "profiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选多个目标窗口实例名列表（如 ['tomoe1', 'tomoe2', 'ld-0']），用于多窗口并行批量编排",
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选需要排除的任务中文名或英文 ID 列表。",
                    },
                    "max_actions": {"type": "integer", "description": "每步最大动作数（1-100），默认 30"},
                    "auto_continue": {"type": "boolean", "description": "是否在确认启动后自动连续推进多步队列，默认 false"},
                    "name": {"type": "string", "description": "目标中文名称"},
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_goal_execution",
            "description": "仅当已授予 direct_game_op 权限且用户本轮明确要求立即开打/带小模型实机运行时调用：确认并立即派发单个或多个窗口已保存目标的第 1 步（支持多窗口同时并行开跑）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal_id": {"type": "string", "description": "可选单个目标 ID；留空则按 profile/profiles 查找"},
                    "profile": {"type": "string", "description": "可选目标窗口实例名（如 tomoe1 / tomoe2）"},
                    "profiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选多个窗口实例名列表（如 ['tomoe1', 'tomoe2']），或传 ['all_paused'] 启动全部已暂停窗口",
                    },
                    "auto_continue": {"type": "boolean", "description": "是否连跑队列，默认 false"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_active_run",
            "description": "立即停止指定窗口（或全部窗口）正在运行的任务并暂停目标队列。",
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "description": "目标窗口实例名（如 tomoe1 / tomoe2），传 'all' 停止全部窗口"},
                    "profiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选多个需要停止的窗口实例名列表",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_heal_screen",
            "description": "当画面卡在弹窗、结算页或未知界面时，结合本地视觉与当前配置的大模型 API 安全选出恢复按钮并执行有界点击（最多 1-3 次，需 screenshot_vision + direct_game_op 权限）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "description": "实例名，默认 tomoe1"},
                    "task": {"type": "string", "description": "可选关联任务名"},
                    "max_clicks": {"type": "integer", "description": "最多安全点击次数（1-3），默认 2"},
                    "user_goal": {"type": "string", "description": "可选恢复目标说明"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_teacher_distill",
            "description": "启动后台『API 大模型带教蒸馏 -> 训练 Liquid CfC 液态小模型』离线作业（不碰模拟器）。会用配置好的大模型 API 审查 OAS 动作链、生成标准教学数据集并训练液态小模型权重。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要带教蒸馏的任务列表（中文名或英文 ID）；传空数组或 ['auto_weak'] 则自动挑选最薄弱/缺模型的任务。",
                    },
                    "consult_llm": {"type": "boolean", "description": "是否调用当前大模型 API 逐项审查带教蓝图，默认 true"},
                    "dataset_only": {"type": "boolean", "description": "仅生成带教数据集不训练权重，默认 false"},
                    "epochs": {"type": "integer", "description": "液态 CfC 训练轮数（4-32），默认 12"},
                    "auto_limit": {"type": "integer", "description": "自动挑选模式下的任务数上限（1-10），默认 3"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_distill_status",
            "description": "查看后台大模型带教蒸馏作业的运行状态、输出日志尾部以及支持带教蒸馏训练的任务列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "可选指定作业 ID"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_emulators",
            "description": "探测本机所有多开模拟器实例（如 tomoe1、tomoe2 等）及其内部的阴阳师游戏状态（模拟器是否运行、ADB 是否在线、游戏是否在前台/后台/未启动）。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "launch_emulator_and_game",
            "description": "检测并自动拉起指定模拟器或全部多开模拟器以及其中的阴阳师游戏客户端（每个模拟器运行一个阴阳师实例）。若模拟器未启动则先启动模拟器，再拉起游戏到前台。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "目标实例：'tomoe1' / 'tomoe2' / 模拟器名称 / VM索引 / 'configured'(全部已配置实例) / 'all'(本机全部模拟器)，默认 'configured'",
                    },
                    "launch_emulator": {
                        "type": "boolean",
                        "description": "当模拟器未运行时是否自动拉起模拟器，默认 true",
                    },
                    "launch_game": {
                        "type": "boolean",
                        "description": "当阴阳师未启动或在后台时是否自动启动并拉到前台，默认 true",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_system",
            "description": "一键全面排查系统健康：检测 LLM API 连通性与熔断状态、22300 对话网关、最近任务的完整报错事件、当前目标是否阻塞、server.log/model-start.log 近期报错行、关键 Python 依赖与多开模拟器状态。",
            "parameters": {
                "type": "object",
                "properties": {
                    "check_llm_upstream": {
                        "type": "boolean",
                        "description": "是否实时探测上游 LLM /models 可达性，默认 true",
                    },
                    "include_emulators": {
                        "type": "boolean",
                        "description": "是否同时检查多开模拟器状态，默认 true",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "test_and_switch_llm_api",
            "description": "体检当前大模型 API 连通性（/models + 对话 + 工具调用 + 带教JSON），或在主 API 失效（如 401 key_revoked）时一键切换至健康 Kilo 免费池/已保存方案/指定模型，并自动清空熔断缓存和热重载 22300 网关。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["test", "switch_to_healthy_kilo", "activate_profile", "update_model", "clear_circuit_breaker"],
                        "description": "执行动作：test=综合体检当前API，switch_to_healthy_kilo=自动切到实测可用的Kilo免费池，activate_profile=启用已保存方案，update_model=修改主模型/干活模型，clear_circuit_breaker=清空熔断缓存。",
                    },
                    "profile_name": {
                        "type": "string",
                        "description": "当 action=activate_profile 时的方案名称。",
                    },
                    "model": {
                        "type": "string",
                        "description": "当 action=update_model 时的新模型 ID。",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_stuck_goal",
            "description": "检查并清理/搁置卡在 needs_verification / failed / paused 状态的旧任务目标（解决『旧目标正在执行或回执未知，不能覆盖』阻塞问题；绝不强删仍在 running 的目标）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "abandon"],
                        "description": "status=查看当前目标是否阻塞，abandon=安全搁置非运行中的旧目标。",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_workspace_file",
            "description": "只读查看 F:\\tomoe-ai 或 F:\\tomoe-bot 下的日志、配置文件或源码片段（自动脱敏密钥），用于深入排查脚本报错与配置问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径（绝对路径，或相对于 F:\\tomoe-ai 的路径，如 server/grounded_chat.py、models/server.log、webui/llm_config.json）。",
                    },
                    "start_line": {"type": "integer", "description": "起始行号（从 1 开始），默认 1"},
                    "end_line": {"type": "integer", "description": "结束行号（单次最多返回 150 行），默认 100"},
                    "tail_lines": {"type": "integer", "description": "可选：读取文件最后 N 行（适合查日志，最大 120）"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "repair_environment_or_service",
            "description": "执行受控环境与本地服务修复：安装缺失的 Python 依赖包（如 websockets）、热重载 22300 对话网关、或重启 ADB 并重连模拟器端口（需 direct_game_op 权限）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["install_python_package", "reload_chat_gateway", "restart_adb"],
                        "description": "修复动作类型。",
                    },
                    "package": {
                        "type": "string",
                        "description": "当 action=install_python_package 时的合法包名（如 websockets）。",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_workspace_file",
            "description": "对 F:\\tomoe-ai 或 F:\\tomoe-bot 下的源码/配置文件执行最小精确替换修复（需 direct_game_op 权限；自动备份到 backups/agent_edits，Python/JSON 自动语法校验并在失败时自动回滚；严禁修改 action_policy 等安全护栏）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目标文件路径"},
                    "old_text": {"type": "string", "description": "待替换的精确原文片段（必须在文件中唯一匹配）"},
                    "new_text": {"type": "string", "description": "替换后的新内容"},
                    "reason": {"type": "string", "description": "本次修复原因说明"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]


def _resolve_task_id(raw: str, rows: list[dict[str, Any]], aliases: tuple[tuple[str, str], ...]) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    by_id = {r["task"]: r["task"] for r in rows}
    if text in by_id:
        return text
    low = text.lower()
    for tid in by_id:
        if tid.lower() == low:
            return tid
    for r in rows:
        if str(r.get("name") or "").strip() == text:
            return r["task"]
    for alias, tid in aliases:
        if tid in by_id and (alias == text or alias in text):
            return tid
    for r in rows:
        name = str(r.get("name") or "").strip()
        if name and (name in text or text in name):
            return r["task"]
    return None


def _compact_json(obj: Any, limit: int = 4800) -> str:
    txt = json.dumps(obj, ensure_ascii=False)
    if len(txt) <= limit:
        return txt
    return txt[:limit] + "...(truncated)"


def _redact_secrets(text: str) -> str:
    return _SECRET_LINE_RE.sub(r"\1***REDACTED***", text)


def _resolve_workspace_path(raw_path: str) -> Optional[Path]:
    raw = str(raw_path or "").strip().strip('"').strip("'")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        cand_ai = (_WORKSPACE_AI / p).resolve()
        cand_bot = (_WORKSPACE_BOT / p).resolve()
        p = cand_ai if cand_ai.exists() else (cand_bot if cand_bot.exists() else cand_ai)
    else:
        try:
            p = p.resolve()
        except OSError:
            return None
    allowed_roots = [_WORKSPACE_AI.resolve()]
    if _WORKSPACE_BOT.exists():
        allowed_roots.append(_WORKSPACE_BOT.resolve())
    for root in allowed_roots:
        try:
            p.relative_to(root)
            return p
        except ValueError:
            continue
    return None


def _tail_error_lines(path: Path, max_bytes: int = 65536, max_lines: int = 20) -> list[str]:
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        hit_re = re.compile(r"(?:error|traceback|exception|401|404|502|503|failed|key_revoked|timeout|import_fail)", re.I)
        matched = [
            _redact_secrets(ln.strip())[:240]
            for ln in lines
            if ln.strip() and hit_re.search(ln) and "GET /health" not in ln and "GET /models" not in ln
        ]
        return matched[-max_lines:]
    except OSError:
        return []


def _reload_chat_gateway(url: str = "http://127.0.0.1:22300") -> dict[str, Any]:
    req = urllib.request.Request(
        url.rstrip("/") + "/config/reload",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with NO_PROXY_OPENER.open(req, timeout=4.0) as resp:
            return {"ok": True, "gateway": json.loads(resp.read().decode("utf-8", errors="replace"))}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


class TomoeAgentExecutor:
    """将 OpenAI Tool Calls 安全路由到 tomoe-ai 真实后端能力，并记录可验证执行回执。"""

    def __init__(
        self,
        service,
        *,
        selected_task: Optional[str] = None,
        max_actions: int = 30,
        allow_direct_dispatch: bool = True,
        aliases: tuple[tuple[str, str], ...] = (),
        teacher_chain_factory: Optional[Callable[[], Any]] = None,
        profile: Optional[str] = None,
        target_profiles: Optional[list[str]] = None,
    ):
        self.service = service
        self.selected_task = selected_task
        self.default_max_actions = max(1, min(100, int(max_actions or 30)))
        self.allow_direct_dispatch = bool(allow_direct_dispatch)
        self.aliases = aliases
        self.teacher_chain_factory = teacher_chain_factory or (lambda: build_default_chain(role="teacher"))
        cleaned_targets = [str(p).strip() for p in (target_profiles or []) if str(p or "").strip()]
        self.default_profile = str(profile or (cleaned_targets[0] if cleaned_targets else "tomoe1")).strip() or "tomoe1"
        self.target_profiles = cleaned_targets or [self.default_profile]

        self.traces: list[dict[str, Any]] = []
        self.last_goal: Optional[dict[str, Any]] = None
        self.last_distill_job: Optional[dict[str, Any]] = None
        self.last_screen: Optional[dict[str, Any]] = None
        self.last_self_heal: Optional[dict[str, Any]] = None
        self.last_hybrid: Optional[dict[str, Any]] = None
        self.performed_side_effect: bool = False

    def _rows(self) -> list[dict[str, Any]]:
        return self.service.rows()

    def _catalog(self) -> list[dict[str, Any]]:
        mission = getattr(self.service, "mission", None)
        if mission is not None:
            return mission.catalog()
        return self._rows()

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            res = {"ok": False, "error": f"未知工具：{name}"}
            self._record(name, args, res, f"未知工具 {name}")
            return res
        try:
            res, summary = handler(args or {})
        except Exception as exc:  # noqa: BLE001
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            summary = f"执行失败：{exc}"
        self._record(name, args or {}, res, summary)
        return res

    def _record(self, name: str, args: dict[str, Any], res: dict[str, Any], summary: str) -> None:
        self.traces.append({
            "tool": name,
            "label": TOOL_LABELS.get(name, name),
            "args": args,
            "ok": bool(res.get("ok", True)) if isinstance(res, dict) else True,
            "summary": summary[:220],
        })

    # ---- Concrete tools ----

    def _tool_list_tasks(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        flt = str(args.get("filter") or "runnable").strip().lower()
        kw = str(args.get("keyword") or "").strip().lower()
        cat = self._catalog()
        alias_matched_ids: set[str] = set()
        if kw:
            for alias, tid in (self.aliases or ()):
                al = str(alias or "").strip().lower()
                if al and (kw in al or al in kw):
                    alias_matched_ids.add(str(tid))
        filtered = []
        for r in cat:
            sup = bool(r.get("supported", True))
            verdict = str(r.get("verdict") or "")
            mode = str(r.get("execution_mode") or "")
            tid = str(r.get("task") or "")
            name = str(r.get("name") or "")
            if flt == "runnable" and not sup:
                continue
            if flt == "excluded" and sup:
                continue
            if flt == "needs_teacher" and (not sup or verdict in ("READY", "PARTIAL")):
                continue
            if flt == "small_model_ready" and (not sup or verdict not in ("READY", "PARTIAL")):
                continue
            if kw and (
                kw not in tid.lower()
                and kw not in name.lower()
                and tid not in alias_matched_ids
            ):
                continue
            item: dict[str, Any] = {
                "task": tid,
                "name": name,
                "verdict": verdict,
                "mode": mode,
            }
            if not sup:
                item["supported"] = False
            if kw or not sup:
                note = str(r.get("support_note") or "").strip()
                if note:
                    item["note"] = note[:120]
            filtered.append(item)
        res = {"ok": True, "filter": flt, "count": len(filtered), "tasks": filtered[:60]}
        return res, f"查到 {len(filtered)} 项任务（筛选：{flt}）"

    def _tool_get_runtime_status(self, _args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        snap = self.service.snapshot()
        mission = getattr(self.service, "mission", None)
        goal = mission.snapshot(self.default_profile) if mission else None
        all_goals = mission.snapshots() if (mission and hasattr(mission, "snapshots")) else ({self.default_profile: goal} if goal else {})
        perms = get_bot_permissions()
        llm_pub = public_llm_config(load_llm_config())
        res = {
            "ok": True,
            "default_profile": self.default_profile,
            "target_profiles": self.target_profiles,
            "selected_task": snap.get("selected_task"),
            "has_live_run": snap.get("has_live_run", False),
            "active_runs": snap.get("active_runs") or [],
            "latest_run": snap.get("latest_run"),
            "latest_summary": self.service.summary(snap.get("latest_run")),
            "current_goal": goal,
            "goals": {
                cfg: {
                    "id": g.get("id"),
                    "name": g.get("name"),
                    "state": g.get("state"),
                    "index": g.get("index"),
                    "steps": g.get("steps"),
                    "run_id": g.get("run_id"),
                    "reason": g.get("reason"),
                }
                for cfg, g in all_goals.items()
                if isinstance(g, dict)
            },
            "bot_permissions": perms,
            "llm_config": {
                "provider": llm_pub["provider"],
                "base_url": llm_pub["base_url"],
                "model": llm_pub["model"],
                "agent_model": llm_pub["agent_model"],
                "teacher_model": llm_pub["teacher_model"],
                "models": llm_pub["models"],
            },
        }
        g_states = "，".join(f"{k}:{v.get('state')}" for k, v in all_goals.items() if isinstance(v, dict)) or "无活动目标"
        return res, f"多窗口目标状态（{g_states}）；直接操作权限={'开启' if perms.get('direct_game_op') else '关闭'}"

    def _tool_get_small_model_status(self, _args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        cat = self._catalog()
        runnable = [r for r in cat if r.get("supported")]
        cfc_real, cfc_teacher, cfc_missing = [], [], []
        for r in runnable:
            t = r["task"]
            p = find_latest_cfc_checkpoint(t, config_name="tomoe1")
            if p is None:
                cfc_missing.append(t)
            elif p.parent.name.startswith("liquid-teacher-"):
                cfc_teacher.append(t)
            else:
                cfc_real.append(t)
        acc = registry.load_liquid_acceptance().get("summary") or {}
        train = training_status.build_status()
        weak = select_auto_weak_tasks(limit=5)
        distillable = list_distillable_tasks()
        res = {
            "ok": True,
            "runnable_count": len(runnable),
            "cfc_ready_count": len(cfc_real) + len(cfc_teacher),
            "cfc_real_log_count": len(cfc_real),
            "cfc_teacher_distilled_count": len(cfc_teacher),
            "cfc_missing_tasks": cfc_missing,
            "recommended_weak_tasks": weak,
            "distillable_tasks_count": len(distillable),
            "acceptance_summary": acc,
            "autotrain": {
                "alive": train.get("alive"),
                "state": train.get("state_label") or train.get("state"),
                "cycle": train.get("cycle"),
                "progress": train.get("progress"),
            },
        }
        return res, f"小模型就绪 {len(cfc_real) + len(cfc_teacher)}/{len(runnable)}（带教蒸馏 {len(cfc_teacher)} 项，推荐强化：{', '.join(weak[:3])}）"

    def _tool_inspect_screen(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        profile = str(args.get("profile") or self.default_profile or "tomoe1").strip() or "tomoe1"
        auto_launch = bool(args.get("auto_launch", True))
        rec = capture_and_recognize(profile)
        auto_launched_note = ""
        if not rec.get("ok") and auto_launch:
            err_l = str(rec.get("error") or "").lower()
            offline_hint = any(k in err_l for k in ("not online", "offline", "not found", "connect", "screenshot_failed", "adberror", "device"))
            if offline_hint and "permission_denied" not in err_l:
                ens = emulator_manager.ensure_ready(profile, launch_emulator=True, launch_game=True)
                if ens.get("emulator_launched_count") or ens.get("game_launched_count"):
                    self.performed_side_effect = True
                    auto_launched_note = f"（已自动拉起模拟器/游戏：{ens.get('summary') or '就绪'}）"
                if ens.get("ok"):
                    time.sleep(2.5)
                    rec = capture_and_recognize(profile)
                else:
                    rec = dict(rec, auto_launch_attempted=True, auto_launch_result=ens)
        self.last_screen = rec
        if not rec.get("ok"):
            return rec, f"识图未成功{auto_launched_note}：{rec.get('error')}"
        btns = [b.get("label") for b in (rec.get("visible_safe_buttons") or [])[:10]]
        compact = {
            "ok": True,
            "profile": profile,
            "page_guess": rec.get("page_guess"),
            "confidence": rec.get("confidence"),
            "fusion_mode": rec.get("fusion_mode"),
            "visible_safe_buttons": btns,
            "ocr_text_summary": str(rec.get("ocr_text_summary") or "")[:300],
            "screenshot_path": rec.get("screenshot_path"),
            **({"auto_launched": True} if auto_launched_note else {}),
        }
        return compact, f"识别画面为 {rec.get('page_guess')}，发现 {len(btns)} 个安全按钮{auto_launched_note}"

    def _tool_lookup_game_guide(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        rows = self._rows()
        tid = _resolve_task_id(str(args.get("task") or self.selected_task or ""), rows, self.aliases)
        if not tid:
            return {"ok": False, "error": f"未识别到任务：{args.get('task')}"}, "未识别到任务"
        page = args.get("page")
        enable_web = bool(args.get("enable_web", True))
        guide = oas_guide_summary(tid, page, self.service.oas)
        dossier = lookup_references(tid, page=page, oas_repo=self.service.oas, enable_web=enable_web)
        cands = candidate_labels_for_page(tid, page, self.service.oas)
        res = {
            "ok": True,
            "task": tid,
            "name": dossier.get("name") or tid,
            "sources_used": dossier.get("sources_used") or [],
            "guide_summary": str(guide.get("summary_text") or "")[:1200],
            "reference_text": str(dossier.get("formatted_text") or "")[:1200],
            "page_candidates": cands[:12],
        }
        return res, f"已查阅 {res['name']}({tid}) 指南与资料（来源：{len(res['sources_used'])} 个）"

    def _tool_check_action_safety(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        target = str(args.get("target") or "").strip()
        if not target:
            return {"ok": False, "error": "target required"}, "缺少 target"
        cls = action_policy.classify(target)
        safe = cls != "deny"
        res = {"ok": True, "target": target, "class": cls, "safe": safe}
        return res, f"安全校验 {target} -> {'放行' if safe else '安全护栏拦截(deny)'}"

    def _tool_hybrid_teach_decide(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        rows = self._rows()
        tid = _resolve_task_id(str(args.get("task") or self.selected_task or ""), rows, self.aliases)
        if not tid:
            return {"ok": False, "error": f"未识别到任务：{args.get('task')}"}, "未识别到任务"
        page = args.get("page")
        vis = args.get("visible_candidates")
        use_live = bool(args.get("use_live_screen", False))
        profile = str(args.get("profile") or self.default_profile or "tomoe1").strip() or "tomoe1"
        if use_live:
            rec = capture_and_recognize(profile)
            self.last_screen = rec
            if not rec.get("ok"):
                return {"ok": False, "error": rec.get("error")}, f"实时截屏失败：{rec.get('error')}"
            page = rec.get("page_guess") or page or "page_main"
            if not vis:
                vis = [b["label"] for b in (rec.get("visible_safe_buttons") or []) if b.get("label")]
        page = str(page or "page_main")
        guide = oas_guide_summary(tid, page, self.service.oas).get("summary_text")
        legal_override = (lambda s, **k: list(vis)) if isinstance(vis, list) and vis else None
        llm_fn = self.teacher_chain_factory().as_callable()
        dec = hybrid_route(
            {"task": tid, "page": page},
            task=tid,
            user_goal=args.get("user_goal"),
            llm=llm_fn,
            legal_fn=legal_override,
            oas_guide=guide,
            enable_reference_fallback=True,
            oas_repo=self.service.oas,
        )
        out = {"ok": True, **dec.to_dict(), "task": tid, "page": page}
        self.last_hybrid = out
        return out, f"带教研判({tid}@{page}) -> 选中 {dec.action or '弃权停下'}（模型：{dec.used_model or dec.source}）"

    def _tool_prepare_goal(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        mission = getattr(self.service, "mission", None)
        if mission is None:
            return {"ok": False, "error": "任务目标服务未就绪"}, "任务目标服务未就绪"
        rows = self._rows()
        catalog = mission.catalog()
        raw_tasks = args.get("tasks") or []
        if isinstance(raw_tasks, str):
            raw_tasks = [raw_tasks]
        raw_exclude = args.get("exclude") or []
        if isinstance(raw_exclude, str):
            raw_exclude = [raw_exclude]
        excluded_ids = {
            tid for item in raw_exclude
            if (tid := _resolve_task_id(str(item), rows, self.aliases)) is not None
        }

        steps: list[str] = []
        tokens_lower = {str(x).strip().lower() for x in raw_tasks}
        if "all_runnable" in tokens_lower or "all" in tokens_lower:
            sup_ids = [r["task"] for r in catalog if r.get("supported") and r["task"] not in excluded_ids]
            steps = order_runnable_tasks(sup_ids, self.service.oas) or sup_ids
        elif "needs_teacher" in tokens_lower or "needs_teacher_tasks" in tokens_lower:
            sup_ids = [
                r["task"] for r in catalog
                if r.get("supported") and r.get("verdict") not in ("READY", "PARTIAL") and r["task"] not in excluded_ids
            ]
            steps = order_runnable_tasks(sup_ids, self.service.oas) or sup_ids
        else:
            for item in raw_tasks:
                tid = _resolve_task_id(str(item), rows, self.aliases)
                if tid and tid not in excluded_ids and tid not in steps:
                    steps.append(tid)

        if not steps:
            return {"ok": False, "error": f"未能解析出可执行任务（传入：{raw_tasks}）"}, "未能解析任务列表"

        budget = max(1, min(100, int(args.get("max_actions") or self.default_max_actions)))
        auto_cont = bool(args.get("auto_continue", False))
        name = str(args.get("name") or "").strip()
        raw_profiles = args.get("profiles")
        target_profs: list[str] = []
        if isinstance(raw_profiles, list) and raw_profiles:
            for p in raw_profiles:
                c = str(p or "").strip()
                if c and c not in target_profs:
                    target_profs.append(c)
        elif args.get("profile") or args.get("config"):
            target_profs = [str(args.get("profile") or args.get("config")).strip()]
        else:
            target_profs = list(self.target_profiles or [self.default_profile])

        if len(target_profs) > 1 and hasattr(mission, "batch_prepare"):
            bp = mission.batch_prepare(target_profs, steps, budget, text=name, auto_continue=auto_cont)
            first_g = next((v.get("goal") for v in (bp.get("results") or {}).values() if v.get("ok")), None)
            if first_g:
                self.last_goal = first_g
            self.performed_side_effect = True
            ok_names = [k for k, v in (bp.get("results") or {}).items() if v.get("ok")]
            return bp, f"已为 {len(ok_names)}/{len(target_profs)} 个窗口（{', '.join(ok_names)}）保存目标（每窗口 {len(steps)} 步）"

        profile = target_profs[0] if target_profs else (self.default_profile or "tomoe1")
        goal = mission.prepare(steps, budget, name, auto_continue=auto_cont, config=profile)
        self.last_goal = goal
        self.performed_side_effect = True
        return {
            "ok": True,
            "goal": {
                "id": goal["id"],
                "config": goal.get("config", profile),
                "name": goal["name"],
                "state": goal["state"],
                "steps": goal["steps"],
                "budget": goal["budget"],
                "auto_continue": goal["auto_continue"],
                "reason": goal["reason"],
            },
        }, f"已为窗口 {profile} 保存目标「{goal['name']}」（共 {len(goal['steps'])} 步，状态：{goal['state']}）"

    def _tool_start_goal_execution(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        mission = getattr(self.service, "mission", None)
        if mission is None:
            return {"ok": False, "error": "任务目标服务未就绪"}, "任务目标服务未就绪"
        perms = get_bot_permissions()
        if not self.allow_direct_dispatch or not perms.get("direct_game_op"):
            return {
                "ok": False,
                "error": "permission_required: 当前未开启 direct_game_op（直接操作游戏）权限，目标已保存在任务中心，请用户点击气泡内『确认启动』或在权限面板授权。",
                "permissions": perms,
            }, "未开启直接操作权限，需用户点击确认启动"
        auto_cont = args.get("auto_continue")
        if auto_cont is not None:
            auto_cont = bool(auto_cont)
        raw_profiles = args.get("profiles")
        if isinstance(raw_profiles, list) and raw_profiles and hasattr(mission, "batch_resume"):
            profs = None if any(str(x).strip().lower() in ("all", "all_paused", "*") for x in raw_profiles) else [str(x).strip() for x in raw_profiles if str(x).strip()]
            token = f"agent-batch-{uuid.uuid4().hex[:12]}"
            res = mission.batch_resume(True, token, profiles=profs, auto_continue=auto_cont)
            self.performed_side_effect = True
            return res, f"已批量派发 {res.get('started_count', 0)} 个窗口执行"
        req_profile = str(args.get("profile") or args.get("config") or "").strip() or None
        cur_goal = mission.snapshot(req_profile or self.default_profile)
        gid = str(args.get("goal_id") or (cur_goal or {}).get("id") or "").strip()
        if not gid:
            return {"ok": False, "error": "当前窗口没有已准备好的目标，请先调用 prepare_goal"}, "缺少已保存目标"
        token = f"agent-{uuid.uuid4().hex[:16]}"
        goal = mission.resume(gid, confirmed=True, token=token, auto_continue=auto_cont)
        self.last_goal = goal
        self.performed_side_effect = True
        return {
            "ok": goal.get("state") in ("running", "dispatching"),
            "goal": {
                "id": goal["id"],
                "config": goal.get("config"),
                "name": goal["name"],
                "state": goal["state"],
                "run_id": goal.get("run_id"),
                "index": goal.get("index"),
                "steps": goal.get("steps"),
                "reason": goal.get("reason"),
            },
        }, f"已派发窗口 {goal.get('config') or self.default_profile} 目标执行（状态：{goal['state']}，run_id：{goal.get('run_id') or '无'}）"

    def _tool_stop_active_run(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        mission = getattr(self.service, "mission", None)
        req_prof = str(args.get("profile") or "").strip()
        raw_profs = args.get("profiles")
        stop_all = req_prof.lower() in ("all", "*", "全部", "所有")
        target_profs: list[str] | None = None
        if stop_all:
            target_profs = None
        elif isinstance(raw_profs, list) and raw_profs:
            target_profs = [str(p).strip() for p in raw_profs if str(p).strip()]
        elif req_prof:
            target_profs = [req_prof]
        elif len(self.target_profiles) > 1:
            target_profs = list(self.target_profiles)
        else:
            # Default: stop active run on default_profile; if none, stop all for backward compat
            has_on_default = any(
                r.get("status") in ("running", "stopping") and r.get("config") == self.default_profile
                for r in self.service.manager.list()
            )
            target_profs = [self.default_profile] if has_on_default else None

        if mission is not None and hasattr(mission, "batch_pause"):
            bp = mission.batch_pause(profiles=target_profs)
            self.performed_side_effect = True
            stopped_ids = bp.get("stopped_run_ids") or []
            paused_list = bp.get("paused") or []
            scope_desc = "全部窗口" if target_profs is None else ", ".join(target_profs)
            return {
                "ok": True,
                "scope": scope_desc,
                "stopped_run_ids": stopped_ids,
                "paused": paused_list,
            }, f"已请求停止/暂停 {scope_desc}（停止运行 {len(stopped_ids)} 个，暂停目标 {len(paused_list)} 个）"

        stopped_ids = []
        for r in self.service.manager.list():
            if r.get("status") in ("running", "stopping"):
                if target_profs is None or r.get("config") in target_profs:
                    if self.service.manager.stop(r["id"]):
                        stopped_ids.append(r["id"])
        goal = mission.snapshot(self.default_profile) if mission else None
        if mission and goal and goal.get("state") in ("running", "dispatching", "pausing"):
            goal = mission.pause(goal["id"])
            self.last_goal = goal
        self.performed_side_effect = True
        return {
            "ok": True,
            "stopped_run_ids": stopped_ids,
            "goal_state": (goal or {}).get("state"),
        }, f"已请求停止 {len(stopped_ids)} 个运行中任务"

    def _tool_self_heal_screen(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        profile = str(args.get("profile") or self.default_profile or "tomoe1").strip() or "tomoe1"
        raw_task = args.get("task")
        tid = _resolve_task_id(str(raw_task or ""), self._rows(), self.aliases) if raw_task else self.selected_task
        max_clicks = max(1, min(3, int(args.get("max_clicks") or 2)))
        heal = self_heal_screen(
            profile,
            task=tid,
            max_clicks=max_clicks,
            use_llm=True,
            llm=self.teacher_chain_factory().as_callable(),
            user_goal=args.get("user_goal"),
        )
        self.last_self_heal = heal
        if heal.get("ok"):
            self.performed_side_effect = True
        acts = heal.get("actions_taken") or []
        return heal, f"安全自愈：{'成功' if heal.get('ok') else '未生效'}，点击 {len(acts)} 次，恢复后画面 {heal.get('page_after') or '未知'}"

    def _tool_start_teacher_distill(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        rows = self._rows()
        raw_tasks = args.get("tasks")
        resolved: Any = None
        if isinstance(raw_tasks, list) and raw_tasks:
            lows = {str(x).strip().lower() for x in raw_tasks}
            if "auto_weak" in lows or "auto" in lows:
                resolved = "auto_weak"
            else:
                resolved = [
                    _resolve_task_id(str(x), rows, self.aliases) or str(x).strip()
                    for x in raw_tasks
                    if str(x).strip()
                ]
        elif isinstance(raw_tasks, str) and raw_tasks.strip():
            resolved = raw_tasks.strip()
        else:
            resolved = "auto_weak"

        job = distill_manager.start(
            tasks=resolved,
            consult_llm=bool(args.get("consult_llm", True)),
            dataset_only=bool(args.get("dataset_only", False)),
            epochs=int(args.get("epochs") or 12),
            auto_limit=int(args.get("auto_limit") or 3),
        )
        self.last_distill_job = job
        self.performed_side_effect = True
        return {"ok": True, "job": job}, f"已启动后台大模型带教蒸馏作业 {job['id']}（任务：{', '.join(job.get('tasks') or [])}）"

    def _tool_get_distill_status(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        jid = str(args.get("job_id") or "").strip()
        if jid:
            j = distill_manager.get_job(jid)
            if not j:
                return {"ok": False, "error": f"未找到蒸馏作业 {jid}"}, f"未找到作业 {jid}"
            self.last_distill_job = j
            return {"ok": True, "job": j}, f"作业 {jid} 状态：{j['status']}（耗时 {j['elapsed_s']}s）"
        jobs = distill_manager.list_jobs()
        weak = select_auto_weak_tasks(limit=5)
        if jobs:
            self.last_distill_job = jobs[0]
        return {
            "ok": True,
            "jobs_count": len(jobs),
            "recent_jobs": jobs[:5],
            "recommended_weak_tasks": weak,
        }, f"共 {len(jobs)} 条带教蒸馏记录；推荐强化任务：{', '.join(weak[:3])}"

    def _tool_list_emulators(self, _args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        rows = emulator_manager.list_instances(include_game=True)
        running_n = sum(1 for r in rows if r.get("emulator_running") or r.get("adb_online"))
        fg_n = sum(1 for r in rows if r.get("game_state") == "foreground")
        res = {
            "ok": True,
            "count": len(rows),
            "running_count": running_n,
            "game_foreground_count": fg_n,
            "instances": rows,
        }
        brief = "；".join(
            f"{r.get('name') or r.get('profile')}({r.get('serial') or r.get('vm_index')})="
            f"模拟器{'运行中' if r.get('emulator_running') else '未启动'}/游戏{r.get('game_state')}"
            for r in rows[:6]
        )
        return res, f"共发现 {len(rows)} 个模拟器（运行中 {running_n}，阴阳师前台 {fg_n}）" + (f"：{brief}" if brief else "")

    def _tool_launch_emulator_and_game(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        target = str(args.get("target") or "configured").strip() or "configured"
        launch_emu = bool(args.get("launch_emulator", True))
        launch_game = bool(args.get("launch_game", True))
        res = emulator_manager.ensure_ready(
            target,
            launch_emulator=launch_emu,
            launch_game=launch_game,
        )
        if res.get("emulator_launched_count") or res.get("game_launched_count"):
            self.performed_side_effect = True
        summary = res.get("summary") or (res.get("error") or f"处理目标 {target}")
        return res, summary

    def _tool_diagnose_system(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        check_llm = bool(args.get("check_llm_upstream", True))
        include_emu = bool(args.get("include_emulators", True))
        issues: list[str] = []

        # 1. LLM API 配置、熔断与上游可达性
        llm_cfg = load_llm_config()
        llm_pub = public_llm_config(llm_cfg)
        circuit = circuit_breaker_snapshot()
        llm_probe: dict[str, Any] = {"skipped": not check_llm}
        if check_llm:
            try:
                chain = build_default_chain(role="agent")
                llm_probe = chain.fetch_models(timeout=8.0)
                if not llm_probe.get("ok"):
                    issues.append(f"主 LLM API({llm_pub['provider']}@{llm_pub['base_url']}) /models 探测失败：{llm_probe.get('error')}")
            except Exception as exc:  # noqa: BLE001
                llm_probe = {"ok": False, "error": str(exc)[:240]}
                issues.append(f"主 LLM API 探测异常：{exc}")

        # 2. 22300 对话网关健康
        gw_health: dict[str, Any] = {}
        try:
            gw_url = "http://127.0.0.1:22300/health?refresh=true" if check_llm else "http://127.0.0.1:22300/health"
            gw_timeout = 12.0 if check_llm else 4.0
            with NO_PROXY_OPENER.open(gw_url, timeout=gw_timeout) as resp:
                gw_health = json.loads(resp.read().decode("utf-8", errors="replace"))
            if str(gw_health.get("status") or "").lower() != "ok":
                issues.append(f"22300 对话网关状态异常：{gw_health.get('status')}（{gw_health.get('upstream_error')}）")
        except Exception as exc:  # noqa: BLE001
            gw_health = {"status": "offline", "error": str(exc)[:180]}
            issues.append(f"22300 对话网关不可达：{exc}")

        # 3. 当前目标是否阻塞 + 最近一次运行报错事件
        snap = self.service.snapshot()
        mission = getattr(self.service, "mission", None)
        goal = mission.snapshot(self.default_profile) if mission else None
        goal_diag = None
        if isinstance(goal, dict):
            goal_diag = {
                "id": goal.get("id"),
                "name": goal.get("name"),
                "state": goal.get("state"),
                "reason": goal.get("reason"),
                "steps_count": len(goal.get("steps") or []),
                "blocking_new_goal": goal.get("state") in ("needs_verification", "running", "dispatching", "pausing"),
            }
            if goal_diag["blocking_new_goal"] and goal.get("state") != "running":
                issues.append(f"旧目标「{goal.get('name')}」处于 {goal.get('state')}，会阻塞创建新目标（原因：{goal.get('reason')}）")

        latest = snap.get("latest_run") or {}
        latest_events = [
            ev for ev in (latest.get("events") or [])[-12:]
            if isinstance(ev, dict)
        ]
        event_errors = [
            ev for ev in latest_events
            if ev.get("error") or ev.get("event") in ("import_fail", "error") or ev.get("type") == "error"
        ]
        if (latest.get("stats") or {}).get("error"):
            issues.append(f"最近任务({latest.get('task')})报错：{(latest.get('stats') or {}).get('error')}")
        for ev in event_errors[:3]:
            issues.append(f"最近任务事件异常({ev.get('type')}/{ev.get('event')}): {str(ev.get('error') or '')[:160]}")

        # 4. 关键 Python 依赖检测
        pkgs = ("websockets", "cv2", "onnxruntime", "torch", "fastapi", "uvicorn", "numpy", "PIL")
        deps = {name: (importlib.util.find_spec(name) is not None) for name in pkgs}
        missing_deps = [k for k, ok in deps.items() if not ok]
        if missing_deps:
            issues.append(f"当前 Python 环境缺少依赖：{', '.join(missing_deps)}")

        # 5. 日志近期报错行
        server_log_errs = _tail_error_lines(_WORKSPACE_AI / "models" / "server.log", max_lines=10)
        bot_log_errs = _tail_error_lines(_WORKSPACE_BOT / "model-start.log", max_lines=8)

        # 6. 多开模拟器状态
        emu_brief: dict[str, Any] = {"skipped": not include_emu}
        if include_emu:
            try:
                rows = emulator_manager.list_instances(include_game=True)
                emu_brief = {
                    "count": len(rows),
                    "running_count": sum(1 for r in rows if r.get("emulator_running") or r.get("adb_online")),
                    "game_foreground_count": sum(1 for r in rows if r.get("game_state") == "foreground"),
                    "instances": [
                        {
                            "profile": r.get("profile"),
                            "name": r.get("name"),
                            "serial": r.get("serial"),
                            "emulator_running": r.get("emulator_running"),
                            "adb_online": r.get("adb_online"),
                            "game_state": r.get("game_state"),
                            "is_configured_profile": r.get("is_configured_profile"),
                        }
                        for r in rows[:6]
                    ],
                }
                offline_cfg = [r.get("profile") for r in rows if r.get("is_configured_profile") and not r.get("adb_online")]
                if offline_cfg:
                    issues.append(f"已配置模拟器未在线：{', '.join(str(x) for x in offline_cfg)}")
            except Exception as exc:  # noqa: BLE001
                emu_brief = {"ok": False, "error": str(exc)[:180]}

        res = {
            "ok": True,
            "issues_count": len(issues),
            "issues": issues,
            "llm": {
                "provider": llm_pub["provider"],
                "base_url": llm_pub["base_url"],
                "model": llm_pub["model"],
                "agent_model": llm_pub["agent_model"],
                "models": llm_pub["models"],
                "fallback_to_kilo": llm_pub["fallback_to_kilo"],
                "circuit_breaker": circuit,
                "models_probe": {
                    "ok": llm_probe.get("ok"),
                    "models_count": len(llm_probe.get("models") or []),
                    "error": llm_probe.get("error"),
                },
            },
            "chat_gateway_22300": {
                "status": gw_health.get("status"),
                "provider": gw_health.get("provider"),
                "model": gw_health.get("model"),
                "upstream_reachable": gw_health.get("upstream_reachable"),
                "upstream_error": gw_health.get("upstream_error") or gw_health.get("error"),
            },
            "current_goal": goal_diag,
            "latest_run": {
                "id": latest.get("id"),
                "task": latest.get("task"),
                "name": latest.get("name"),
                "status": latest.get("status"),
                "reason": latest.get("reason") or (latest.get("stats") or {}).get("reason"),
                "error": (latest.get("stats") or {}).get("error"),
                "event_errors": event_errors[:5],
            },
            "python_executable": sys.executable,
            "dependencies": deps,
            "missing_dependencies": missing_deps,
            "server_log_recent_errors": server_log_errs[-6:],
            "bot_log_recent_errors": bot_log_errs[-5:],
            "emulators": emu_brief,
            "bot_permissions": get_bot_permissions(),
        }
        return res, f"系统全面排查完成：发现 {len(issues)} 项异常" + (f"（首要：{issues[0][:70]}）" if issues else "（各项核心健康）")

    def _tool_test_and_switch_llm_api(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        action = str(args.get("action") or "test").strip().lower()
        if action == "test":
            report = test_llm_endpoint(test_tools=True, test_teacher=True)
            ok = bool(report.get("ok"))
            return report, (
                f"API 体检通过（model={report.get('used_model')}, tools_ok={report.get('tools_ok')}, teacher_ok={report.get('teacher_json_ok')}）"
                if ok else
                f"API 体检失败：{report.get('chat_error') or report.get('models_error') or '未知错误'}"
            )
        if action == "clear_circuit_breaker":
            clear_shared_demotions()
            return {"ok": True, "circuit_breaker": circuit_breaker_snapshot()}, "已清空 LLM 供应商熔断与降级缓存"
        if action == "switch_to_healthy_kilo":
            preferred = list(DEFAULT_KILO_MODELS)
            # 尽力探测 Kilo 免费列表，过滤掉已下架模型
            try:
                from .llm_provider_chain import KILO_DEFAULT, KILO_UA, Provider, ProviderChain
                kilo_probe = ProviderChain([Provider("kilo", KILO_DEFAULT, preferred, user_agent=KILO_UA)]).fetch_models(timeout=10.0)
                live_ids = set(kilo_probe.get("models") or [])
                if live_ids:
                    filtered = [m for m in preferred if m in live_ids]
                    if filtered:
                        preferred = filtered
            except Exception:
                pass
            saved = save_llm_config({
                "provider": "kilo",
                "base_url": "https://api.kilo.ai/api/gateway",
                "model": preferred[0],
                "agent_model": preferred[0],
                "teacher_model": preferred[0],
                "models": preferred,
                "kilo_models": preferred,
                "supports_vision": True,
                "supports_tools": True,
                "agent_tools_enabled": True,
                "fallback_to_kilo": True,
            })
            gw = _reload_chat_gateway()
            self.performed_side_effect = True
            return {
                "ok": True,
                "config": public_llm_config(saved),
                "chat_gateway_reload": gw,
            }, f"已切换至 Kilo 免费池（主模型：{preferred[0]}，22300重载={'成功' if gw.get('ok') else '未在线'}）"
        if action == "activate_profile":
            pname = str(args.get("profile_name") or "").strip()
            if not pname:
                return {"ok": False, "error": "缺少 profile_name"}, "缺少方案名称"
            saved = activate_llm_profile(pname)
            gw = _reload_chat_gateway()
            self.performed_side_effect = True
            return {
                "ok": True,
                "config": public_llm_config(saved),
                "chat_gateway_reload": gw,
            }, f"已启用 API 方案「{pname}」（模型：{saved.get('model')}）"
        if action == "update_model":
            mid = str(args.get("model") or "").strip()
            if not mid:
                return {"ok": False, "error": "缺少 model"}, "缺少模型 ID"
            saved = save_llm_config({"model": mid, "agent_model": mid, "teacher_model": mid})
            gw = _reload_chat_gateway()
            self.performed_side_effect = True
            return {
                "ok": True,
                "config": public_llm_config(saved),
                "chat_gateway_reload": gw,
            }, f"已切换主/代理/带教模型为 {mid}"
        return {"ok": False, "error": f"不支持的 action: {action}"}, f"不支持的动作 {action}"

    def _tool_manage_stuck_goal(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        mission = getattr(self.service, "mission", None)
        if mission is None:
            return {"ok": False, "error": "任务目标服务未就绪"}, "任务目标服务未就绪"
        action = str(args.get("action") or "status").strip().lower()
        req_profile = str(args.get("profile") or args.get("config") or "").strip() or self.default_profile
        cur = mission.snapshot(req_profile)
        if not cur:
            return {"ok": True, "goal": None, "blocking": False}, "当前没有任务目标"
        state = str(cur.get("state") or "")
        if action == "status":
            return {
                "ok": True,
                "goal": {
                    "id": cur.get("id"),
                    "name": cur.get("name"),
                    "state": state,
                    "reason": cur.get("reason"),
                    "steps": cur.get("steps"),
                },
                "blocking": state in ("needs_verification", "running", "dispatching", "pausing"),
            }, f"当前目标「{cur.get('name')}」状态：{state}"
        if action == "abandon":
            if state in ("running", "dispatching", "pausing"):
                return {
                    "ok": False,
                    "error": f"目标当前处于 {state}，请先调用 stop_active_run 停止后再搁置。",
                    "goal_id": cur.get("id"),
                }, f"目标仍在 {state}，拒绝直接搁置"
            updated = mission.abandon(cur["id"])
            self.last_goal = updated
            self.performed_side_effect = True
            return {
                "ok": True,
                "abandoned_goal_id": cur["id"],
                "goal": {
                    "id": updated.get("id"),
                    "name": updated.get("name"),
                    "state": updated.get("state"),
                    "reason": updated.get("reason"),
                },
            }, f"已安全搁置旧目标「{cur.get('name')}」(id={cur['id']})，现可创建新目标"
        return {"ok": False, "error": f"未知 action: {action}"}, f"未知动作 {action}"

    def _tool_inspect_workspace_file(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        raw_path = str(args.get("path") or "").strip()
        target = _resolve_workspace_path(raw_path)
        if target is None:
            return {"ok": False, "error": f"路径不允许或无效（仅允许 F:\\tomoe-ai 与 F:\\tomoe-bot 内文件）：{raw_path}"}, "路径越界被拒绝"
        if not target.is_file():
            return {"ok": False, "error": f"文件不存在：{target}"}, f"文件不存在：{target.name}"
        try:
            tail_n = args.get("tail_lines")
            if tail_n is not None:
                n = max(1, min(120, int(tail_n)))
                size = target.stat().st_size
                with target.open("rb") as fh:
                    if size > 131072:
                        fh.seek(size - 131072)
                    text = fh.read().decode("utf-8", errors="replace")
                lines = text.splitlines()[-n:]
                content = "\n".join(_redact_secrets(ln) for ln in lines)
                return {
                    "ok": True,
                    "path": str(target),
                    "mode": "tail",
                    "lines_returned": len(lines),
                    "content": content[:3200],
                }, f"已读取 {target.name} 尾部 {len(lines)} 行"
            start_line = max(1, int(args.get("start_line") or 1))
            end_line = max(start_line, min(start_line + 149, int(args.get("end_line") or (start_line + 99))))
            all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            sliced = all_lines[start_line - 1:end_line]
            numbered = [f"{start_line + i}: {_redact_secrets(ln)}" for i, ln in enumerate(sliced)]
            return {
                "ok": True,
                "path": str(target),
                "total_lines": len(all_lines),
                "start_line": start_line,
                "end_line": start_line + len(sliced) - 1,
                "content": "\n".join(numbered)[:3200],
            }, f"已查看 {target.name} 第 {start_line}-{start_line + max(len(sliced) - 1, 0)} 行"
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"读取失败：{exc}"}, f"读取 {target.name} 失败"

    def _tool_repair_environment_or_service(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        perms = get_bot_permissions()
        if not self.allow_direct_dispatch or not perms.get("direct_game_op"):
            return {
                "ok": False,
                "error": "permission_required: 需要开启 direct_game_op 权限才能执行环境与服务修复。",
            }, "未开启直接操作权限"
        action = str(args.get("action") or "").strip().lower()
        if action == "reload_chat_gateway":
            gw = _reload_chat_gateway()
            if gw.get("ok"):
                self.performed_side_effect = True
            return gw, "已热重载 22300 对话网关" if gw.get("ok") else f"22300 网关重载失败：{gw.get('error')}"
        if action == "install_python_package":
            pkg = str(args.get("package") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", pkg):
                return {"ok": False, "error": f"非法的包名：{pkg}"}, "非法包名被拒绝"
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg],
                capture_output=True,
                text=True,
                timeout=90,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            mod_name = pkg.replace("-", "_")
            ok = proc.returncode == 0
            if ok:
                self.performed_side_effect = True
            return {
                "ok": ok,
                "package": pkg,
                "python": sys.executable,
                "returncode": proc.returncode,
                "import_found": importlib.util.find_spec(mod_name) is not None,
                "stdout_tail": (proc.stdout or "")[-600:],
                "stderr_tail": (proc.stderr or "")[-600:],
            }, f"pip install {pkg} {'成功' if ok else '失败(code=' + str(proc.returncode) + ')'}"
        if action == "restart_adb":
            adb = emulator_manager.resolve_adb_path()
            if not adb:
                return {"ok": False, "error": "未找到 adb.exe"}, "未找到 adb.exe"
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run([adb, "kill-server"], capture_output=True, timeout=15, creationflags=cflags)
            start_p = subprocess.run([adb, "start-server"], capture_output=True, text=True, timeout=20, creationflags=cflags)
            reconnected = []
            for inst in emulator_manager.list_instances(include_game=False):
                ser = inst.get("serial")
                if ser and inst.get("emulator_running"):
                    cp = subprocess.run([adb, "connect", str(ser)], capture_output=True, text=True, timeout=10, creationflags=cflags)
                    reconnected.append({"serial": ser, "out": (cp.stdout or cp.stderr or "").strip()[:120]})
            self.performed_side_effect = True
            return {
                "ok": start_p.returncode == 0,
                "adb": adb,
                "reconnected": reconnected,
            }, f"已重启 ADB 服务并尝试重连 {len(reconnected)} 个运行中模拟器"
        return {"ok": False, "error": f"不支持的修复动作：{action}"}, f"不支持的动作 {action}"

    def _tool_patch_workspace_file(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        perms = get_bot_permissions()
        if not self.allow_direct_dispatch or not perms.get("direct_game_op"):
            return {
                "ok": False,
                "error": "permission_required: 需要开启 direct_game_op 权限才能修改项目文件。",
            }, "未开启直接操作权限"
        raw_path = str(args.get("path") or "").strip()
        old_text = str(args.get("old_text") or "")
        new_text = str(args.get("new_text") or "")
        reason = str(args.get("reason") or "agent_patch").strip()[:160]
        target = _resolve_workspace_path(raw_path)
        if target is None or not target.is_file():
            return {"ok": False, "error": f"目标文件无效或不在工作区内：{raw_path}"}, "路径无效"
        if target.name in _ALLOWED_EDIT_FORBIDDEN_NAMES:
            return {"ok": False, "error": f"安全护栏禁止修改 {target.name}"}, f"安全护栏拒绝修改 {target.name}"
        if not old_text:
            return {"ok": False, "error": "old_text 不能为空"}, "缺少 old_text"
        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count != 1:
            return {"ok": False, "error": f"old_text 在 {target.name} 中匹配了 {count} 次（必须唯一匹配 1 次）"}, f"匹配次数={count}，未修改"

        bak_dir = _WORKSPACE_AI / "backups" / "agent_edits"
        bak_dir.mkdir(parents=True, exist_ok=True)
        bak_path = bak_dir / f"{target.name}.{int(time.time())}.bak"
        shutil.copy2(target, bak_path)

        updated = original.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")

        # 语法/格式校验，失败自动回滚
        try:
            if target.suffix.lower() == ".py":
                py_compile.compile(str(target), doraise=True)
            elif target.suffix.lower() == ".json":
                json.loads(updated)
        except Exception as exc:  # noqa: BLE001
            target.write_text(original, encoding="utf-8")
            return {
                "ok": False,
                "rolled_back": True,
                "error": f"语法/JSON 校验失败并已自动回滚：{exc}",
            }, f"校验失败已自动回滚 {target.name}"

        self.performed_side_effect = True
        return {
            "ok": True,
            "path": str(target),
            "backup_path": str(bak_path),
            "reason": reason,
            "validated": True,
        }, f"已修复 {target.name}（已备份并校验通过）"


def run_agent_turn(
    service,
    text: str,
    *,
    selected_task: Optional[str] = None,
    max_actions: int = 30,
    history: Optional[list[dict[str, Any]]] = None,
    model: Optional[str] = None,
    allow_direct_dispatch: bool = True,
    chain=None,
    teacher_chain_factory: Optional[Callable[[], Any]] = None,
    aliases: tuple[tuple[str, str], ...] = (),
    profile: Optional[str] = None,
    target_profiles: Optional[list[str]] = None,
) -> dict[str, Any]:
    """执行一轮完整的『思考 -> 调工具干活 -> 汇总真实结果』代理循环。"""
    t0 = time.monotonic()
    agent_chain = chain or build_default_chain(role="agent")
    executor = TomoeAgentExecutor(
        service,
        selected_task=selected_task,
        max_actions=max_actions,
        allow_direct_dispatch=allow_direct_dispatch,
        aliases=aliases,
        teacher_chain_factory=teacher_chain_factory,
        profile=profile,
        target_profiles=target_profiles,
    )

    snap = service.snapshot()
    perms = get_bot_permissions()
    mission = getattr(service, "mission", None)
    goal_brief = mission.snapshot(executor.default_profile) if mission else None
    all_goals = mission.snapshots() if (mission and hasattr(mission, "snapshots")) else {}
    runtime_brief = {
        "default_profile": executor.default_profile,
        "target_profiles": executor.target_profiles,
        "selected_task": selected_task or snap.get("selected_task"),
        "has_live_run": snap.get("has_live_run", False),
        "active_runs": snap.get("active_runs") or [],
        "latest_summary": service.summary(snap.get("latest_run")),
        "current_goal_state": (goal_brief or {}).get("state"),
        "current_goal_id": (goal_brief or {}).get("id"),
        "window_goals": {
            cfg: {"id": g.get("id"), "state": g.get("state"), "index": g.get("index"), "steps": len(g.get("steps") or [])}
            for cfg, g in all_goals.items()
            if isinstance(g, dict)
        },
        "bot_permissions": {
            "screenshot_vision": bool(perms.get("screenshot_vision")),
            "direct_game_op": bool(perms.get("direct_game_op")),
            "auto_self_heal": bool(perms.get("auto_self_heal")),
        },
        "allow_direct_dispatch_this_turn": bool(allow_direct_dispatch and perms.get("direct_game_op")),
    }

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": AGENT_SYSTEM_PROMPT
            + "\n\n当前工作台实时上下文（只读参考）：\n"
            + json.dumps(runtime_brief, ensure_ascii=False),
        }
    ]
    for h in (history or [])[-8:]:
        role = h.get("role")
        content = str(h.get("text") or h.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1200]})
    messages.append({"role": "user", "content": text})

    used_model = ""
    used_provider = ""
    tried_models: list[str] = []
    reasoning_parts: list[str] = []
    final_reply = ""
    total_tool_calls = 0
    req_model = str(model or "").strip()
    if chain is None:
        llm_cfg = load_llm_config()
        cfg_chat_model = str(llm_cfg.get("model") or "").strip()
        cfg_agent_model = str(llm_cfg.get("agent_model") or "").strip()
        # 当客户端传来的只是默认聊天模型且后端配置了专用 agent_model 时，优先使用 agent_model 避免首跳失败
        if cfg_agent_model and (not req_model or req_model == cfg_chat_model):
            round_model: Optional[str] = cfg_agent_model
        else:
            round_model = req_model or None
    else:
        round_model = req_model or None

    for _round in range(MAX_TOOL_ROUNDS):
        msg, meta = agent_chain.call_with_tools(
            messages,
            tools=TOOL_SPECS,
            tool_choice="auto",
            max_tokens=1536,
            temperature=0.1,
            model=round_model,
        )
        used_model = str(meta.get("used_model") or used_model)
        used_provider = str(meta.get("provider") or used_provider)
        # 一旦首轮找到健康模型，后续轮次粘住该模型，绝不再反复撞已失效模型
        if meta.get("model"):
            round_model = str(meta["model"])
        for tm in (meta.get("tried_models") or []):
            if tm not in tried_models:
                tried_models.append(tm)
        if msg.get("reasoning"):
            reasoning_parts.append(str(msg["reasoning"]))

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls or total_tool_calls >= MAX_TOOL_CALLS:
            final_reply = str(msg.get("content") or "").strip()
            break

        # 把 assistant 的 tool_calls 轮次写回 messages
        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": msg.get("raw_tool_calls") or [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc.get("raw_arguments") or json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_entry)

        for tc in tool_calls:
            if total_tool_calls >= MAX_TOOL_CALLS:
                break
            total_tool_calls += 1
            result = executor.execute(tc["name"], tc.get("arguments") or {})
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": _compact_json(result),
            })

    if not final_reply and executor.traces:
        lines = ["已调用工作台工具完成以下操作："]
        for idx, tr in enumerate(executor.traces, 1):
            mark = "✓" if tr["ok"] else "✗"
            lines.append(f"{idx}. [{mark}] {tr['label']}：{tr['summary']}")
        final_reply = "\n".join(lines)

    kind = "model"
    if executor.last_goal is not None and executor.last_goal.get("state") in ("paused", "blocked"):
        kind = "goal_prepared"
    elif executor.traces:
        kind = "agent_action"

    out: dict[str, Any] = {
        "reply": final_reply,
        "final": final_reply,
        "reasoning": "\n---\n".join(reasoning_parts),
        "has_final": bool(final_reply),
        "source": "agent" if executor.traces else "model",
        "kind": kind,
        "provider": used_provider,
        "model": used_model,
        "used_model": used_model,
        "tried_models": tried_models,
        "tool_traces": executor.traces,
        "performed_side_effect": executor.performed_side_effect,
        "latency_s": round(time.monotonic() - t0, 3),
        "context": service.snapshot(),
    }
    if executor.last_goal is not None:
        out["goal"] = executor.last_goal
    if executor.last_distill_job is not None:
        out["distill_job"] = executor.last_distill_job
    if executor.last_screen is not None:
        out["screen"] = executor.last_screen
    if executor.last_self_heal is not None:
        out["self_heal"] = executor.last_self_heal
    if executor.last_hybrid is not None:
        out["hybrid_decision"] = executor.last_hybrid
    return out


def list_agent_tools_metadata() -> list[dict[str, Any]]:
    perms = get_bot_permissions()
    items = []
    for spec in TOOL_SPECS:
        fn = spec["function"]
        name = fn["name"]
        req_perm = None
        if name == "inspect_screen":
            req_perm = "screenshot_vision"
        elif name in ("self_heal_screen", "start_goal_execution", "repair_environment_or_service", "patch_workspace_file"):
            req_perm = "direct_game_op"
        items.append({
            "name": name,
            "label": TOOL_LABELS.get(name, name),
            "description": fn["description"],
            "requires_permission": req_perm,
            "permission_granted": True if req_perm is None else bool(perms.get(req_perm)),
        })
    return items


def attach_routes(app, grounded_chat_service) -> None:
    from fastapi import Body, HTTPException

    @app.get("/tomoe-ai/agent/tools")
    def agent_tools_list():
        cfg = public_llm_config(load_llm_config())
        return {
            "ok": True,
            "agent_tools_enabled": cfg["agent_tools_enabled"],
            "provider": cfg["provider"],
            "agent_model": cfg["agent_model"],
            "teacher_model": cfg["teacher_model"],
            "tools": list_agent_tools_metadata(),
        }

    @app.post("/tomoe-ai/agent/act")
    def agent_act(body: dict = Body(...)):
        text = str((body or {}).get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text required")
        from .grounded_chat import _TASK_ALIASES
        raw_profs = body.get("target_profiles") or body.get("profiles")
        try:
            return run_agent_turn(
                grounded_chat_service,
                text,
                selected_task=body.get("selected_task"),
                max_actions=int(body.get("max_actions") or 30),
                history=body.get("history"),
                model=(body.get("model") or "").strip() or None,
                allow_direct_dispatch=bool(body.get("allow_direct_dispatch", True)),
                aliases=_TASK_ALIASES,
                profile=(body.get("profile") or body.get("config") or "").strip() or None,
                target_profiles=raw_profs if isinstance(raw_profs, list) else None,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"API 代理执行失败：{type(exc).__name__}: {exc}")
