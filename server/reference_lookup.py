"""遇到不会的任务/界面时自动查阅相关资料并辅助兜底决策（Reference Lookup & Fallback）。

资料检索优先级（由近及远、全部禁代理、可离线注入测试、带本地缓存）：
1. OAS 源码条件分支精查（`tasks/<Task>/*.py` + `Component`）：定位当前可见 `I_*` 按钮在 OAS 中
   `appear_then_click` / `click` / `while` 循环里的真实触发条件与上下文注释；
2. 本地配置说明与工程排障文档（`tasks/<Task>/config.py`、`assets/i18n/zh-CN.json`、
   `OAS/docs/*.md`、`F:/tomoe-ai/docs/*.md`）：提取任务规则、选项说明与已知卡点修法；
3. 历史专家成功轨迹先例（`data/expert_logs/*.txt`）：检索同任务/同页面在真实日志中的高频动作链；
4. 在线阴阳师 WIKI / 百科资料（`wiki.biligame.com/yys/api.php` 等标准 JSON API，走 `NO_PROXY_OPENER`，
   3.5 秒超时并落盘缓存至 `data/reference_cache.json`，绝不触发或绕过任何验证码）。

安全边界：
- 检索结果一律剥离形如 `(x, y)` 的像素坐标文本，绝不向大模型暴露或接受坐标；
- 二次兜底决策仍必须通过 `discrete_action_schema.validate` 仅从当前画面真实可见且通过
  `action_policy`（非 `deny`、非限时活动/六道之门门户）的离散动作 ID 中选择；
- 本模块自身绝不派发任何设备点击（HTTP 预览端点硬标记 `execution_dispatched=False`）。
"""
from __future__ import annotations

import ast
import html
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence

from trace.task_names import task_name

try:
    from . import action_policy
    from .discrete_action_schema import build_messages, validate as validate_discrete
    from .llm_provider_chain import NO_PROXY_OPENER, build_default_chain
    from .oas_knowledge import (
        EMBEDDED_OAS,
        EXCLUDED_PORTAL_ASSETS,
        EXTERNAL_OAS,
        resolve_oas_root,
    )
    from .task_scope import is_task_allowed
except ImportError:
    import action_policy
    from discrete_action_schema import build_messages, validate as validate_discrete
    from llm_provider_chain import NO_PROXY_OPENER, build_default_chain
    from oas_knowledge import (
        EMBEDDED_OAS,
        EXCLUDED_PORTAL_ASSETS,
        EXTERNAL_OAS,
        resolve_oas_root,
    )
    from task_scope import is_task_allowed

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_PATH = WORKSPACE / "data" / "reference_cache.json"
CONSULT_LOG_PATH = WORKSPACE / "data" / "reference_consult_log.jsonl"
CACHE_TTL_SECONDS = 24 * 3600

BWIKI_API = "https://wiki.biligame.com/yys/api.php"
ZHWIKI_API = "https://zh.wikipedia.org/w/api.php"

_COORD_RE = re.compile(r"\(\s*\d{2,4}\s*,\s*\d{2,4}(?:\s*,\s*\d{1,4}){0,2}\s*\)")
_BARE_COORD_RE = re.compile(r"\b\d{3,4}\s*,\s*\d{2,4}\b")


def sanitize_reference_text(text: str, max_chars: int = 1600) -> str:
    """剥离潜在像素坐标与多余控制符，确保参考资料纯语义、无坐标污染。"""
    if not text:
        return ""
    cleaned = _COORD_RE.sub("(ROI)", str(text))
    cleaned = _BARE_COORD_RE.sub("ROI", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_chars]


def _snake_tokens(task: str) -> list[str]:
    if not task:
        return []
    parts = re.findall(r"[A-Z][a-z0-9]*|[a-z0-9]+", task)
    tokens = [p.lower() for p in parts if len(p) >= 3]
    joined = "_".join(tokens)
    out = []
    for item in [task.lower(), joined, *tokens]:
        if item and item not in out:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# 1. OAS 源码上下文精查（定位可见候选与当前页面的真实触发逻辑）
# ---------------------------------------------------------------------------

def lookup_oas_code_context(
    task: str,
    *,
    page: Optional[str] = None,
    visible_candidates: Optional[Sequence[str]] = None,
    oas_repo: str | Path | None = None,
) -> dict:
    """扫描 OAS 任务脚本与公共组件中与当前可见按钮/页面直接相关的条件分支与点击顺序。"""
    root = resolve_oas_root(oas_repo)
    tdir = root / "tasks" / (task or "")
    vis_list = [str(c) for c in (visible_candidates or []) if c]
    bare_vis = []
    for c in vis_list:
        b = c.split(":", 1)[-1]
        if b and b not in bare_vis:
            bare_vis.append(b)

    snippets: list[str] = []
    script_click_order: list[str] = []

    py_files: list[Path] = []
    if tdir.is_dir():
        py_files = sorted(
            (p for p in tdir.rglob("*.py") if p.name not in ("assets.py", "config.py", "__init__.py")),
            key=lambda p: (0 if p.name == "script_task.py" else 1, p.name),
        )

    click_call_re = re.compile(
        r"(?:appear_then_click|ui_click|click| ui_get_reward)\(\s*self\.(I_[A-Z0-9_]+|C_[A-Z0-9_]+)"
    )

    for pf in py_files[:8]:
        try:
            lines = pf.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        full_txt = "\n".join(lines)
        for m in click_call_re.finditer(full_txt):
            aid = m.group(1)
            if aid.startswith("I_CHECK_") or aid in EXCLUDED_PORTAL_ASSETS:
                continue
            if action_policy.classify(aid) == "deny":
                continue
            lab = f"click:{aid}"
            if lab not in script_click_order:
                script_click_order.append(lab)

        # 提取命中当前可见按钮或当前页面名的关键代码上下文
        search_terms = list(bare_vis[:10])
        if page and page not in ("page_unknown", "unknown"):
            search_terms.append(page)
        if not search_terms:
            search_terms = ["def run", "appear_then_click"]

        used_ranges: list[tuple[int, int]] = []
        for idx, line in enumerate(lines):
            if len(snippets) >= 6:
                break
            if not any(term in line for term in search_terms):
                continue
            if any(lo <= idx <= hi for lo, hi in used_ranges):
                continue
            lo = max(0, idx - 2)
            hi = min(len(lines) - 1, idx + 2)
            used_ranges.append((lo, hi))
            block = "\n".join(s.strip() for s in lines[lo : hi + 1] if s.strip())
            block = sanitize_reference_text(block, max_chars=260)
            if block:
                snippets.append(f"[{pf.name}:L{idx + 1}] {block}")

    # 当前画面真实可见 且 OAS 任务脚本明确点击过的安全候选（按脚本出现先后）
    vis_set = set(vis_list)
    script_matched_visible = [
        lab for lab in script_click_order
        if lab in vis_set
        and action_policy.classify(lab) != "deny"
        and lab.split(":", 1)[-1] not in EXCLUDED_PORTAL_ASSETS
    ]

    return {
        "snippets": snippets,
        "script_click_order": script_click_order[:24],
        "script_matched_visible": script_matched_visible,
    }


# ---------------------------------------------------------------------------
# 2. 本地配置说明、多语言词典与工程排障文档检索
# ---------------------------------------------------------------------------

def lookup_local_docs(
    task: str,
    *,
    query: Optional[str] = None,
    oas_repo: str | Path | None = None,
) -> list[str]:
    """检索 OAS config.py 字段说明、zh-CN.json 帮助词条、OAS/docs 与工作区文档。"""
    root = resolve_oas_root(oas_repo)
    cn_name = task_name(task, root) if task else ""
    notes: list[str] = []

    # 2a. tasks/<Task>/config.py 中的 Field(description=...) 或中文注释
    cfg_path = root / "tasks" / (task or "") / "config.py"
    if cfg_path.is_file():
        try:
            cfg_txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(cfg_txt)
            descs: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg in ("description", "help") and isinstance(kw.value, ast.Constant):
                            val = str(kw.value.value or "").strip()
                            if val and val not in descs and len(val) >= 4:
                                descs.append(val)
            if descs:
                notes.append("OAS 任务配置说明：" + "；".join(descs[:5]))
        except Exception:
            pass

    # 2b. assets/i18n/zh-CN.json 中与任务词根匹配的 *_help 中文规则解释
    tokens = _snake_tokens(task)
    zh_path = root / "assets" / "i18n" / "zh-CN.json"
    if not zh_path.is_file() and (EMBEDDED_OAS / "assets" / "i18n" / "zh-CN.json").is_file():
        zh_path = EMBEDDED_OAS / "assets" / "i18n" / "zh-CN.json"
    if zh_path.is_file() and tokens:
        try:
            zh_map = json.loads(zh_path.read_text(encoding="utf-8", errors="ignore"))
            help_hits: list[str] = []
            for k, v in zh_map.items():
                if not isinstance(v, str) or not k.endswith("_help"):
                    continue
                kl = k.lower()
                if any(tok in kl for tok in tokens[:3]) or (cn_name and cn_name in v):
                    clean_v = sanitize_reference_text(v.replace("\n", " "), max_chars=120)
                    if clean_v and clean_v not in help_hits:
                        help_hits.append(clean_v)
                if len(help_hits) >= 3:
                    break
            if help_hits:
                notes.append("OAS 规则细则：" + " | ".join(help_hits))
        except Exception:
            pass

    # 2c. EXTERNAL_OAS/docs/*.md 与 WORKSPACE/docs/*.md 排障与经验文档
    doc_dirs = [
        EXTERNAL_OAS / "docs",
        root / "docs",
        WORKSPACE / "docs",
    ]
    keywords = [w for w in [task, cn_name, *(tokens[:2]), query or ""] if w and len(str(w)) >= 2]
    seen_files: set[Path] = set()
    for ddir in doc_dirs:
        if not ddir.is_dir():
            continue
        for md in sorted(ddir.glob("*.md")):
            resolved = md.resolve()
            if resolved in seen_files or md.name == "AUTO-LEARNING-PROGRESS.md":
                continue
            seen_files.add(resolved)
            try:
                txt = md.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            low = txt.lower()
            if not any(str(kw).lower() in low for kw in keywords):
                continue
            matched_paras: list[str] = []
            for line in txt.splitlines():
                s = line.strip()
                if not s or s.startswith("```"):
                    continue
                if any(str(kw).lower() in s.lower() for kw in keywords):
                    matched_paras.append(sanitize_reference_text(s, max_chars=160))
                if len(matched_paras) >= 3:
                    break
            if matched_paras:
                notes.append(f"本地文档[{md.name}]：" + "；".join(matched_paras))
            if len(notes) >= 5:
                break

    return notes


# ---------------------------------------------------------------------------
# 3. 历史专家成功轨迹检索
# ---------------------------------------------------------------------------

def lookup_expert_log_precedents(
    task: str,
    *,
    page: Optional[str] = None,
    expert_logs_dir: Optional[Path] = None,
) -> list[str]:
    """从本地专家成功日志（`data/expert_logs/*.txt`）中检索同任务/同页面的历史真实动作先例。"""
    if not task:
        return []
    log_dir = expert_logs_dir or (WORKSPACE / "data" / "expert_logs")
    if not log_dir.is_dir():
        return []

    files = sorted(log_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    start_marker = f"Scheduler: Start task `{task}`"
    end_marker = f"Scheduler: End task `{task}`"
    ui_re = re.compile(r"\[UI\]\s+(page_[a-zA-Z0-9_]+)")
    click_re = re.compile(r"Click\s*\([^)]*\)\s*@\s*([A-Za-z0-9_]+)")

    page_actions: Counter[str] = Counter()
    sample_chain: list[str] = []

    for lf in files:
        try:
            # 仅读取末尾最多 512KB，保证毫秒级响应
            size = lf.stat().st_size
            with lf.open("rb") as fh:
                if size > 524288:
                    fh.seek(size - 524288)
                chunk = fh.read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if start_marker not in chunk:
            continue
        in_task = False
        cur_page: Optional[str] = None
        ep_chain: list[str] = []
        for line in chunk.splitlines():
            if start_marker in line:
                in_task = True
                cur_page = None
                ep_chain = []
                continue
            if in_task and end_marker in line:
                if ep_chain and not sample_chain:
                    sample_chain = ep_chain[:8]
                in_task = False
                continue
            if not in_task:
                continue
            um = ui_re.search(line)
            if um:
                cur_page = um.group(1)
                continue
            cm = click_re.search(line)
            if cm:
                act = cm.group(1)
                if act == "Click" or action_policy.classify(act) == "deny":
                    continue
                lab = f"click:{act}"
                if len(ep_chain) < 10 and (not ep_chain or ep_chain[-1] != lab):
                    ep_chain.append(f"{cur_page or '?'}->{lab}")
                if page and cur_page == page:
                    page_actions[lab] += 1

    out: list[str] = []
    if page and page_actions:
        top_str = "、".join(f"{act}({cnt}次)" for act, cnt in page_actions.most_common(4))
        out.append(f"历史专家日志在 `{page}` 最常点击：{top_str}")
    if sample_chain:
        out.append("历史成功轨迹示例：" + " => ".join(sample_chain[:6]))
    return out


# ---------------------------------------------------------------------------
# 4. 在线权威 WIKI / 百科检索（NO_PROXY_OPENER + 本地持久化缓存）
# ---------------------------------------------------------------------------

def _clean_wikitext(raw: str, max_chars: int = 420) -> str:
    if not raw:
        return ""
    txt = html.unescape(raw)
    # 剥离多层简单模板与分类/文件标签
    for _ in range(3):
        txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    txt = re.sub(r"\[\[(?:File|Image|文件|分类|Category):[^\]]+\]\]", " ", txt, flags=re.I)
    txt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"={2,}\s*([^=]+?)\s*={2,}", r"【\1】", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return sanitize_reference_text(txt, max_chars=max_chars)


def _default_http_json(url: str, timeout: float = 3.5) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "TomoeAI-ReferenceLookup/1.0",
            "Accept": "application/json",
        },
    )
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read(65536).decode("utf-8", errors="ignore")
    return json.loads(raw)


def _read_cache(cache_path: Path) -> dict:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_cache(cache_path: Path, data: dict) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # 限制最多保留 120 条缓存，防止无限膨胀
        if len(data) > 120:
            items = sorted(
                data.items(),
                key=lambda kv: float((kv[1] or {}).get("ts") or 0.0),
                reverse=True,
            )[:100]
            data = dict(items)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass


def lookup_web_wiki_references(
    task: str,
    *,
    query: Optional[str] = None,
    oas_repo: str | Path | None = None,
    cache_path: Optional[Path] = None,
    fetcher: Optional[Callable[[str, float], dict]] = None,
    timeout: float = 3.5,
) -> dict:
    """通过直连免代理访问阴阳师 BWIKI / 维基百科 JSON API 查阅玩法说明（带本地 TTL 缓存）。"""
    cpath = cache_path or DEFAULT_CACHE_PATH
    cn_name = task_name(task, resolve_oas_root(oas_repo)) if task else ""
    q_term = (query or cn_name or task or "").strip()
    if not q_term:
        return {"ok": False, "cached": False, "items": [], "error": "empty_query"}

    cache_key = f"wiki::{task}::{q_term}"
    cache = _read_cache(cpath)
    cached_entry = cache.get(cache_key)
    now = time.time()
    if isinstance(cached_entry, dict) and (now - float(cached_entry.get("ts") or 0)) < CACHE_TTL_SECONDS:
        items = cached_entry.get("items") or []
        if items:
            return {"ok": True, "cached": True, "items": list(items), "source": cached_entry.get("source", "cache")}

    http_get = fetcher or _default_http_json
    items: list[dict] = []
    errors: list[str] = []

    # 优先查阴阳师官方 BWIKI
    try:
        search_url = (
            f"{BWIKI_API}?action=query&list=search&srlimit=3"
            f"&srsearch={urllib.parse.quote(q_term)}&format=json"
        )
        sdata = http_get(search_url, timeout)
        hits = ((sdata.get("query") or {}).get("search") or [])[:2]
        for h in hits:
            title = str(h.get("title") or "").strip()
            snippet = _clean_wikitext(str(h.get("snippet") or ""), max_chars=220)
            pageid = h.get("pageid")
            detail = snippet
            if pageid and len(items) == 0:
                try:
                    parse_url = f"{BWIKI_API}?action=parse&pageid={int(pageid)}&prop=wikitext&format=json"
                    pdata = http_get(parse_url, timeout)
                    wtxt = (((pdata.get("parse") or {}).get("wikitext") or {}).get("*")) or ""
                    parsed_clean = _clean_wikitext(wtxt, max_chars=360)
                    if parsed_clean:
                        detail = parsed_clean
                except Exception:
                    pass
            if title or detail:
                items.append({"source": "yys_bwiki", "title": title, "summary": detail})
    except Exception as exc:
        errors.append(f"yys_bwiki: {exc}")

    # 若 BWIKI 未命中条目，再补充检索中文维基阴阳师相关词条
    if not items:
        try:
            zh_q = f"阴阳师 {q_term}" if "阴阳师" not in q_term else q_term
            zurl = (
                f"{ZHWIKI_API}?action=query&list=search&srlimit=2"
                f"&srsearch={urllib.parse.quote(zh_q)}&format=json"
            )
            zdata = http_get(zurl, timeout)
            for h in ((zdata.get("query") or {}).get("search") or [])[:2]:
                title = str(h.get("title") or "").strip()
                snippet = _clean_wikitext(str(h.get("snippet") or ""), max_chars=240)
                if title or snippet:
                    items.append({"source": "zh_wikipedia", "title": title, "summary": snippet})
        except Exception as exc:
            errors.append(f"zh_wikipedia: {exc}")

    if items:
        cache[cache_key] = {"ts": now, "source": items[0]["source"], "items": items}
        _write_cache(cpath, cache)
        return {"ok": True, "cached": False, "items": items, "errors": errors}

    return {"ok": False, "cached": False, "items": [], "errors": errors}


# ---------------------------------------------------------------------------
# 5. 聚合多源参考资料与二次兜底研判
# ---------------------------------------------------------------------------

def lookup_references(
    task: str,
    *,
    page: Optional[str] = None,
    visible_candidates: Optional[Sequence[str]] = None,
    query: Optional[str] = None,
    oas_repo: str | Path | None = None,
    enable_web: bool = True,
    cache_path: Optional[Path] = None,
    web_fetcher: Optional[Callable[[str, float], dict]] = None,
    expert_logs_dir: Optional[Path] = None,
) -> dict:
    """一次性汇总本地 OAS 源码逻辑、配置/排障文档、历史专家轨迹与联网 WIKI 资料。"""
    root = resolve_oas_root(oas_repo)
    cn_name = task_name(task, root) if task else ""

    code_ctx = lookup_oas_code_context(
        task, page=page, visible_candidates=visible_candidates, oas_repo=root
    )
    doc_notes = lookup_local_docs(task, query=query, oas_repo=root)
    log_notes = lookup_expert_log_precedents(task, page=page, expert_logs_dir=expert_logs_dir)

    web_res = {"ok": False, "cached": False, "items": []}
    if enable_web and (task or query):
        web_res = lookup_web_wiki_references(
            task,
            query=query,
            oas_repo=root,
            cache_path=cache_path,
            fetcher=web_fetcher,
        )

    sections: list[str] = []
    sources_used: list[str] = []

    if code_ctx["script_matched_visible"]:
        sources_used.append("oas_script_match")
        sections.append(
            "OAS 脚本在当前可见候选中明确调用的动作（按脚本优先级）："
            + " -> ".join(code_ctx["script_matched_visible"][:8])
        )
    if code_ctx["snippets"]:
        sources_used.append("oas_source_code")
        sections.append("OAS 源码条件分支摘录：\n" + "\n".join(code_ctx["snippets"][:4]))
    if doc_notes:
        sources_used.append("local_docs")
        sections.append("本地配置与工程文档：\n" + "\n".join(f"- {n}" for n in doc_notes[:4]))
    if log_notes:
        sources_used.append("expert_logs")
        sections.append("历史成功轨迹参考：\n" + "\n".join(f"- {n}" for n in log_notes))
    if web_res.get("items"):
        sources_used.append("web_wiki")
        wlines = [
            f"- [{it['source']}:{it['title']}] {it['summary']}"
            for it in web_res["items"][:2]
        ]
        sections.append("在线玩法资料摘录：\n" + "\n".join(wlines))

    formatted = sanitize_reference_text("\n".join(sections), max_chars=1800)
    return {
        "ok": True,
        "task": task,
        "name": cn_name,
        "page": page,
        "sources_used": sources_used,
        "script_matched_visible": code_ctx["script_matched_visible"],
        "oas_code_snippets": code_ctx["snippets"],
        "local_docs": doc_notes,
        "expert_log_precedents": log_notes,
        "web_wiki": web_res,
        "formatted_text": formatted,
    }


def _append_consult_audit(entry: dict, log_path: Optional[Path] = None) -> None:
    path = log_path or CONSULT_LOG_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": time.time(), **entry}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def consult_with_references(
    candidates: Sequence[str],
    *,
    task: Optional[str] = None,
    page: Optional[str] = None,
    user_goal: Optional[str] = None,
    oas_guide: Optional[str] = None,
    recent_actions: Optional[Sequence[str]] = None,
    candidate_notes: Optional[Mapping[str, str]] = None,
    llm: Optional[Callable] = None,
    oas_repo: str | Path | None = None,
    enable_web: bool = True,
    allow_oas_code_fallback: bool = True,
    cache_path: Optional[Path] = None,
    web_fetcher: Optional[Callable[[str, float], dict]] = None,
    expert_logs_dir: Optional[Path] = None,
    consult_log_path: Optional[Path] = None,
    trigger_reason: str = "unknown_or_abstain",
) -> dict:
    """遇到不会的局面时：先查阅多源资料，再交由大模型二次研判离散动作（必要时用 OAS 源码匹配兜底）。"""
    safe_cands = [
        str(c) for c in candidates
        if c and action_policy.classify(str(c)) != "deny"
        and str(c).split(":", 1)[-1] not in EXCLUDED_PORTAL_ASSETS
    ]
    if task and not is_task_allowed(task, oas_repo):
        return {
            "selected": None,
            "source": "policy_blocked",
            "reason": "task_excluded_by_scope",
            "sources_used": [],
            "execution_dispatched": False,
        }
    if not safe_cands:
        return {
            "selected": None,
            "source": "no_candidate",
            "reason": "no_safe_visible_candidate",
            "sources_used": [],
            "execution_dispatched": False,
        }

    dossier = lookup_references(
        str(task or ""),
        page=page,
        visible_candidates=safe_cands,
        query=user_goal,
        oas_repo=oas_repo,
        enable_web=enable_web,
        cache_path=cache_path,
        web_fetcher=web_fetcher,
        expert_logs_dir=expert_logs_dir,
    )

    combined_guide_parts = []
    if oas_guide:
        combined_guide_parts.append(str(oas_guide).strip())
    if dossier["formatted_text"]:
        combined_guide_parts.append("【遇到未掌握局面·补充查阅资料】\n" + dossier["formatted_text"])
    enriched_guide = "\n\n".join(combined_guide_parts)

    selected: Optional[str] = None
    source = "abstain"
    reason = "reference_consult_no_valid_action"
    used_model: Optional[str] = None
    tried_models: list[str] = []

    if llm is not None and dossier["formatted_text"]:
        messages = build_messages(
            safe_cands,
            page=page,
            task=task,
            user_goal=(user_goal or f"首轮未决({trigger_reason})，请依据补充查阅资料审慎选择下一步安全动作"),
            oas_guide=enriched_guide,
            recent_actions=recent_actions,
            candidate_notes=candidate_notes,
        )
        try:
            reply, meta = llm(messages)
            meta = meta or {}
            used_model = meta.get("used_model")
            tried_models = list(meta.get("tried_models") or [])
            sel = validate_discrete(reply, safe_cands)
            if sel:
                selected = sel
                source = "reference_llm_fallback"
                reason = "selected_after_consulting_references"
        except Exception as exc:
            reason = f"reference_llm_error: {exc}"

    # 若大模型上游限流/仍未选出，但查阅 OAS 任务源码发现当前画面恰好出现了该任务脚本明确点击的安全按钮
    if selected is None and allow_oas_code_fallback and dossier["script_matched_visible"]:
        recent_tail = set(list(recent_actions or [])[-2:])
        for cand in dossier["script_matched_visible"]:
            if cand not in recent_tail and cand in safe_cands:
                selected = cand
                source = "oas_code_reference_fallback"
                reason = "matched_oas_script_click_from_reference_lookup"
                break

    audit_row = {
        "task": task,
        "page": page,
        "trigger_reason": trigger_reason,
        "sources_used": dossier["sources_used"],
        "selected": selected,
        "source": source,
        "used_model": used_model,
    }
    _append_consult_audit(audit_row, log_path=consult_log_path)

    return {
        "selected": selected,
        "source": source,
        "reason": reason,
        "used_model": used_model,
        "tried_models": tried_models,
        "sources_used": dossier["sources_used"],
        "script_matched_visible": dossier["script_matched_visible"],
        "reference_summary": dossier["formatted_text"],
        "execution_dispatched": False,
    }


def attach_routes(app, default_oas: str | Path | None = None) -> None:
    """挂载只读资料查阅与兜底研判预览接口（绝不派发设备输入）。"""
    from fastapi import Body, Query

    @app.get("/tomoe-ai/reference/lookup")
    def reference_lookup_endpoint(
        task: str = Query(..., description="OAS 任务英文 ID，如 HeroTest / FallenSun"),
        page: Optional[str] = Query(default=None),
        query: Optional[str] = Query(default=None),
        web: bool = Query(default=True),
    ):
        dossier = lookup_references(
            task,
            page=page,
            query=query,
            oas_repo=default_oas,
            enable_web=web,
        )
        return {**dossier, "execution_dispatched": False}

    @app.post("/tomoe-ai/reference/consult")
    def reference_consult_endpoint(body: dict = Body(...)):
        task = body.get("task")
        page = body.get("page")
        cands = body.get("visible_candidates") or []
        use_llm = bool(body.get("use_llm", False))
        enable_web = bool(body.get("enable_web", True))
        llm_fn = build_default_chain(role="teacher").as_callable() if use_llm else None
        return consult_with_references(
            cands,
            task=task,
            page=page,
            user_goal=body.get("user_goal"),
            recent_actions=body.get("recent_actions"),
            llm=llm_fn,
            oas_repo=default_oas,
            enable_web=enable_web,
            trigger_reason=str(body.get("trigger_reason") or "api_preview"),
        )
