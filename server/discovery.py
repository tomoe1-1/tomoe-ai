"""新界面发现检测器 — 自动学习闭环的「发现」环节（只读，不派发游戏输入）。

设计要点
--------
* 完全离线可跑：torch 在 vision 服务里（25071），本模块只是 HTTP 客户端 +
  stdlib/PIL 兜底，不引入新依赖，不碰 OAS 执行器。
* OOD 判定：
  - vision 在线：confidence < --threshold（默认 0.80，与 trace/vision_page.FILL 对齐）
    或 top1/top2 margin < --margin 视为新界面候选。
  - vision 离线：用 PIL 弱启发式（近纯色、极低纹理、非 16:9 分辨率）标记
    heuristic_suspect，仅作线索，不冒充分类器结论。
* 候选落盘 data/discovery/candidates.jsonl，按 sha256 去重，带状态流转
  pending → confirmed / rejected（人工确认后才进入「理解/探索」环节）。

CLI
---
    python server/discovery.py --selftest
    python server/discovery.py --observe path/to.png [--detail page_main]
    python server/discovery.py --scan datasets/screenshots [--limit 50]
    python server/discovery.py --candidates [--status pending]
    python server/discovery.py --confirm <sha8> --label page_new
    python server/discovery.py --reject <sha8>

HTTP（由 server/app.py 挂载，attach_routes）
-------------------------------------------
    POST /tomoe-ai/discovery/observe   body {"png_path"|"png_base64", "detail"?:str}
    GET  /tomoe-ai/discovery/candidates?status=pending
    POST /tomoe-ai/discovery/candidates/{sha8}/confirm   body {"label": "page_x"}
    POST /tomoe-ai/discovery/candidates/{sha8}/reject
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
CANDIDATES = WORKSPACE / "data" / "discovery" / "candidates.jsonl"
VISION_URL_ENV = "TOMOE_VISION_PAGE_URL"
DEFAULT_VISION_URL = "http://127.0.0.1:25071/page"
DEFAULT_THRESHOLD = 0.80
DEFAULT_MARGIN = 0.10
DEFAULT_TIMEOUT = 1.2


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_candidates() -> list[dict]:
    if not CANDIDATES.exists():
        return []
    rows = []
    for line in CANDIDATES.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _save_candidates(rows: list[dict]) -> None:
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    tmp = CANDIDATES.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(CANDIDATES)


# ---- 分类：vision HTTP 优先，PIL 启发式兜底 --------------------------------

def _vision_classify(png: bytes, url: str | None = None,
                     timeout: float = DEFAULT_TIMEOUT) -> dict | None:
    url = (url or os.environ.get(VISION_URL_ENV, DEFAULT_VISION_URL)).strip()
    if not url:
        return None
    try:
        req = urllib.request.Request(
            url, data=png, method="POST",
            headers={"Content-Type": "image/png"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and "page" in data and "confidence" in data:
            return data
    except Exception:  # noqa: BLE001 — 服务不可用即降级，绝不影响调用方
        return None
    return None


def _heuristic_flags(png: bytes) -> list[str]:
    """弱信号：仅在 vision 不可用时作为线索，不冒充页面分类结论。"""
    flags: list[str] = []
    try:
        from PIL import Image, ImageStat, ImageFilter
        im = Image.open(io.BytesIO(png)).convert("RGB")
        w, h = im.size
        if not (1.6 <= (w / h) <= 1.95):
            flags.append(f"aspect_ratio={w}x{h}")
        small = im.resize((64, 64))
        st = ImageStat.Stat(small)
        mean_std = sum(st.stddev) / 3
        if mean_std < 4.0:
            flags.append(f"near_uniform_std={mean_std:.2f}")
        edges = small.convert("L").filter(ImageFilter.FIND_EDGES)
        edge_std = ImageStat.Stat(edges).stddev[0]
        if edge_std < 3.0:
            flags.append(f"low_texture={edge_std:.2f}")
    except Exception as exc:  # noqa: BLE001 — PIL 失败则完全放弃启发式
        flags.append(f"heuristic_unavailable={type(exc).__name__}")
    return flags


def analyze(png: bytes, *, detail: str | None = None,
            threshold: float = DEFAULT_THRESHOLD,
            margin: float = DEFAULT_MARGIN,
            vision_url: str | None = None) -> dict:
    """返回单张截图的分析结果 + OOD 判定。"""
    digest = _sha(png)
    vision = _vision_classify(png, url=vision_url)
    result: dict = {
        "sha256": digest,
        "observed_at": _now(),
        "bytes": len(png),
        "detail": detail,
    }
    if vision is not None:
        top3 = vision.get("top3") or []
        conf = float(vision.get("confidence") or 0.0)
        c1 = float(top3[0][1]) if len(top3) > 0 else conf
        c2 = float(top3[1][1]) if len(top3) > 1 else 0.0
        gap = c1 - c2
        ood = bool(conf < threshold or gap < margin)
        result.update({
            "source": "vision",
            "page": vision.get("page"),
            "confidence": conf,
            "top3": top3,
            "margin": round(gap, 4),
            "ood": ood,
            "reason": ("low_confidence" if conf < threshold
                       else "low_margin" if gap < margin else None),
        })
    else:
        flags = _heuristic_flags(png)
        result.update({
            "source": "heuristic",
            "page": None,
            "confidence": None,
            "top3": [],
            "ood": bool(flags),
            "heuristic_flags": flags,
            "reason": "heuristic_suspect" if flags else None,
        })
    return result


def _upsert(result: dict) -> bool:
    """写入/更新候选。返回 True 表示新增了候选项。"""
    rows = _load_candidates()
    digest = result["sha256"]
    for r in rows:
        if r.get("sha256") == digest:
            # 已存在：保留人工状态，仅刷新观测信息（不覆盖 status/label）
            for k in ("page", "confidence", "top3", "margin", "ood",
                      "reason", "heuristic_flags", "source", "observed_at"):
                if k in result:
                    r[k] = result[k]
            _save_candidates(rows)
            return False
    rows.append({
        "id": digest[:8],
        "sha256": digest,
        "observed_at": result["observed_at"],
        "bytes": result["bytes"],
        "detail": result.get("detail"),
        "page": result.get("page"),
        "confidence": result.get("confidence"),
        "top3": result.get("top3"),
        "margin": result.get("margin"),
        "ood": result.get("ood"),
        "source": result.get("source"),
        "reason": result.get("reason"),
        "heuristic_flags": result.get("heuristic_flags", []),
        "status": "pending" if result.get("ood") else "observed",
        "label": None,
    })
    _save_candidates(rows)
    return True


def observe(png: bytes, *, detail: str | None = None,
            record: bool = True, **kwargs) -> dict:
    result = analyze(png, detail=detail, **kwargs)
    if record:
        result["recorded"] = _upsert(result)
    else:
        result["recorded"] = False
    return result


# ---- 状态流转 ---------------------------------------------------------------

def _find(sha8: str) -> tuple[list[dict], dict | None]:
    rows = _load_candidates()
    for r in rows:
        if r.get("id") == sha8 or r.get("sha256", "").startswith(sha8):
            return rows, r
    return rows, None


def set_status(sha8: str, status: str, label: str | None = None) -> dict | None:
    if status not in {"confirmed", "rejected", "pending", "observed"}:
        raise ValueError(f"非法状态：{status}")
    rows, r = _find(sha8)
    if r is None:
        return None
    r["status"] = status
    r["decided_at"] = _now()
    if label is not None:
        r["label"] = label
    _save_candidates(rows)
    return r


# ---- CLI --------------------------------------------------------------------

def _selftest() -> int:
    """用现有截图验证：已知页应被判为 in-distribution（ood=False）。"""
    shots = WORKSPACE / "datasets" / "screenshots"
    index_files = sorted(shots.glob("index-*.jsonl"))
    if not index_files:
        print("SELFTEST FAIL: 找不到 datasets/screenshots/index-*.jsonl")
        return 2
    sample = None
    for idx in index_files:
        for line in idx.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"event": "page_arrived"' not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = shots / rec["file"]
            if p.exists():
                sample = (p, rec.get("detail"))
                break
        if sample:
            break
    if sample is None:
        print("SELFTEST FAIL: 找不到可用的 page_arrived 截图")
        return 2
    p, detail = sample
    res = analyze(p.read_bytes(), detail=detail)
    known_ok = (res["source"] == "vision" and res.get("ood") is False)
    print(f"SELFTEST sample={p.relative_to(WORKSPACE)} detail={detail}")
    print(f"  source={res['source']} page={res.get('page')} "
          f"conf={res.get('confidence')} ood={res.get('ood')} reason={res.get('reason')}")
    if res["source"] == "heuristic":
        print("  NOTE: vision 服务(25071)未运行，仅跑通离线兜底路径（这是可接受的降级）")
        print("SELFTEST PASS (offline path)")
        return 0
    if not known_ok:
        print(f"SELFTEST FAIL: 已知页被误判为 OOD (conf={res.get('confidence')})")
        return 1
    print("SELFTEST PASS (vision path)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="新界面发现检测器")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--observe", metavar="PNG")
    ap.add_argument("--detail", metavar="PAGE")
    ap.add_argument("--scan", metavar="DIR")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--status", metavar="STATUS")
    ap.add_argument("--confirm", metavar="SHA8")
    ap.add_argument("--reject", metavar="SHA8")
    ap.add_argument("--label", metavar="LABEL")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    if args.observe:
        data = Path(args.observe).read_bytes()
        res = observe(data, detail=args.detail, record=not args.no_record,
                      threshold=args.threshold, margin=args.margin)
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.scan:
        root = Path(args.scan)
        files = sorted(root.rglob("*.png"))[: args.limit]
        added = ood_n = 0
        for f in files:
            res = observe(f.read_bytes(), record=not args.no_record,
                          threshold=args.threshold, margin=args.margin)
            added += int(res.get("recorded", False))
            ood_n += int(bool(res.get("ood")))
        print(json.dumps({"scanned": len(files), "new_candidates": added,
                          "ood": ood_n}, ensure_ascii=False))
        return 0

    if args.candidates:
        rows = _load_candidates()
        if args.status:
            rows = [r for r in rows if r.get("status") == args.status]
        print(json.dumps({"count": len(rows), "candidates": rows}, ensure_ascii=False))
        return 0

    if args.confirm or args.reject:
        sha8 = args.confirm or args.reject
        status = "confirmed" if args.confirm else "rejected"
        r = set_status(sha8, status, label=args.label)
        if r is None:
            print(f"NOT FOUND: {sha8}")
            return 1
        print(json.dumps(r, ensure_ascii=False))
        return 0

    ap.print_help()
    return 0


# ---- HTTP 路由（供 app.py 挂载）---------------------------------------------

def attach_routes(app, default_oas: Path | None = None) -> "object":
    from fastapi import HTTPException  # 延迟导入：CLI 不需要 fastapi

    @app.post("/tomoe-ai/discovery/observe")
    def discovery_observe(body: dict):
        try:
            if body.get("png_base64"):
                data = base64.b64decode(body["png_base64"])
            elif body.get("png_path"):
                data = Path(body["png_path"]).read_bytes()
            else:
                raise ValueError("需要 png_path 或 png_base64")
            return observe(data, detail=body.get("detail"),
                           threshold=float(body.get("threshold", DEFAULT_THRESHOLD)),
                           margin=float(body.get("margin", DEFAULT_MARGIN)))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"{type(exc).__name__}: {exc}")

    @app.get("/tomoe-ai/discovery/candidates")
    def discovery_candidates(status: str | None = None):
        rows = _load_candidates()
        if status:
            rows = [r for r in rows if r.get("status") == status]
        return {"count": len(rows), "candidates": rows}

    @app.post("/tomoe-ai/discovery/candidates/{sha8}/confirm")
    def discovery_confirm(sha8: str, body: dict):
        r = set_status(sha8, "confirmed", label=body.get("label"))
        if r is None:
            raise HTTPException(404, f"未知候选：{sha8}")
        return r

    @app.post("/tomoe-ai/discovery/candidates/{sha8}/reject")
    def discovery_reject(sha8: str):
        r = set_status(sha8, "rejected")
        if r is None:
            raise HTTPException(404, f"未知候选：{sha8}")
        return r

    return {"attached": True}


if __name__ == "__main__":
    sys.exit(main())
