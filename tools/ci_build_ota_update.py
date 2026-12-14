"""CI-friendly, stdlib-only builder for Tomoe AI lightweight OTA updates.

Runs on GitHub Actions (`ubuntu-latest`) or locally with ZERO third-party deps
(no PyTorch/OpenCV/ONNX required):
1. Pre-bakes `models/oas_knowledge_bundle.json` directly from `oas_embedded` AST.
2. Packages all production `.py` source, JSON/YAML configs, non-OCR models,
   web/webui/knowledge files into `tomoe-update-<version>-full.zip` (~12 MB).
3. Writes `latest.json` with SHA-256, GitHub Releases `download_url`, and
   Cloudflare Hub streaming proxy `fallback_download_urls`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TZ = timezone(timedelta(hours=8))
DEFAULT_REPO = "tomoe1-1/tomoe-ai"
DEFAULT_HUB_URL = "https://tomoe-ai-hub.tomoe-ai.workers.dev"

PROTECTED_EXACT = frozenset({
    "data/profiles.json",
    "data/contribution_config.json",
    "data/contribution_state.json",
    "data/cfc_play/control.json",
    "webui/llm_config.json",
    "server/schedules.json",
    "oas_embedded/config/tomoe1.json",
    "oas_embedded/config/tomoe2.json",
})

INCLUDE_DIRS = (
    "server",
    "vision",
    "standalone",
    "chess_pro",
    "trace",
    "tools",
    "e2e_policy",
    "web",
    "webui",
    "knowledge",
    "oas_embedded",
    "models",
    "data/chess_pro/s4_templates",
)

TOP_FILES = (
    "run_server.py",
    "requirements.txt",
    "一键安装环境.bat",
    "一键更新.bat",
    "启动TomoeAI.bat",
    "停止全部服务.bat",
    "配置模拟器.bat",
    "部署说明.md",
)

CODE_PACKAGES = frozenset({
    "server",
    "vision",
    "standalone",
    "chess_pro",
    "trace",
    "tools",
    "e2e_policy",
})

MODEL_TOP_KEEP = frozenset({
    "model_v1.npz",
    "model_v1.json",
    "model_v2.npz",
    "model_v2.json",
    "current.json",
    "gate_report.json",
    "liquid_acceptance_report.json",
    "cfc_selected.json",
    "cfc_tomoe1_distilled.json",
    "task_readiness.json",
    "task_readiness.md",
    "learned_tasks.json",
    "live_43_acceptance_ledger.json",
    "oas_knowledge_bundle.json",
})

MODEL_SUBDIRS_KEEP = frozenset({
    "chess_brain",
    "chess_pro",
    "chess_specialist",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_skip(rel_posix: str, p: Path, *, include_static_assets: bool) -> bool:
    parts = rel_posix.split("/")
    name = p.name
    low_name = name.lower()
    ext = p.suffix.lower()

    if "__pycache__" in parts or ".git" in parts or ".venv" in parts or "testdata" in parts:
        return True
    if ext in {".pyc", ".pyo", ".pyd", ".dart", ".c", ".log", ".tmp", ".lock", ".sqlite3", ".db"}:
        return True
    if ".bak" in low_name or low_name.endswith(".prev"):
        return True
    if rel_posix in PROTECTED_EXACT:
        return True

    top = parts[0]
    if top in CODE_PACKAGES and ext == ".py":
        if name.startswith("test_") or name.endswith("_test.py"):
            return True
        if name in ("build_deploy_package.py", "build_release_package.py", "ci_build_ota_update.py"):
            return True
    if top == "tools":
        if low_name.startswith(("_", "deoas_night", "wait_and_")) or low_name.endswith("_patch_watcher.ps1"):
            return True
        if ext in {".png", ".jpg", ".jpeg", ".bmp"}:
            return True
    if top == "vision" and low_name.startswith("_setup_"):
        return True

    if top == "models":
        if len(parts) == 2:
            return name not in MODEL_TOP_KEEP
        return parts[1] not in MODEL_SUBDIRS_KEEP

    if top == "oas_embedded":
        if len(parts) >= 2 and parts[1] in {"log", "data", "configs", ".github"}:
            return True
        if any("backup" in seg.lower() for seg in parts[1:-1]):
            return True
        if rel_posix.startswith("oas_embedded/config/") and ext == ".json" and name != "template.json":
            return True
        if not include_static_assets and ext in {".png", ".jpg", ".jpeg", ".bmp"}:
            return True

    if not include_static_assets:
        if rel_posix.startswith("standalone/bin/"):
            return True
        if rel_posix.startswith("standalone/assets/") and ext in {".png", ".jpg", ".jpeg", ".bmp"}:
            return True
        if rel_posix.startswith("vision/") and ext in {".pt", ".onnx"}:
            return True

    return False


def build_ota_update(
    *,
    version: str,
    notes: str,
    out_dir: Path,
    repo: str = DEFAULT_REPO,
    hub_url: str = DEFAULT_HUB_URL,
    channel: str = "stable",
    include_static_assets: bool = False,
) -> dict:
    clean_ver = version.strip().lstrip("vV")
    tag = f"v{clean_ver}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-bake OAS knowledge bundle via stdlib AST parser
    from server.oas_knowledge import export_knowledge_bundle

    bundle = export_knowledge_bundle(ROOT / "oas_embedded")
    bundle_bytes = json.dumps(bundle, ensure_ascii=False).encode("utf-8")

    zip_name = f"tomoe-update-{clean_ver}-full.zip"
    zip_path = out_dir / zip_name
    if zip_path.exists():
        zip_path.unlink()

    files_added = 0
    seen_arcnames: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root_rel in INCLUDE_DIRS:
            d = ROOT / root_rel
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if rel in seen_arcnames:
                    continue
                if _should_skip(rel, p, include_static_assets=include_static_assets):
                    continue
                zf.write(p, rel)
                seen_arcnames.add(rel)
                files_added += 1

        # Inject fresh pre-baked OAS knowledge bundle
        if "models/oas_knowledge_bundle.json" not in seen_arcnames:
            zf.writestr("models/oas_knowledge_bundle.json", bundle_bytes)
            seen_arcnames.add("models/oas_knowledge_bundle.json")
            files_added += 1

        for top_f in TOP_FILES:
            p = ROOT / top_f
            if p.is_file() and top_f not in seen_arcnames:
                zf.write(p, top_f)
                seen_arcnames.add(top_f)
                files_added += 1

    sha = _sha256_file(zip_path)
    now_iso = datetime.now(TZ).replace(microsecond=0).isoformat()
    dl_url = f"https://github.com/{repo}/releases/download/{tag}/{zip_name}"
    hub_clean = hub_url.strip().rstrip("/")
    fallbacks = [f"{hub_clean}/api/v1/releases/download/{tag}/{zip_name}"] if hub_clean else []

    manifest = {
        "ok": True,
        "version": clean_ver,
        "engine_version": clean_ver,
        "models_version": clean_ver,
        "channel": channel,
        "kind": "full",
        "source_included": True,
        "bundle_kind": "tomoe-ai-only",
        "published_at": now_iso,
        "notes": notes.strip() or f"Tomoe AI {tag} 自动增量更新",
        "filename": zip_name,
        "files_count": files_added,
        "size_bytes": zip_path.stat().st_size,
        "sha256": sha,
        "download_url": dl_url,
        "fallback_download_urls": fallbacks,
    }
    (out_dir / "latest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Build lightweight Tomoe AI OTA update zip & latest.json in CI")
    ap.add_argument("--version", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist_ci")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--hub-url", default=DEFAULT_HUB_URL)
    ap.add_argument("--include-static-assets", action="store_true")
    args = ap.parse_args()

    manifest = build_ota_update(
        version=args.version,
        notes=args.notes,
        out_dir=args.out_dir,
        repo=args.repo,
        hub_url=args.hub_url,
        include_static_assets=args.include_static_assets,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
