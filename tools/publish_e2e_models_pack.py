"""Package trained E2E policy checkpoints (`models/e2e_policy/`) into a portable
optional model pack (`tomoe-e2e-models.zip`) with relative POSIX registry paths.

Includes:
- `models/e2e_policy/<task>/checkpoint.pt` (production checkpoints only; skips duplicate `candidate.pt`)
- `models/e2e_policy/<task>/eval_report.json`
- `models/e2e_policy/registry.json` (sanitized to portable relative paths like `AreaBoss/checkpoint.pt`)

Usage:
    python tools/publish_e2e_models_pack.py [--upload-tag v1.0.12]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse
import zipfile

ROOT = Path(__file__).resolve().parents[1]
E2E_ROOT = ROOT / "models" / "e2e_policy"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_portable_e2e_rel(raw: str) -> str:
    s = str(raw or "").strip().replace("\\", "/")
    marker = "models/e2e_policy/"
    idx = s.lower().find(marker)
    if idx >= 0:
        return s[idx + len(marker):].lstrip("/")
    return s


def sanitize_registry(reg: dict) -> dict:
    out = json.loads(json.dumps(reg))
    if isinstance(out.get("promoted_by_task"), dict):
        out["promoted_by_task"] = {
            k: _to_portable_e2e_rel(v) for k, v in out["promoted_by_task"].items()
        }
    if isinstance(out.get("models"), dict):
        for meta in out["models"].values():
            if isinstance(meta, dict) and meta.get("checkpoint"):
                meta["checkpoint"] = _to_portable_e2e_rel(meta["checkpoint"])
    return out


def build_e2e_models_zip(out_zip: Path) -> dict:
    if not E2E_ROOT.is_dir():
        raise FileNotFoundError(f"E2E model root not found: {E2E_ROOT}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()

    files_added = 0
    ckpts_added = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for ckpt in sorted(E2E_ROOT.glob("*/checkpoint.pt")):
            rel = ckpt.relative_to(ROOT).as_posix()
            zf.write(ckpt, rel)
            files_added += 1
            ckpts_added += 1
            ev = ckpt.with_name("eval_report.json")
            if ev.is_file():
                zf.write(ev, ev.relative_to(ROOT).as_posix())
                files_added += 1

        reg_path = E2E_ROOT / "registry.json"
        if reg_path.is_file():
            sanitized = sanitize_registry(json.loads(reg_path.read_text(encoding="utf-8-sig")))
            zf.writestr(
                "models/e2e_policy/registry.json",
                json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n",
            )
            files_added += 1

    return {
        "zip_path": str(out_zip),
        "checkpoints": ckpts_added,
        "files_count": files_added,
        "size_bytes": out_zip.stat().st_size,
        "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2),
        "sha256": _sha256_file(out_zip),
    }


def upload_asset_to_release(repo: str, tag: str, file_path: Path) -> str:
    import requests

    gcm = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        capture_output=True,
        text=True,
        check=False,
    )
    tok = next((l.split("=", 1)[1].strip() for l in gcm.stdout.splitlines() if l.startswith("password=")), "")
    if not tok:
        raise RuntimeError("Missing GitHub token from git credential fill")

    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "TomoeAI-E2EModelsPublisher/1.0",
    }
    rel_url = (
        f"https://api.github.com/repos/{repo}/releases/latest"
        if tag == "latest"
        else f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    )
    r = requests.get(rel_url, headers=headers, timeout=20)
    r.raise_for_status()
    rel = r.json()
    for ex in rel.get("assets") or []:
        if ex.get("name") == file_path.name:
            requests.delete(
                f"https://api.github.com/repos/{repo}/releases/assets/{ex['id']}",
                headers=headers,
                timeout=30,
            )
    upload_base = rel["upload_url"].split("{", 1)[0]
    upload_url = f"{upload_base}?name={urllib.parse.quote(file_path.name)}"
    up_headers = dict(headers)
    up_headers["Content-Type"] = "application/zip"
    up_headers["Content-Length"] = str(file_path.stat().st_size)
    with file_path.open("rb") as fh:
        resp = requests.post(upload_url, headers=up_headers, data=fh, timeout=1800)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Upload failed HTTP {resp.status_code}: {resp.text[:300]}")
    return str(resp.json().get("browser_download_url") or "")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Package portable Tomoe AI E2E policy checkpoints")
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "tomoe-e2e-models.zip")
    ap.add_argument("--repo", default="tomoe1-1/tomoe-ai")
    ap.add_argument("--upload-tag", default="", help="Optional GitHub Release tag (or 'latest') to upload the zip to")
    args = ap.parse_args()

    info = build_e2e_models_zip(args.out)
    if args.upload_tag:
        info["download_url"] = upload_asset_to_release(args.repo, args.upload_tag, args.out)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
