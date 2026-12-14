"""End-to-end tests for opt-in contribution sync, Owner Hub Git auto-push,
contribution merge, and SHA256-verified Pull-Update + Rollback."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import uvicorn

from hub.contribution_hub_server import create_hub_app
from hub.merge_contributions import merge_contributions
from hub.publish_release import publish_release
from server import contribution_sync as cs


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class ContributionAndUpdateE2ETests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tomoe_contrib_test_"))
        self.client_ws = self.tmp / "client_ws"
        (self.client_ws / "data" / "teacher_distill").mkdir(parents=True)
        (self.client_ws / "models" / "chess_pro").mkdir(parents=True)
        (self.client_ws / "webui").mkdir(parents=True)
        (self.client_ws / "web").mkdir(parents=True)

        # Seed client workspace with fake user data (including sensitive fields to verify redaction)
        (self.client_ws / "data" / "profiles.json").write_text(
            json.dumps({"tomoe1": {"serial": "127.0.0.1:16384"}}), encoding="utf-8"
        )
        (self.client_ws / "webui" / "llm_config.json").write_text(
            json.dumps({"api_key": "MY_PRIVATE_KEY_DO_NOT_OVERWRITE"}), encoding="utf-8"
        )
        (self.client_ws / "data" / "installed_version.json").write_text(
            json.dumps({
                "version": "1.0.0",
                "engine_version": "1.0.0",
                "models_version": "1.0.0",
                "channel": "stable",
                "zero_source": True,
            }),
            encoding="utf-8",
        )
        # Seed baseline model vs locally iterated model
        (self.client_ws / "models" / "model_v1.npz").write_bytes(b"BASELINE_V1_BYTES")
        (self.client_ws / "models" / "model_v2.npz").write_bytes(b"LOCALLY_TRAINED_V2_ITERATION")
        (self.client_ws / "data" / "baseline_models_sha256.json").write_text(
            json.dumps({"models/model_v1.npz": cs._sha256_bytes(b"BASELINE_V1_BYTES")}),
            encoding="utf-8",
        )
        (self.client_ws / "data" / "teacher_distill" / "ep1.jsonl").write_text(
            json.dumps({
                "task": "AreaBoss",
                "page": "page_area_boss",
                "action": "click:I_PREPARE_HIGHLIGHT",
                "api_key": "SECRET_SHOULD_BE_STRIPPED",
                "serial": "127.0.0.1:16384",
                "path": r"C:\Users\12296\Desktop\secret.png",
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Create bare remote Git repo + local Owner Hub Git repo
        self.bare_remote = self.tmp / "owner_remote.git"
        self.bare_remote.mkdir()
        _git(self.bare_remote, "init", "--bare")

        self.hub_repo = self.tmp / "hub_repo"
        self.hub_repo.mkdir()
        _git(self.hub_repo, "init")
        _git(self.hub_repo, "config", "user.name", "Owner")
        _git(self.hub_repo, "config", "user.email", "owner@tomoe.local")
        (self.hub_repo / "README.md").write_text("# Tomoe Owner Repo\n", encoding="utf-8")
        _git(self.hub_repo, "add", "README.md")
        _git(self.hub_repo, "commit", "-m", "initial")
        _git(self.hub_repo, "remote", "add", "origin", str(self.bare_remote))

        self.releases_dir = self.tmp / "hub_releases"
        self.releases_dir.mkdir()

        # Start real Hub HTTP server on ephemeral local port
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.hub_port = s.getsockname()[1]

        hub_app = create_hub_app(
            repo_dir=self.hub_repo,
            releases_dir=self.releases_dir,
            branch="contrib/incoming",
            auto_push=True,
            upload_key="test-upload-key",
        )
        self.hub_server = uvicorn.Server(
            uvicorn.Config(hub_app, host="127.0.0.1", port=self.hub_port, log_level="error")
        )
        self.hub_thread = threading.Thread(target=self.hub_server.run, daemon=True)
        self.hub_thread.start()
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.hub_port}/api/v1/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        # Patch cs.WORKSPACE and TOMOE_DATA_DIR to isolated temp dir
        self._orig_ws = cs.WORKSPACE
        self._orig_env = os.environ.get("TOMOE_DATA_DIR")
        cs.WORKSPACE = self.client_ws
        os.environ["TOMOE_DATA_DIR"] = str(self.client_ws / "data")

    def tearDown(self) -> None:
        self.hub_server.should_exit = True
        self.hub_thread.join(timeout=5)
        cs.WORKSPACE = self._orig_ws
        if self._orig_env is None:
            os.environ.pop("TOMOE_DATA_DIR", None)
        else:
            os.environ["TOMOE_DATA_DIR"] = self._orig_env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_full_opt_in_upload_git_push_merge_and_pull_update_rollback(self) -> None:
        from fastapi import FastAPI
        app = FastAPI()
        cs.attach_routes(app)
        client = TestClient(app)

        # 1. Default state MUST be disabled (unchecked) and block sync with 403
        r0 = client.get("/tomoe-ai/contribution/config").json()
        self.assertFalse(r0["config"]["enabled"])
        r_block = client.post("/tomoe-ai/contribution/sync", json={})
        self.assertEqual(r_block.status_code, 403)

        # 1b. Update status MUST report pending_restart_update=None (not {}) when no staged update exists
        upd0 = client.get("/tomoe-ai/update/status").json()
        self.assertTrue(upd0["ok"])
        self.assertIsNone(upd0["pending_restart_update"])

        # 2. Preview shows sanitized trace + ONLY modified model_v2.npz (skipping unchanged baseline model_v1.npz)
        prev = client.get("/tomoe-ai/contribution/preview").json()
        rel_paths = [it["rel_path"] for it in prev["items"]]
        self.assertIn("data/teacher_distill/ep1.jsonl", rel_paths)
        self.assertIn("models/model_v2.npz", rel_paths)
        self.assertNotIn("models/model_v1.npz", rel_paths)

        # 3. User ticks checkbox in bot + sets Hub URL -> sync succeeds and pushes to Owner's Git remote!
        hub_url = f"http://127.0.0.1:{self.hub_port}"
        r_cfg = client.post("/tomoe-ai/contribution/config", json={
            "enabled": True,
            "share_training_data": True,
            "share_model_iterations": True,
            "hub_url": hub_url,
            "upload_key": "test-upload-key",
            "consent_source": "tomoe_bot_checkbox",
        })
        self.assertEqual(r_cfg.status_code, 200)

        r_sync = client.post("/tomoe-ai/contribution/sync", json={})
        self.assertEqual(r_sync.status_code, 200, r_sync.text)
        body = r_sync.json()
        self.assertEqual(body["status"], "uploaded")
        self.assertTrue(body["hub_response"]["git_pushed"])
        self.assertIsNotNone(body["hub_response"]["git_commit"])

        # Verify Git remote received the commit on branch `contrib/incoming`!
        log_out = _git(self.bare_remote, "log", "contrib/incoming", "-n", "1", "--oneline").stdout.strip()
        self.assertIn("contrib(", log_out)

        # Verify uploaded trace in owner repo has ZERO leaked secrets/paths!
        uploaded_ep = next((self.hub_repo / "contributions").rglob("ep1.jsonl"))
        ep_text = uploaded_ep.read_text(encoding="utf-8")
        self.assertNotIn("SECRET_SHOULD_BE_STRIPPED", ep_text)
        self.assertNotIn("12296", ep_text)
        self.assertNotIn("16384", ep_text)
        self.assertIn("I_PREPARE_HIGHLIGHT", ep_text)

        # Second sync should report up_to_date (0 redundant uploads)
        r_sync2 = client.post("/tomoe-ai/contribution/sync", json={}).json()
        self.assertEqual(r_sync2["status"], "up_to_date")
        self.assertEqual(r_sync2["uploaded_files"], 0)

        # 4. Owner merges community contributions
        merged_dir = self.tmp / "merged"
        rep = merge_contributions(self.hub_repo, merged_dir)
        self.assertEqual(rep["bundles_scanned"], 1)
        self.assertEqual(rep["unique_trace_records"], 1)
        self.assertEqual(rep["model_candidates_count"], 1)

        # 5. Owner publishes v1.0.1 model update -> Client checks, pulls, verifies protected files, and rolls back!
        fake_owner_src = self.tmp / "owner_stage"
        (fake_owner_src / "engine" / "models").mkdir(parents=True)
        (fake_owner_src / "engine" / "web").mkdir(parents=True)
        (fake_owner_src / "engine" / "models" / "model_v2.npz").write_bytes(b"OFFICIAL_V1_0_1_SUPER_MODEL")
        (fake_owner_src / "engine" / "web" / "console.html").write_text("<html>v1.0.1</html>", encoding="utf-8")

        manifest = publish_release(
            version="1.0.1",
            kind="models",
            notes="合并社区数据后的 v1.0.1 模型升级",
            releases_dir=self.releases_dir,
            release_stage=fake_owner_src,
        )
        self.assertEqual(manifest["version"], "1.0.1")

        # Client checks update
        chk = client.get("/tomoe-ai/update/check").json()
        self.assertTrue(chk["ok"])
        self.assertTrue(chk["has_update"])
        self.assertEqual(chk["latest"]["version"], "1.0.1")

        # Without confirm=true -> 403
        self.assertEqual(client.post("/tomoe-ai/update/apply", json={"confirm": False}).status_code, 403)

        # With confirm=true -> downloads, verifies SHA256, updates model_v2.npz, keeps user configs intact!
        ap_res = client.post("/tomoe-ai/update/apply", json={"confirm": True})
        self.assertEqual(ap_res.status_code, 200, ap_res.text)
        ap_data = ap_res.json()
        self.assertEqual(ap_data["updated_to"], "1.0.1")
        self.assertEqual((self.client_ws / "models" / "model_v2.npz").read_bytes(), b"OFFICIAL_V1_0_1_SUPER_MODEL")
        # Protected user configs MUST remain completely untouched
        self.assertEqual(
            json.loads((self.client_ws / "webui" / "llm_config.json").read_text(encoding="utf-8"))["api_key"],
            "MY_PRIVATE_KEY_DO_NOT_OVERWRITE",
        )
        self.assertEqual(
            json.loads((self.client_ws / "data" / "profiles.json").read_text(encoding="utf-8"))["tomoe1"]["serial"],
            "127.0.0.1:16384",
        )
        # Newly pulled official model_v2.npz is now recorded as baseline -> client won't re-upload it!
        prev_after = client.get("/tomoe-ai/contribution/preview").json()
        self.assertEqual(prev_after["model_iteration_count"], 0)

        # 6. Rollback restores previous version & previous model_v2.npz!
        rb = client.post("/tomoe-ai/update/rollback").json()
        self.assertTrue(rb["ok"])
        self.assertEqual(rb["version"], "1.0.0")
        self.assertEqual((self.client_ws / "models" / "model_v2.npz").read_bytes(), b"LOCALLY_TRAINED_V2_ITERATION")

        # 7. Async apply-async + progress polling works without blocking
        a_res = client.post("/tomoe-ai/update/apply-async", json={"confirm": True})
        self.assertEqual(a_res.status_code, 200, a_res.text)
        self.assertTrue(a_res.json()["ok"])
        deadline = time.monotonic() + 10.0
        prog = {}
        while time.monotonic() < deadline:
            prog = client.get("/tomoe-ai/update/progress").json()
            if not prog.get("running") and prog.get("stage") in ("done", "error"):
                break
            time.sleep(0.05)
        self.assertEqual(prog.get("stage"), "done", prog)
        self.assertEqual((prog.get("result") or {}).get("updated_to"), "1.0.1")

    def test_default_hub_and_manifest_urls_backfilled_when_missing_or_blank(self) -> None:
        # Simulate Git-clone / legacy user with NO release_channel.json and blank URLs in contribution_config.json
        (self.client_ws / "data" / "contribution_config.json").write_text(
            json.dumps({"client_id": "u_legacy123456", "enabled": False, "hub_url": "", "update_manifest_url": ""}),
            encoding="utf-8",
        )
        cfg = cs.load_config()
        self.assertEqual(cfg["hub_url"], cs.DEFAULT_HUB_URL)
        self.assertEqual(cfg["update_manifest_url"], cs.DEFAULT_UPDATE_MANIFEST_URL)
        self.assertEqual(cfg["repo_display"], cs.DEFAULT_REPO_DISPLAY)

        # Manifest candidates should include both Hub and GitHub with automatic fallback
        cands = cs._resolve_manifest_candidates(cfg, "stable")
        self.assertEqual(len(cands), 2)
        self.assertTrue(cands[0].startswith(cs.DEFAULT_HUB_URL))
        self.assertEqual(cands[1], cs.DEFAULT_UPDATE_MANIFEST_URL)

        # Download candidates should derive Hub proxy URL when GitHub release URL is primary
        dl_cands = cs._resolve_download_candidates(
            {
                "download_url": "https://github.com/tomoe1-1/tomoe-ai/releases/download/v1.0.11/tomoe-update-1.0.11-full.zip",
            },
            cfg,
            manifest_source_url=cands[0],
        )
        self.assertEqual(
            dl_cands[0],
            f"{cs.DEFAULT_HUB_URL}/api/v1/releases/download/v1.0.11/tomoe-update-1.0.11-full.zip",
        )
        self.assertEqual(
            dl_cands[1],
            "https://github.com/tomoe1-1/tomoe-ai/releases/download/v1.0.11/tomoe-update-1.0.11-full.zip",
        )


if __name__ == "__main__":
    unittest.main()
