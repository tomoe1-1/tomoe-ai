"""Comprehensive tests for e2e_policy (model, safety, recorder, dataset, train, runtime)."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from e2e_policy import ACTION_TO_IDX, GRID_H, GRID_W, INPUT_H, INPUT_W, SCREEN_H, SCREEN_W
from e2e_policy.dataset import E2ESequenceDataset, augment_episode_frame, discover_episodes, split_episodes
from e2e_policy.eval import benchmark_inference, check_promotion_gate, evaluate_model
from e2e_policy.model import (
    E2EVisualCfCPolicy,
    LiquidCfCCell,
    STEP_SCALAR_DIM,
    compute_e2e_loss,
    decode_spatial_point,
    encode_gaussian_target,
)
from e2e_policy.recorder import TrajectoryRecorder, save_frame_jpeg, should_record_task
from e2e_policy.runtime import E2EPolicyRuntime, execute_pixel_action, resolve_e2e_checkpoint
from e2e_policy.safety import PixelAction, SafetyGuard


def _make_synthetic_episodes(root: Path, task: str = "DraftDuel", n_eps: int = 4, steps_per_ep: int = 6) -> None:
    """Create deterministic synthetic RGB episodes where bright markers match target coords."""
    rng = np.random.default_rng(123)
    for ep_i in range(n_eps):
        rec = TrajectoryRecorder(task=task, config="test", run_id=f"ep_{ep_i:02d}", root=root)
        for s_i in range(steps_per_ep):
            img = np.full((360, 640, 3), 25, dtype=np.uint8)
            if s_i == steps_per_ep - 1:
                # Terminal frame: bright green banner at top -> done
                img[0:40, :, 1] = 220
                rec.record_done(img, reason="completed")
            elif s_i == steps_per_ep - 2:
                # Drag step: cyan source card -> orange field slot
                x1, y1, x2, y2 = 320, 580, 640, 320
                img[270:310, 140:180] = (0, 220, 220)
                img[140:180, 300:340] = (255, 140, 0)
                rec.begin_action("drag", img, x1=x1, y1=y1, x2=x2, y2=y2, immediate_changed=True)
            else:
                # Click step: bright white target box at deterministic location
                cx = 200 + s_i * 200
                cy = 200 + (s_i % 2) * 240
                sx, sy = cx // 2, cy // 2
                img[max(0, sy - 18) : min(360, sy + 18), max(0, sx - 18) : min(640, sx + 18)] = 240
                noise = rng.integers(0, 10, size=img.shape, dtype=np.uint8)
                rec.begin_action("click", np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8),
                                 x1=cx, y1=cy, immediate_changed=True)
        rec.close(reason="done", completed=True)


class TestE2EPolicyCore(unittest.TestCase):
    def test_liquid_cfc_cell_time_modulation(self):
        cell = LiquidCfCCell(input_dim=16, hidden_dim=32, dropout=0.0)
        cell.eval()
        x = torch.randn(2, 16)
        h0 = torch.randn(2, 32)
        h_fast = cell(x, h0, torch.tensor([[0.1], [0.1]]))
        h_slow = cell(x, h0, torch.tensor([[30.0], [30.0]]))
        self.assertEqual(h_fast.shape, (2, 32))
        self.assertFalse(torch.allclose(h_fast, h_slow, atol=1e-4))

    def test_spatial_encode_decode_roundtrip(self):
        for tx, ty in [(64, 48), (640, 360), (1210, 680), (955, 217)]:
            soft, gy, gx, dx, dy = encode_gaussian_target(torch.tensor([tx]), torch.tensor([ty]), sigma=0.8)
            logits = torch.log(soft.clamp(min=1e-8)).reshape(GRID_H, GRID_W)
            off = torch.zeros((2, GRID_H, GRID_W))
            off[0, gy[0], gx[0]] = dx[0]
            off[1, gy[0], gx[0]] = dy[0]
            px, py, mass = decode_spatial_point(logits, off)
            self.assertLessEqual(abs(px - tx), 2)
            self.assertLessEqual(abs(py - ty), 2)
            self.assertGreater(mass, 0.85)

    def test_model_forward_backward_and_step(self):
        model = E2EVisualCfCPolicy(pretrained_backbone=False)
        B, T = 2, 3
        batch = {
            "images": torch.randn(B, T, 3, INPUT_H, INPUT_W),
            "task_ids": torch.tensor([[1, 1, 1], [2, 2, 2]], dtype=torch.long),
            "prev_actions": torch.tensor([[6, 0, 1], [6, 0, 0]], dtype=torch.long),
            "step_scalars": torch.zeros(B, T, STEP_SCALAR_DIM),
            "dts": torch.ones(B, T, 1),
            "action_ids": torch.tensor([[0, 1, 5], [0, 2, 4]], dtype=torch.long),
            "x1": torch.tensor([[640.0, 300.0, 0.0], [200.0, 600.0, 0.0]]),
            "y1": torch.tensor([[360.0, 580.0, 0.0], [180.0, 500.0, 0.0]]),
            "x2": torch.tensor([[640.0, 640.0, 0.0], [200.0, 600.0, 0.0]]),
            "y2": torch.tensor([[360.0, 300.0, 0.0], [180.0, 200.0, 0.0]]),
            "valid_mask": torch.ones(B, T),
            "sample_weight": torch.ones(B, T),
        }
        out = model.forward_sequence(
            batch["images"], batch["task_ids"], batch["prev_actions"], batch["step_scalars"], batch["dts"]
        )
        loss, metrics = compute_e2e_loss(out, batch)
        loss.backward()
        self.assertTrue(np.isfinite(metrics["total"]))
        self.assertEqual(out["start_logits"].shape, (B, T, GRID_H, GRID_W))
        self.assertEqual(out["end_logits"].shape, (B, T, GRID_H, GRID_W))

        model.eval()
        act, h = model.step(
            batch["images"][:1, 0],
            batch["task_ids"][:1, 0],
            batch["prev_actions"][:1, 0],
            batch["step_scalars"][:1, 0],
            batch["dts"][:1, 0],
            None,
        )
        self.assertIn(act.kind, ACTION_TO_IDX)
        self.assertEqual(h.shape, (1, model.hidden_dim))

    def test_safety_guard_blocks_loop_forbidden_and_short_drag(self):
        guard = SafetyGuard(
            min_conf=0.5,
            min_spatial_conf=0.1,
            max_same_spot_unchanged=2,
            forbidden_rects=((1000, 0, 1279, 80),),
        )
        # Forbidden zone
        v_forb = guard.check(PixelAction("click", 1100, 30, conf=0.9, action_conf=0.95, spatial_conf=0.8))
        self.assertFalse(v_forb.allowed)
        self.assertIn("forbidden", v_forb.reason)

        # Short degenerate drag
        v_drag = guard.check(PixelAction("drag", 500, 500, 505, 505, conf=0.9, action_conf=0.95, spatial_conf=0.8))
        self.assertFalse(v_drag.allowed)
        self.assertIn("degenerate_drag", v_drag.reason)

        # Anti-loop on repeated unchanged clicks
        act = PixelAction("click", 400, 300, conf=0.9, action_conf=0.95, spatial_conf=0.8)
        self.assertTrue(guard.check(act).allowed)
        guard.observe_outcome(act, False)
        guard.observe_outcome(act, False)
        v_loop = guard.check(PixelAction("click", 408, 305, conf=0.9, action_conf=0.95, spatial_conf=0.8))
        self.assertFalse(v_loop.allowed)
        self.assertIn("same_spot_loop", v_loop.reason)

    def test_augmentation_shifts_coordinates_consistently(self):
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        _, nx1, ny1, nx2, ny2 = augment_episode_frame(img, 640, 360, 320, 180, 0.02, -0.02, 1.0, 1.0)
        self.assertAlmostEqual(nx1, 640 + 0.02 * SCREEN_W, places=2)
        self.assertAlmostEqual(ny1, 360 - 0.02 * SCREEN_H, places=2)
        self.assertAlmostEqual(nx2, 320 + 0.02 * SCREEN_W, places=2)
        self.assertAlmostEqual(ny2, 180 - 0.02 * SCREEN_H, places=2)

    def test_recorder_policy_filter_and_pending_change_detection(self):
        with patch.dict("os.environ", {"TOMOE_E2E_RECORD_TASKS": ""}, clear=False):
            self.assertTrue(should_record_task("DraftDuel"))
            self.assertTrue(should_record_task("WantedQuests"))
            self.assertTrue(should_record_task("KekkaiUtilize"))
            self.assertTrue(should_record_task("RyouToppa"))
        with patch.dict("os.environ", {"TOMOE_E2E_RECORD_TASKS": "priority"}, clear=False):
            self.assertTrue(should_record_task("DraftDuel"))
            self.assertFalse(should_record_task("RyouToppa"))
        with tempfile.TemporaryDirectory() as td:
            rec = TrajectoryRecorder("WantedQuests", "tomoe2", run_id="r1", root=Path(td))
            img1 = np.zeros((360, 640, 3), dtype=np.uint8)
            img2 = np.full((360, 640, 3), 120, dtype=np.uint8)
            rec.set_context(source="dagger_fallback", dagger_correction=True)
            rec.begin_action("click", img1, x1=500, y1=400, control_name="TEST_BTN")
            rec.finish_action(img2)
            rec.record_wait(img2, reason="battle_wait")
            rec.record_done(img2, reason="completed")
            rec.close(reason="completed", completed=True)

            eps = discover_episodes([Path(td)], tasks=["WantedQuests"])
            self.assertEqual(len(eps), 1)
            steps = eps[0]["steps"]
            self.assertEqual([s["kind"] for s in steps], ["click", "wait", "done"])
            self.assertTrue(steps[0]["changed"])
            self.assertTrue(steps[0]["dagger_correction"])

    def test_end_to_end_train_eval_registry_and_runtime_takeover(self):
        from e2e_policy.train import train_e2e_policy

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            traj_root = root / "trajs"
            model_root = root / "models"
            reg_path = model_root / "registry.json"
            _make_synthetic_episodes(traj_root, task="DraftDuel", n_eps=4, steps_per_ep=6)

            report = train_e2e_policy(
                tasks=["DraftDuel"],
                trajectory_root=traj_root,
                output_dir=model_root / "DraftDuel",
                model_key="DraftDuel",
                epochs=2,
                batch_size=2,
                seq_len=6,
                pretrained_backbone=False,
                device_str="cpu",
                registry_path=reg_path,
                min_val_episodes=1,
                min_val_steps=1,
            )
            self.assertTrue(report["ok"])
            ckpt = Path(report["checkpoint"])
            self.assertTrue(ckpt.is_file())
            self.assertTrue(reg_path.is_file())

            # Canary env override resolves checkpoint cleanly
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": "DraftDuel"}, clear=False):
                resolved, mode = resolve_e2e_checkpoint("DraftDuel", registry_path=reg_path, model_root=model_root)
                self.assertEqual(resolved, ckpt)
                self.assertIn(mode, ("promoted_registry", "forced_canary"))

            # Runtime predicts and executes pixel action without any OAS RuleImage
            rt = E2EPolicyRuntime(ckpt, "DraftDuel", device_str="cpu", min_conf=0.0, min_spatial_conf=0.0)
            frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
            act, verdict, lat_ms = rt.predict(frame, last_changed=None)
            self.assertTrue(verdict.allowed)
            self.assertGreater(lat_ms, 0.0)

            clicked = []
            fake_dev = types.SimpleNamespace(
                click=lambda x, y, control_name="": clicked.append((x, y, control_name)) or True,
                swipe=lambda p1, p2, control_name="": clicked.append((p1, p2, control_name)) or True,
                drag=lambda p1, p2, name="": clicked.append((p1, p2, name)) or True,
                press_escape=lambda: clicked.append(("back",)),
            )
            self.assertTrue(execute_pixel_action(fake_dev, PixelAction("click", 321, 210), task="DraftDuel"))
            self.assertEqual(clicked[-1][:2], (321, 210))

    def test_flywheel_single_cycle_and_training_status_view(self):
        from e2e_policy.flywheel import E2EFlywheel
        from server import training_status

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            traj_root = root / "trajs"
            model_root = root / "models"
            _make_synthetic_episodes(traj_root, task="DraftDuel", n_eps=3, steps_per_ep=7)

            fw = E2EFlywheel(
                interval_s=1800,
                epochs=1,
                batch_size=2,
                seq_len=7,
                device_str="cpu",
                trajectory_root=traj_root,
                model_root=model_root,
            )
            res = fw.run_cycle(force=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["cycle"], 1)
            self.assertTrue((model_root / "flywheel_status.json").is_file())
            self.assertTrue((model_root / "flywheel_history.jsonl").is_file())

            # Second cycle without new data must skip cleanly
            res2 = fw.run_cycle(force=False)
            self.assertTrue(res2.get("skipped"))
            self.assertEqual(res2.get("reason"), "no_new_data")

            with (
                patch.object(training_status, "E2E_MODEL_DIR", model_root),
                patch.object(training_status, "E2E_STATUS_FILE", model_root / "flywheel_status.json"),
                patch.object(training_status, "E2E_STATE_FILE", model_root / "flywheel_state.json"),
                patch.object(training_status, "E2E_HISTORY_FILE", model_root / "flywheel_history.jsonl"),
                patch.object(training_status, "E2E_REGISTRY_FILE", model_root / "registry.json"),
                patch.object(training_status, "E2E_TRAJ_DIR", traj_root),
            ):
                view = training_status.build_e2e_status()
                self.assertEqual(view["engine"], "e2e_visual_cfc")
                self.assertEqual(view["cycle"], 1)
                self.assertEqual(view["current"]["version"], "E2E-1")
                self.assertEqual(view["current"]["n_labels"], 6)
                self.assertEqual(len(view["recent"]), 1)
                self.assertIn("DraftDuel", view["models"])

    def test_recency_time_decay_weighting(self):
        from e2e_policy.dataset import compute_recency_weight

        now_ts = 1800000000.0
        self.assertAlmostEqual(compute_recency_weight(now_ts, now_ts, half_life_days=14.0), 1.0, places=5)
        self.assertAlmostEqual(compute_recency_weight(now_ts - 14 * 86400, now_ts, half_life_days=14.0), 0.5, places=5)
        self.assertAlmostEqual(compute_recency_weight(now_ts - 28 * 86400, now_ts, half_life_days=14.0), 0.25, places=5)
        self.assertAlmostEqual(compute_recency_weight(now_ts - 120 * 86400, now_ts, half_life_days=14.0, min_weight=0.15), 0.15, places=5)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = np.full((360, 640, 3), 40, dtype=np.uint8)
            f_old = root / "old.jpg"
            f_new = root / "new.jpg"
            save_frame_jpeg(img, f_old)
            save_frame_jpeg(img, f_new)
            eps = [
                {"episode_id": "DraftDuel/old", "task": "DraftDuel", "steps": [
                    {"task": "DraftDuel", "kind": "click", "x1": 100, "y1": 100, "ts": now_ts - 28 * 86400, "frame_path": str(f_old), "source": "runtime"},
                ]},
                {"episode_id": "DraftDuel/new", "task": "DraftDuel", "steps": [
                    {"task": "DraftDuel", "kind": "click", "x1": 200, "y1": 200, "ts": now_ts, "frame_path": str(f_new), "source": "runtime"},
                ]},
            ]
            ds = E2ESequenceDataset(eps, seq_len=1, augment=False, recency_half_life_days=14.0)
            w_old = float(ds[0]["sample_weight"][0].item())
            w_new = float(ds[1]["sample_weight"][0].item())
            self.assertAlmostEqual(w_new / w_old, 4.0, places=3)


if __name__ == "__main__":
    unittest.main()
