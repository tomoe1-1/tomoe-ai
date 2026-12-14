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

        # Global consecutive-unchanged circuit breaker across DIFFERENT coordinates
        guard2 = SafetyGuard(min_conf=0.5, min_spatial_conf=0.1, max_same_spot_unchanged=5, max_consecutive_unchanged=3)
        for pt in [(200, 200), (400, 300), (600, 400)]:
            a = PixelAction("click", pt[0], pt[1], conf=0.9, action_conf=0.95, spatial_conf=0.8)
            self.assertTrue(guard2.check(a).allowed)
            guard2.observe_outcome(a, False)
        v_consec = guard2.check(PixelAction("click", 800, 500, conf=0.9, action_conf=0.95, spatial_conf=0.8))
        self.assertFalse(v_consec.allowed)
        self.assertIn("consecutive_unchanged_loop", v_consec.reason)

        # Oscillation / waterfall ping-pong detector (A->B->A->C->A->D->A), reset by wait
        guard3 = SafetyGuard(min_conf=0.5, min_spatial_conf=0.1, max_oscillation_repeats=3, oscillation_window=8)
        seq = [(623, 221), (660, 380), (624, 220), (661, 502), (622, 223), (659, 653)]
        for x, y in seq:
            a = PixelAction("click", x, y, conf=0.9, action_conf=0.95, spatial_conf=0.8)
            self.assertTrue(guard3.check(a).allowed)
            guard3.observe_outcome(a, True)
        v_osc = guard3.check(PixelAction("click", 625, 222, conf=0.9, action_conf=0.95, spatial_conf=0.8))
        self.assertFalse(v_osc.allowed)
        self.assertIn("oscillation_loop", v_osc.reason)
        # Wait clears oscillation window (e.g. entering battle between raid cards)
        guard3.observe_outcome(PixelAction("wait", conf=0.9, action_conf=0.95), True)
        self.assertTrue(guard3.check(PixelAction("click", 625, 222, conf=0.9, action_conf=0.95, spatial_conf=0.8)).allowed)

        # Premature / low-confidence / post-unchanged `done` must be rejected to DAgger fallback
        guard4 = SafetyGuard(min_conf=0.55, min_done_conf=0.85, min_actions_before_done=3)
        v_low_done = guard4.check(PixelAction("done", conf=0.60, action_conf=0.60))
        self.assertFalse(v_low_done.allowed)
        self.assertIn("low_done_conf", v_low_done.reason)
        v_early_done = guard4.check(PixelAction("done", conf=0.95, action_conf=0.95))
        self.assertFalse(v_early_done.allowed)
        self.assertIn("premature_done", v_early_done.reason)
        for _ in range(3):
            guard4.observe_outcome(PixelAction("click", 300, 300, conf=0.9, action_conf=0.95, spatial_conf=0.8), True)
        guard4.observe_outcome(PixelAction("click", 400, 300, conf=0.9, action_conf=0.95, spatial_conf=0.8), False)
        v_unch_done = guard4.check(PixelAction("done", conf=0.95, action_conf=0.95))
        self.assertFalse(v_unch_done.allowed)
        self.assertIn("done_after_unchanged", v_unch_done.reason)
        guard4.observe_external_step(changed=True)
        self.assertTrue(guard4.check(PixelAction("done", conf=0.95, action_conf=0.95)).allowed)

    def test_promotion_gate_requires_live_shadow_when_enabled(self):
        vm = {"episodes": 6, "live_episodes": 6, "steps": 120, "spatial_steps": 90, "action_acc": 0.96, "coord_hit_60px": 0.91}
        ok_off, _ = check_promotion_gate(vm, require_live_shadow=False)
        self.assertTrue(ok_off)
        ok_bad, reasons = check_promotion_gate(
            vm,
            require_live_shadow=True,
            shadow_metrics={"spatial_steps": 100, "changed_true_hit60": 0.71},
        )
        self.assertFalse(ok_bad)
        self.assertTrue(any("live_shadow_hit60" in r for r in reasons))
        ok_good, reasons2 = check_promotion_gate(
            vm,
            require_live_shadow=True,
            shadow_metrics={"spatial_steps": 80, "changed_true_hit60": 0.88},
        )
        self.assertTrue(ok_good, reasons2)

    def test_augmentation_shifts_coordinates_consistently(self):
        from e2e_policy.dataset import prepare_batch_images, preprocess_rgb

        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(INPUT_H, INPUT_W, 3), dtype=np.uint8)
        aug_img, nx1, ny1, nx2, ny2 = augment_episode_frame(img, 640, 360, 320, 180, 0.02, -0.02, 1.05, 0.95)
        self.assertAlmostEqual(nx1, 640 + 0.02 * SCREEN_W, places=2)
        self.assertAlmostEqual(ny1, 360 - 0.02 * SCREEN_H, places=2)
        self.assertAlmostEqual(nx2, 320 + 0.02 * SCREEN_W, places=2)
        self.assertAlmostEqual(ny2, 180 - 0.02 * SCREEN_H, places=2)

        # Verify on-device uint8 path matches CPU augment + preprocess closely (within uint8 rounding)
        ref = preprocess_rgb(aug_img)
        batch_u8 = {
            "images": torch.from_numpy(img).unsqueeze(0).unsqueeze(0),  # (1, 1, H, W, 3)
            "aug_params": torch.tensor([[0.02, -0.02, 1.05, 0.95]], dtype=torch.float32),
        }
        got = prepare_batch_images(batch_u8)[0, 0].numpy()
        self.assertLess(float(np.abs(got - ref).max()), 0.03)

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

    def test_action_weights_handles_absent_classes(self):
        from e2e_policy.train import _compute_action_weights

        # Simulate realistic live distribution: click dominates, swipe/done rare, drag/back/wait absent
        steps = (
            [{"kind": "click", "changed": True}] * 100
            + [{"kind": "swipe", "changed": True}] * 5
            + [{"kind": "done", "changed": True}] * 5
        )
        eps = [{"episode_id": "RyouToppa/r1", "task": "RyouToppa", "steps": steps}]
        w = _compute_action_weights(eps, torch.device("cpu"))
        w_click = float(w[ACTION_TO_IDX["click"]].item())
        w_swipe = float(w[ACTION_TO_IDX["swipe"]].item())
        w_done = float(w[ACTION_TO_IDX["done"]].item())
        self.assertGreater(w_swipe / w_click, 2.5)
        self.assertGreater(w_done / w_click, 2.5)
        self.assertAlmostEqual(float(w[ACTION_TO_IDX["drag"]].item()), 1.0, places=4)

    def test_split_episodes_deterministic_and_live_only_val(self):
        base_eps = [
            {"episode_id": f"RyouToppa/bootstrap_ep{i}", "task": "RyouToppa", "steps": [{"source": "bootstrap_aligned_hist"}]}
            for i in range(6)
        ] + [
            {"episode_id": f"RyouToppa/live_{i:02d}", "task": "RyouToppa", "steps": [{"source": "runtime"}]}
            for i in range(8)
        ]
        tr1, va1 = split_episodes(base_eps, val_ratio=0.25, seed=42, live_only_val=True)
        # All bootstrap episodes stay strictly in train once >=2 live episodes exist
        self.assertTrue(all("bootstrap" not in e["episode_id"] for e in va1))
        self.assertEqual(len([e for e in tr1 if "bootstrap" in e["episode_id"]]), 6)

        # Adding new live episodes never flips existing train/val assignments
        extended = base_eps + [
            {"episode_id": f"RyouToppa/live_new_{i}", "task": "RyouToppa", "steps": [{"source": "runtime"}]}
            for i in range(4)
        ]
        tr2, va2 = split_episodes(extended, val_ratio=0.25, seed=42, live_only_val=True)
        va1_ids = {e["episode_id"] for e in va1}
        tr1_ids = {e["episode_id"] for e in tr1}
        self.assertTrue(va1_ids.issubset({e["episode_id"] for e in va2}))
        self.assertTrue(tr1_ids.issubset({e["episode_id"] for e in tr2}))

    def test_dataset_unchanged_masking_and_chunk_prefix_history(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = np.full((360, 640, 3), 50, dtype=np.uint8)
            fp = root / "f.jpg"
            save_frame_jpeg(img, fp)
            steps = [
                {"task": "KekkaiUtilize", "kind": "click", "x1": 300, "y1": 200, "changed": False, "ts": 1000.0, "frame_path": str(fp), "source": "runtime"},
                {"task": "KekkaiUtilize", "kind": "click", "x1": 310, "y1": 210, "changed": False, "ts": 1001.0, "frame_path": str(fp), "source": "runtime"},
                {"task": "KekkaiUtilize", "kind": "click", "x1": 900, "y1": 500, "changed": True, "ts": 1002.0, "frame_path": str(fp), "source": "runtime"},
                {"task": "KekkaiUtilize", "kind": "done", "x1": 0, "y1": 0, "changed": True, "ts": 1003.0, "frame_path": str(fp), "source": "runtime"},
            ]
            eps = [{"episode_id": "KekkaiUtilize/ep1", "task": "KekkaiUtilize", "steps": steps}]
            ds = E2ESequenceDataset(eps, seq_len=2, augment=False, mask_unchanged_loss=True)
            self.assertEqual(len(ds), 2)
            c0, c1 = ds[0], ds[1]
            # Unchanged spatial clicks get weight 0.0, but feed changed_false=1.0 & same_streak into next step
            self.assertEqual(float(c0["sample_weight"][0].item()), 0.0)
            self.assertEqual(float(c0["sample_weight"][1].item()), 0.0)
            self.assertEqual(float(c0["step_scalars"][1, 5].item()), 1.0)  # changed_false
            self.assertGreater(float(c0["step_scalars"][1, 10].item()), 0.0)  # same_streak = 1/5
            # Second chunk inherits exact causal history across chunk boundary (2 consecutive unchanged clicks)
            self.assertEqual(int(c1["prev_actions"][0].item()), ACTION_TO_IDX["click"])
            self.assertAlmostEqual(float(c1["step_scalars"][0, 0].item()), 310.0 / SCREEN_W, places=3)
            self.assertEqual(float(c1["step_scalars"][0, 5].item()), 1.0)
            self.assertAlmostEqual(float(c1["step_scalars"][0, 10].item()), 2.0 / 5.0, places=3)
            self.assertGreater(float(c1["sample_weight"][0].item()), 0.0)

    def test_recorder_localized_block_change_detection(self):
        from e2e_policy.recorder import frames_changed

        base = np.full((360, 640, 3), 20, dtype=np.uint8)
        self.assertFalse(frames_changed(base, base.copy()))
        # Localized 40x40 highlight (~0.7% of pixels -> global MAE < 1.5, local block MAE >> 6.0)
        hl = base.copy()
        hl[100:140, 200:240] = 240
        self.assertTrue(frames_changed(base, hl))

    def test_runtime_control_check_jitter_rollback_and_external_sync(self):
        from e2e_policy.train import train_e2e_policy

        # 1. execute_pixel_action passes control_check=False & respects forbidden_rects under jitter
        calls = []
        dev_with_cc = types.SimpleNamespace(
            click=lambda x, y, control_name="", control_check=True: calls.append((x, y, control_name, control_check)) or True,
            press_escape=lambda: (_ for _ in ()).throw(RuntimeError("adb glitch")),
        )
        forb = ((318, 200, 340, 230),)
        for _ in range(25):
            ok = execute_pixel_action(
                dev_with_cc,
                PixelAction("click", 315, 210),
                task="KekkaiUtilize",
                jitter_px=5.0,
                forbidden_rects=forb,
            )
            self.assertTrue(ok)
            jx, jy, _, cc = calls[-1]
            self.assertFalse(cc)
            self.assertLessEqual(abs(jx - 315), 5)
            self.assertLessEqual(abs(jy - 210), 5)
            self.assertFalse(318 <= jx <= 340 and 200 <= jy <= 230)
        # press_escape exception returns False cleanly
        self.assertFalse(execute_pixel_action(dev_with_cc, PixelAction("back"), task="KekkaiUtilize"))

        # 2. Hidden state rollback on safety reject / execution fail & DAgger external action sync
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_synthetic_episodes(root / "trajs", task="DraftDuel", n_eps=3, steps_per_ep=6)
            rep = train_e2e_policy(
                tasks=["DraftDuel"],
                trajectory_root=root / "trajs",
                output_dir=root / "models" / "DraftDuel",
                model_key="DraftDuel",
                epochs=1,
                batch_size=2,
                seq_len=6,
                pretrained_backbone=False,
                device_str="cpu",
                registry_path=root / "models" / "registry.json",
                min_val_episodes=1,
                min_val_steps=1,
            )
            ckpt = Path(rep["checkpoint"])
            frame = np.full((360, 640, 3), 30, dtype=np.uint8)

            # High min_conf rejects prediction -> _h and _step_idx remain untouched
            rt_strict = E2EPolicyRuntime(ckpt, "DraftDuel", device_str="cpu", min_conf=1.01)
            _, verdict, _ = rt_strict.predict(frame)
            self.assertFalse(verdict.allowed)
            self.assertIsNone(rt_strict._h)
            self.assertEqual(rt_strict._step_idx, 0)

            # Allowed prediction followed by rollback_last_step restores exact prior state
            rt = E2EPolicyRuntime(ckpt, "DraftDuel", device_str="cpu", min_conf=0.0, min_spatial_conf=0.0)
            _, v_ok, _ = rt.predict(frame)
            self.assertTrue(v_ok.allowed)
            self.assertEqual(rt._step_idx, 1)
            self.assertIsNotNone(rt._h)
            rt.rollback_last_step()
            self.assertEqual(rt._step_idx, 0)
            self.assertIsNone(rt._h)

            # External teacher action sync updates prev_action & same_streak causally
            rt.observe_external_action("click", 400, 300, changed=None)
            self.assertEqual(rt._prev_action_idx, ACTION_TO_IDX["click"])
            self.assertEqual(rt._same_streak, 0)
            rt.observe_external_action("click", 400, 300, changed=False)
            self.assertEqual(rt._same_streak, 1)
            rt.observe_outcome(True)
            self.assertEqual(rt._same_streak, 0)

    def test_warm_start_compatible_num_tasks_and_keep_best(self):
        from e2e_policy import KNOWN_TASKS
        from e2e_policy.model import load_compatible_state_dict
        from e2e_policy.train import train_e2e_policy

        # Verify 36-task checkpoint adapts cleanly to current KNOWN_TASKS (>=42)
        old_m = E2EVisualCfCPolicy(num_tasks=36, pretrained_backbone=False)
        new_m = E2EVisualCfCPolicy(num_tasks=len(KNOWN_TASKS), pretrained_backbone=False)
        load_compatible_state_dict(new_m, old_m.state_dict())
        self.assertTrue(torch.allclose(new_m.task_emb.weight[:36], old_m.task_emb.weight))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_synthetic_episodes(root / "trajs", task="DraftDuel", n_eps=4, steps_per_ep=6)
            multi_dir = root / "models" / "multi"
            spec_dir = root / "models" / "DraftDuel"
            r_multi = train_e2e_policy(
                tasks=None,
                trajectory_root=root / "trajs",
                output_dir=multi_dir,
                model_key="multi",
                epochs=1,
                batch_size=2,
                seq_len=6,
                pretrained_backbone=False,
                device_str="cpu",
                registry_path=root / "models" / "registry.json",
                min_val_episodes=1,
                min_val_steps=1,
            )
            self.assertTrue(r_multi["ok"])
            r_spec = train_e2e_policy(
                tasks=["DraftDuel"],
                trajectory_root=root / "trajs",
                output_dir=spec_dir,
                model_key="DraftDuel",
                epochs=1,
                batch_size=2,
                seq_len=6,
                pretrained_backbone=False,
                device_str="cpu",
                registry_path=root / "models" / "registry.json",
                min_val_episodes=1,
                min_val_steps=1,
                init_from=Path(r_multi["checkpoint"]),
                keep_best_existing=True,
            )
            self.assertTrue(r_spec["ok"])
            self.assertTrue((spec_dir / "candidate.pt").is_file())
            self.assertTrue((spec_dir / "checkpoint.pt").is_file())
            self.assertTrue(bool(r_spec.get("ckpt_id")))

    def test_promotion_gate_blocks_loose_40px_and_low_overall_shadow_hit60(self):
        # Regression for 2026-12-13 KekkaiUtilize ec5e7917: coord_hit_40px=0.8185 and overall
        # shadow hit60=0.8432 slipped through because only changed_true_hit60 (0.8503) was checked.
        vm_loose = {
            "episodes": 20, "live_episodes": 20, "steps": 562, "spatial_steps": 551,
            "action_acc": 0.989, "coord_hit_40px": 0.8185, "coord_hit_60px": 0.8911,
        }
        sh_borderline = {"spatial_steps": 389, "hit60": 0.8432, "changed_true_hit60": 0.8503}
        ok, reasons = check_promotion_gate(vm_loose, require_live_shadow=True, shadow_metrics=sh_borderline)
        self.assertFalse(ok)
        self.assertTrue(any("coord_hit_40px" in r for r in reasons), reasons)
        self.assertTrue(any("live_shadow_overall_hit60" in r for r in reasons), reasons)

        vm_tight = dict(vm_loose, coord_hit_40px=0.86)
        sh_good = {"spatial_steps": 389, "hit60": 0.87, "changed_true_hit60": 0.88}
        ok2, reasons2 = check_promotion_gate(vm_tight, require_live_shadow=True, shadow_metrics=sh_good)
        self.assertTrue(ok2, reasons2)

    def test_resolve_e2e_checkpoint_respects_demoted_tasks_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prom_pt = root / "KekkaiUtilize" / "promoted.pt"
            prom_pt.parent.mkdir(parents=True, exist_ok=True)
            prom_pt.write_bytes(b"fake")
            reg_path = root / "registry.json"
            reg_path.write_text(json.dumps({
                "promoted_by_task": {"KekkaiUtilize": str(prom_pt)},
                "models": {"KekkaiUtilize": {"ckpt_id": "ec5e7917"}},
            }), encoding="utf-8")

            # Without demoted sidecar -> resolves promoted checkpoint
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": ""}, clear=False):
                ckpt, mode = resolve_e2e_checkpoint("KekkaiUtilize", registry_path=reg_path, model_root=root)
            self.assertEqual(ckpt, prom_pt)
            self.assertEqual(mode, "promoted_registry")

            # With demoted sidecar blocking ckpt_id -> fails closed back to shadow mode
            (root / "demoted_tasks.json").write_text(json.dumps({
                "KekkaiUtilize": {"block_all": False, "ckpt_ids": ["ec5e7917"]}
            }), encoding="utf-8")
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": ""}, clear=False):
                ckpt2, mode2 = resolve_e2e_checkpoint("KekkaiUtilize", registry_path=reg_path, model_root=root)
            self.assertIsNone(ckpt2)
            self.assertEqual(mode2, "demoted_ckpt")

            # With block_all=True -> fails closed even for a new ckpt_id
            (root / "demoted_tasks.json").write_text(json.dumps({
                "KekkaiUtilize": {"block_all": True, "ckpt_ids": ["ec5e7917"]}
            }), encoding="utf-8")
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": ""}, clear=False):
                ckpt3, mode3 = resolve_e2e_checkpoint("KekkaiUtilize", registry_path=reg_path, model_root=root)
            self.assertIsNone(ckpt3)
            self.assertEqual(mode3, "demoted_live_failure")

    def test_resolve_e2e_checkpoint_supports_relative_and_cross_machine_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt = root / "AreaBoss" / "checkpoint.pt"
            pt.parent.mkdir(parents=True, exist_ok=True)
            pt.write_bytes(b"portable-ckpt")
            reg_path = root / "registry.json"

            # 1. Relative path inside registry.json
            reg_path.write_text(json.dumps({
                "promoted_by_task": {"AreaBoss": "AreaBoss/checkpoint.pt"},
                "models": {"AreaBoss": {"ckpt_id": "abc12345"}},
            }), encoding="utf-8")
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": ""}, clear=False):
                ckpt, mode = resolve_e2e_checkpoint("AreaBoss", registry_path=reg_path, model_root=root)
            self.assertEqual(ckpt, pt)
            self.assertEqual(mode, "promoted_registry")

            # 2. Cross-machine Windows absolute path from another PC
            reg_path.write_text(json.dumps({
                "promoted_by_task": {"AreaBoss": r"Z:\other_pc\tomoe-ai\models\e2e_policy\AreaBoss\checkpoint.pt"},
                "models": {"AreaBoss": {"ckpt_id": "abc12345"}},
            }), encoding="utf-8")
            with patch.dict("os.environ", {"TOMOE_E2E_PRIMARY_TASKS": ""}, clear=False):
                ckpt2, mode2 = resolve_e2e_checkpoint("AreaBoss", registry_path=reg_path, model_root=root)
            self.assertEqual(ckpt2, pt)
            self.assertEqual(mode2, "promoted_registry")


if __name__ == "__main__":
    unittest.main()
