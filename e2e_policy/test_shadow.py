"""Live shadow evaluation: real checkpoint + real recorded frame, never executes."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from e2e_policy import MODEL_ROOT, TRAJECTORY_ROOT
from e2e_policy.recorder import TrajectoryRecorder
from e2e_policy.shadow import (
    ShadowEvaluator,
    aggregate_shadow,
    aggregate_shadow_for_gate,
    resolve_shadow_checkpoint,
)


def _real_frame() -> np.ndarray:
    for jpg in sorted(TRAJECTORY_ROOT.glob("KekkaiUtilize/*/frames/step_0000.jpg")):
        bgr = cv2.imread(str(jpg))
        if bgr is not None:
            return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (1280, 720))
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@unittest.skipUnless((MODEL_ROOT / "multi" / "checkpoint.pt").is_file(), "no trained multi checkpoint")
class ShadowEvaluatorTests(unittest.TestCase):
    def test_resolve_prefers_task_specialist_then_multi(self):
        self.assertEqual(resolve_shadow_checkpoint("KekkaiUtilize").parent.name, "KekkaiUtilize")
        self.assertEqual(resolve_shadow_checkpoint("Pets").parent.name, "multi")

    def test_recorder_writes_shadow_fields_and_summary(self):
        frame = _real_frame()
        ckpt = resolve_shadow_checkpoint("KekkaiUtilize")
        with tempfile.TemporaryDirectory() as td:
            rec = TrajectoryRecorder(task="KekkaiUtilize", config="test", root=Path(td))
            rec.shadow = ShadowEvaluator(ckpt, "KekkaiUtilize", device_str="cpu", background=False)
            self.assertTrue(rec.shadow.ready, rec.shadow.summary())
            rec.begin_action("click", frame, x1=1083, y1=669, control_name="KU_GUILD_REALM")
            rec.finish_action(frame, changed=True)
            rec.begin_action("click", frame, x1=950, y1=269, control_name="REALM_CARD_EXP")
            rec.close(reason="hung", completed=True, last_image=frame)

            steps = [json.loads(l) for l in rec.steps_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(steps), 2)
            for s in steps:
                self.assertIn(s["shadow_kind"], ("click", "drag", "swipe", "back", "wait", "done"))
                self.assertIn("shadow_err_px", s)
                self.assertIsInstance(s["shadow_hit60"], bool)
                # executed coordinates stay the engine's, never the shadow's
                self.assertIn((s["x1"], s["y1"]), ((1083, 669), (950, 269)))

            meta = json.loads(rec.meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["shadow"]["steps"], 2)
            self.assertEqual(meta["shadow"]["spatial_steps"], 2)

            agg = aggregate_shadow(root=Path(td), since_hours=1.0)
            self.assertEqual(agg["overall"]["steps"], 2)
            self.assertIn("KekkaiUtilize", agg["tasks"])
            self.assertIn("shadow_ckpt_id", steps[0])
            self.assertTrue(bool(steps[0]["shadow_ckpt_id"]))
            self.assertIn("changed_true_hit60", agg["overall"])
            self.assertIn("high_conf_hit60", agg["overall"])

    def test_shadow_defaults_to_cpu_and_unhealthy_specialist_falls_back_to_multi(self):
        ckpt = resolve_shadow_checkpoint("KekkaiUtilize")
        ev = ShadowEvaluator(ckpt, "KekkaiUtilize", background=False)
        self.assertEqual(ev.summary()["device"], "cpu")
        self.assertTrue(bool(ev.ckpt_id))

        with tempfile.TemporaryDirectory() as td:
            mroot = Path(td)
            (mroot / "multi").mkdir(parents=True)
            (mroot / "AreaBoss").mkdir(parents=True)
            (mroot / "multi" / "checkpoint.pt").write_bytes(b"multi")
            (mroot / "AreaBoss" / "checkpoint.pt").write_bytes(b"bad")
            (mroot / "registry.json").write_text(
                json.dumps({
                    "models": {
                        "AreaBoss": {
                            "promoted": False,
                            "val_metrics": {"episodes": 1, "coord_hit_60px": 0.0},
                        }
                    }
                }),
                encoding="utf-8",
            )
            resolved = resolve_shadow_checkpoint("AreaBoss", model_root=mroot)
            self.assertEqual(resolved, mroot / "multi" / "checkpoint.pt")

    def test_not_ready_evaluator_is_noop_but_syncs_causal_streak(self):
        ev = ShadowEvaluator(Path("does/not/exist.pt"), "Pets", background=False)
        self.assertFalse(ev.ready)
        self.assertIsNone(ev.evaluate(_real_frame(), kind="click", x1=100, y1=100, x2=100, y2=100, dt_s=1.0, last_changed=None))
        self.assertEqual(ev._step_idx, 1)
        self.assertEqual(ev._same_streak, 0)
        # Step 1 enters with last_changed=False for previous click -> streak increments to 1 even if step 1 is 'done'
        self.assertIsNone(ev.evaluate(_real_frame(), kind="done", x1=0, y1=0, x2=0, y2=0, dt_s=1.0, last_changed=False))
        self.assertEqual(ev._step_idx, 2)
        self.assertEqual(ev._same_streak, 1)
        self.assertIn("error", ev.summary())


class ShadowGateAggregationTests(unittest.TestCase):
    @staticmethod
    def _write_steps(root: Path, task: str, run_id: str, rows: list[dict]) -> None:
        ep_dir = root / task / run_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "steps.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _step_row(task: str, ts: float, model: str, ckpt_id: str, hit: bool) -> dict:
        return {
            "task": task,
            "ts": ts,
            "kind": "click",
            "changed": True,
            "shadow_model": model,
            "shadow_ckpt_id": ckpt_id,
            "shadow_kind": "click",
            "shadow_kind_match": True,
            "shadow_conf": 0.9,
            "shadow_err_px": 15.0 if hit else 180.0,
            "shadow_hit60": hit,
        }

    def test_gate_prefers_current_ckpt_ignores_stale_72h_drag(self):
        import time

        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 48h ago weak old ckpt: 40 steps @ 25% hit
            old_rows = [self._step_row("KekkaiUtilize", now - 48 * 3600, "KekkaiUtilize", "old11111", i < 10) for i in range(40)]
            # 1h ago current ckpt: 12 steps @ 100% hit (meets min_shadow_steps=10)
            new_rows = [self._step_row("KekkaiUtilize", now - 3600, "KekkaiUtilize", "new22222", True) for _ in range(12)]
            self._write_steps(root, "KekkaiUtilize", "ep_old", old_rows)
            self._write_steps(root, "KekkaiUtilize", "ep_new", new_rows)

            agg = aggregate_shadow_for_gate(
                root=root,
                ckpt_id_by_model={"KekkaiUtilize": "new22222"},
                min_shadow_steps=10,
            )
            ku = agg["tasks"]["KekkaiUtilize"]
            self.assertEqual(ku["shadow_scope"], "current_ckpt")
            self.assertEqual(ku["spatial_steps"], 12)
            self.assertEqual(ku["changed_true_hit60"], 1.0)

    def test_gate_falls_back_to_24h_when_new_ckpt_has_few_steps(self):
        import time

        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 50h ago very bad ckpt (should be excluded by 24h fallback)
            stale_rows = [self._step_row("WantedQuests", now - 50 * 3600, "WantedQuests", "stale000", False) for _ in range(30)]
            # 4h ago prior ckpt within 24h: 10 steps @ 90%
            prev24_rows = [self._step_row("WantedQuests", now - 4 * 3600, "WantedQuests", "prev1111", i < 9) for i in range(10)]
            # 10m ago brand-new ckpt: only 3 steps @ 100%
            cur_rows = [self._step_row("WantedQuests", now - 600, "WantedQuests", "curr2222", True) for _ in range(3)]
            self._write_steps(root, "WantedQuests", "ep_stale", stale_rows)
            self._write_steps(root, "WantedQuests", "ep_prev24", prev24_rows)
            self._write_steps(root, "WantedQuests", "ep_curr", cur_rows)

            agg = aggregate_shadow_for_gate(
                root=root,
                ckpt_id_by_model={"WantedQuests": "curr2222"},
                min_shadow_steps=10,
                regression_guard_steps=5,
            )
            wq = agg["tasks"]["WantedQuests"]
            self.assertEqual(wq["shadow_scope"], "recent_24h")
            self.assertEqual(wq["spatial_steps"], 13)
            self.assertGreaterEqual(wq["changed_true_hit60"], 0.9)
            self.assertEqual(wq["current_ckpt_spatial_steps"], 3)

    def test_gate_regression_guard_blocks_degraded_new_ckpt(self):
        import time

        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 5h ago older ckpt: 20 steps @ 95%
            prev24 = [self._step_row("RyouToppa", now - 5 * 3600, "RyouToppa", "good1111", i < 19) for i in range(20)]
            # 20m ago degraded new ckpt: 6 steps @ 50% (>= regression_guard_steps=5, < min_shadow_steps=15)
            bad_cur = [self._step_row("RyouToppa", now - 1200, "RyouToppa", "bad22222", i < 3) for i in range(6)]
            self._write_steps(root, "RyouToppa", "ep_prev", prev24)
            self._write_steps(root, "RyouToppa", "ep_bad", bad_cur)

            agg = aggregate_shadow_for_gate(
                root=root,
                ckpt_id_by_model={"RyouToppa": "bad22222"},
                min_shadow_steps=15,
                regression_guard_steps=5,
            )
            rt = agg["tasks"]["RyouToppa"]
            self.assertEqual(rt["shadow_scope"], "current_ckpt_guard")
            self.assertEqual(rt["spatial_steps"], 6)
            self.assertAlmostEqual(rt["changed_true_hit60"], 0.5, places=3)

    def test_gate_multi_isolated_from_specialist_steps(self):
        import time

        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec_rows = [self._step_row("RyouToppa", now - 1800, "RyouToppa", "spec1111", True) for _ in range(20)]
            multi_rows = [self._step_row("Pets", now - 1800, "multi", "mult2222", i < 6) for i in range(12)]
            self._write_steps(root, "RyouToppa", "ep_spec", spec_rows)
            self._write_steps(root, "Pets", "ep_multi", multi_rows)

            agg = aggregate_shadow_for_gate(
                root=root,
                ckpt_id_by_model={"RyouToppa": "spec1111", "multi": "mult2222"},
                min_shadow_steps=10,
            )
            self.assertEqual(agg["multi"]["shadow_scope"], "current_ckpt")
            self.assertEqual(agg["multi"]["spatial_steps"], 12)
            self.assertAlmostEqual(agg["multi"]["changed_true_hit60"], 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
