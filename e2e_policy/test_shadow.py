"""Live shadow evaluation: real checkpoint + real recorded frame, never executes."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from e2e_policy import MODEL_ROOT, TRAJECTORY_ROOT
from e2e_policy.recorder import TrajectoryRecorder
from e2e_policy.shadow import ShadowEvaluator, aggregate_shadow, resolve_shadow_checkpoint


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


if __name__ == "__main__":
    unittest.main()
