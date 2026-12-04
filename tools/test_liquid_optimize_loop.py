"""Unit tests for the continuous shadow-only Liquid CfC optimization loop."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import liquid_optimize_loop as opt


class OptimizeLoopTests(unittest.TestCase):
    def test_validation_selective_score_penalizes_small_val_oversharpening(self):
        # Identical val NLL/ECE/prec/cov, but T=0.81 on n_val=80 must score worse than T=0.90
        sharp = opt.validation_selective_score(
            val_nll_cal=0.105, val_ece=0.045, val_prec=0.98, val_cov=0.90, val_n=80, temperature=0.81,
        )
        safe = opt.validation_selective_score(
            val_nll_cal=0.122, val_ece=0.038, val_prec=1.0, val_cov=0.90, val_n=80, temperature=0.90,
        )
        self.assertLess(safe, sharp)

    def test_validation_selective_score_prefers_high_precision_and_calibration(self):
        good = opt.validation_selective_score(
            val_nll_cal=0.30, val_ece=0.04, val_prec=0.98, val_cov=0.75, val_n=120, temperature=0.95,
        )
        sloppy = opt.validation_selective_score(
            val_nll_cal=0.29, val_ece=0.14, val_prec=0.84, val_cov=0.75, val_n=120, temperature=0.95,
        )
        self.assertLess(good, sloppy)

    def test_all_profiles_are_valid_shadow_only_configs(self):
        for name, prof in opt.PROFILE_CATALOG.items():
            self.assertIn(prof["arch"], ("v1", "v2", "v3"), name)
            self.assertIn(prof["cfc_mode"], ("default", "no_gate", "pure"), name)
            self.assertGreater(prof["hidden"], 0)
            self.assertGreaterEqual(prof["ema_decay"], 0.0)
            self.assertLess(prof["ema_decay"], 1.0)

    def test_eval_result_val_score_uses_cache_without_reloading_checkpoint(self):
        fake_res = {
            "models": {
                "cfc": {
                    "reload_verified": True,
                    "temperature": 0.95,
                    "weights_sha256": "deadbeef",
                    "metrics": {
                        "val": {
                            "n": 80,
                            "top1": 0.92,
                            "precision_at_conf": 0.97,
                            "coverage_at_conf": 0.85,
                            "ece": 0.04,
                        }
                    },
                }
            }
        }
        cache = {"fake-run:deadbeef": 0.18}
        scored = opt._eval_result_val_score(
            fake_res, Path("experiments/fake-run"), Path("datasets/nonexistent"), "AreaBoss", val_nll_cache=cache
        )
        self.assertIsNotNone(scored)
        vscore, vinfo = scored
        self.assertAlmostEqual(vinfo["val_nll_calibrated"], 0.18, places=5)
        self.assertAlmostEqual(vscore, opt.validation_selective_score(
            val_nll_cal=0.18, val_ece=0.04, val_prec=0.97, val_cov=0.85, val_n=80, temperature=0.95
        ), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
