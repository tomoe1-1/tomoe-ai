"""三级混合执行路由离线回归测试 —— 不依赖网络/OAS/实机。"""
import json
import tempfile
import unittest
from pathlib import Path

try:
    from server import discrete_action_schema as schema
    from server import hybrid_router as router
    from server import learning_archive as archive
    from server import llm_provider_chain as chain
except ImportError:  # cwd == server/
    import discrete_action_schema as schema
    import hybrid_router as router
    import learning_archive as archive
    import llm_provider_chain as chain

C1 = "click:PAGE_MAIN_GOTO_EXPLORATION"
C2 = "click:UI_UI_BACK_YELLOW"


def legal_fn(state, task=None, vocab=None):
    return [C1, C2]


class DiscreteActionTests(unittest.TestCase):
    def test_select_and_reject(self):
        self.assertEqual(schema.validate('{"selected":"%s"}' % C1, [C1, C2]), C1)
        self.assertEqual(schema.validate('```json\n{"selected":"%s"}\n```' % C2, [C1, C2]), C2)
        for bad in ('{"selected":null}', '{"selected":"click:UNKNOWN"}',
                    '{"x":1,"y":2,"selected":"%s"}' % C1, "看不懂", ""):
            self.assertIsNone(schema.validate(bad, [C1, C2]))

    def test_prompt_never_exposes_coordinates(self):
        msgs = schema.build_messages([C1, C2], page="page_main", task="回庭院")
        self.assertIn("坐标", msgs[0]["content"])
        self.assertNotIn("x/y", msgs[1]["content"])
        self.assertIn(C1, msgs[1]["content"])


class RouterTests(unittest.TestCase):
    def test_tier1_local(self):
        d = router.route({"page": "page_main"}, task="RyouToppa",
                         local_prediction=C1, local_confidence=0.95,
                         local_learned=True, legal_fn=legal_fn)
        self.assertEqual(d.tier, router.TIER_LOCAL)
        self.assertEqual(d.action, C1)
        self.assertFalse(d.to_dict()["execution_dispatched"])

    def test_tier1_requires_learned_and_confident(self):
        d = router.route({"page": "page_main"}, task="RyouToppa",
                         local_prediction=C1, local_confidence=0.95,
                         local_learned=False, legal_fn=legal_fn)
        self.assertEqual(d.tier, router.TIER_STOP)
        d = router.route({"page": "page_main"}, task="RyouToppa",
                         local_prediction=C1, local_confidence=0.5,
                         local_learned=True, legal_fn=legal_fn)
        self.assertEqual(d.tier, router.TIER_STOP)

    def test_tier2_llm_candidates_only(self):
        llm = lambda messages: ('{"selected":"%s"}' % C2, {"used_model": "free-1"})
        d = router.route({"page": "page_main"}, task="RyouToppa",
                         llm=llm, legal_fn=legal_fn)
        self.assertEqual(d.tier, router.TIER_LLM)
        self.assertEqual(d.action, C2)
        self.assertEqual(d.used_model, "free-1")

    def test_tier3_on_abstain_and_bad_selection(self):
        for reply in ('{"selected":null}', '{"selected":"click:OUT"}', '乱写'):
            llm = lambda messages, r=reply: (r, {})
            d = router.route({"page": "page_main"}, llm=llm, legal_fn=legal_fn)
            self.assertEqual(d.tier, router.TIER_STOP)
            self.assertIsNone(d.action)

    def test_tier3_no_candidate(self):
        d = router.route({"page": "page_unknown"},
                         llm=lambda m: ('{"selected":"%s"}' % C1, {}),
                         legal_fn=lambda s, **k: [])
        self.assertEqual(d.tier, router.TIER_STOP)
        self.assertEqual(d.reason, "no_safe_visible_candidate")

    def test_tier3_llm_error(self):
        def boom(messages):
            raise RuntimeError("all providers quota exceeded")
        d = router.route({"page": "page_main"}, llm=boom, legal_fn=legal_fn)
        self.assertEqual(d.tier, router.TIER_STOP)
        self.assertIn("llm_error", d.reason)

    def test_deny_filtered_from_candidates(self):
        def legal(s, **k):
            return [C1, "click:I_S_BUY_UP", "click:RES_SUMMON"]
        d = router.route({"page": "page_main"}, legal_fn=legal)
        self.assertNotIn("click:I_S_BUY_UP", d.candidates)
        self.assertEqual(len(d.audit), 2)


class ProviderChainTests(unittest.TestCase):
    def test_rotate_on_quota(self):
        p1 = chain.Provider("kilo", "https://x", ["m1", "m2"])
        p2 = chain.Provider("ofm", "http://127.0.0.1:18900/v1", ["m3"])
        calls = []

        def send(provider, model, messages, max_tokens, temperature):
            calls.append(f"{provider.name}/{model}")
            if model == "m1":
                raise RuntimeError("429 quota exceeded")
            return '{"selected":"%s"}' % C1

        reply, meta = chain.ProviderChain([p1, p2], send=send).call([{"role": "user", "content": "x"}])
        self.assertEqual(calls, ["kilo/m1", "kilo/m2"])
        self.assertEqual(meta["used_model"], "kilo/m2")

    def test_all_providers_exhausted(self):
        p = chain.Provider("kilo", "https://x", ["m1"])
        def fail(*args):
            raise RuntimeError("503 unavailable")
        with self.assertRaises(RuntimeError):
            chain.ProviderChain([p], send=fail).call([{"role": "user", "content": "x"}])

    def test_no_proxy_opener_bypasses_env_proxy(self):
        import os
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/" % srv.server_port
        old = os.environ.get("HTTP_PROXY")
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"  # 无效代理，走它必失败
        try:
            with chain.NO_PROXY_OPENER.open(url, timeout=3) as resp:
                self.assertEqual(resp.read(), b"ok")
        finally:
            srv.shutdown()
            if old is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old

    def test_default_chain_from_config(self):
        c = chain.build_default_chain()
        self.assertIn(c.providers[0].name, ("openai", "kilo", "ofm"))
        self.assertGreater(len(c.providers[0].models), 1)


class ArchiveTests(unittest.TestCase):
    def test_success_archived_failed_rejected(self):
        success = {"outcome": "success", "target": C1,
                   "tap": {"x": 320, "y": 480}, "ts": "2026-11-24 10:00:00.123"}
        failed = dict(success, outcome="failed", target="click:I_S_BUY_UP")
        no_tap = dict(success, tap={})
        with tempfile.TemporaryDirectory() as td:
            result = archive.archive_steps([success, failed, no_tap],
                                           out_dir=td, snapshot_id="snap-test")
            self.assertEqual(result["archived_count"], 1)
            self.assertEqual(result["rejected_count"], 2)
            self.assertEqual(result["rejected"][0]["reason"], "failed_or_unverified_not_recorded")
            self.assertEqual(result["rejected"][1]["reason"], "no_local_template_coordinate")

            from trace.parse import CLICK_RE, LINE_RE
            log = Path(td) / "snap-test" / "logs" / "2026-11-24_tomoe2.txt"
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue(CLICK_RE.match(LINE_RE.match(lines[0]).group("msg")))
            manifest = json.loads((Path(td) / "snap-test" / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["content_sha256"])

    def test_model_cannot_supply_coordinate(self):
        step = {"outcome": "success", "target": C1, "x": 999, "y": 999}
        with tempfile.TemporaryDirectory() as td:
            r = archive.archive_step(step, out_dir=td, snapshot_id="snap-test")
            self.assertFalse(r["archived"])
            self.assertEqual(r["reason"], "no_local_template_coordinate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
