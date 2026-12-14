"""Regression tests for zero-source Windows release portability on other PCs."""
from __future__ import annotations

from enum import Enum
import json
from pathlib import Path
import py_compile
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from server import contribution_sync as cs
from server import emulator_manager as em
from server import operation_skills as ops
from tools.build_deploy_package import _copy_tree_filtered
from trace.live import LiveRunner


class TestReleasePortability(unittest.TestCase):
    def test_copy_tree_filtered_keeps_nested_module_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            (src / "config").mkdir(parents=True)
            (src / "config" / "secret.json").write_text("{}", encoding="utf-8")
            (src / "log").mkdir(parents=True)
            (src / "log" / "dev.txt").write_text("log", encoding="utf-8")
            (src / "module" / "config" / "argument").mkdir(parents=True)
            (src / "module" / "config" / "config.py").write_text("X = 1\n", encoding="utf-8")
            (src / "module" / "config" / "argument" / "args.json").write_text("{}", encoding="utf-8")

            _copy_tree_filtered(
                src,
                dst,
                skip_dirs={"__pycache__", ".git"},
                skip_top_dirs={"log", "config"},
            )
            self.assertFalse((dst / "config").exists())
            self.assertFalse((dst / "log").exists())
            self.assertTrue((dst / "module" / "config" / "config.py").is_file())
            self.assertTrue((dst / "module" / "config" / "argument" / "args.json").is_file())

    def test_live_runner_loads_sourceless_pyc_task(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            oas = Path(td) / "oas"
            tdir = oas / "tasks" / "MockTask"
            tdir.mkdir(parents=True)
            py_src = tdir / "script_task.py"
            py_src.write_text(
                "class ScriptTask:\n"
                "    def __init__(self, config, device):\n"
                "        self.config = config\n"
                "        self.device = device\n",
                encoding="utf-8",
            )
            pyc_dst = tdir / "script_task.pyc"
            py_compile.compile(str(py_src), cfile=str(pyc_dst), dfile="<oas>", doraise=True, optimize=2)
            py_src.unlink()

            lr = LiveRunner("MockTask", oas, "tomoe1")
            mod = lr._load_task_module()
            inst = mod.ScriptTask("cfg", "dev")
            self.assertEqual((inst.config, inst.device), ("cfg", "dev"))

    def test_oas_load_module_falls_back_to_pyc(self) -> None:
        oas_root = str(WORKSPACE / "oas_embedded")
        added_path = oas_root not in sys.path
        before_mods = set(sys.modules)
        if added_path:
            sys.path.append(oas_root)
        try:
            from module.base.utils.utils import load_module

            with tempfile.TemporaryDirectory() as td:
                py_src = Path(td) / "demo_task.py"
                py_src.write_text("VALUE = 123\n", encoding="utf-8")
                pyc_dst = py_src.with_suffix(".pyc")
                py_compile.compile(str(py_src), cfile=str(pyc_dst), dfile="<oas>", doraise=True, optimize=2)
                py_src.unlink()

                mod = load_module("test_demo_pyc_mod", str(py_src))
                self.assertEqual(mod.VALUE, 123)
        finally:
            for k in list(sys.modules):
                if k not in before_mods and (k == "module" or k.startswith(("module.", "test_demo_pyc_mod"))):
                    sys.modules.pop(k, None)
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)

    def test_ensure_oas_config_updates_existing_stale_serial_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td) / "config"
            cfg_dir.mkdir()
            mumu_dir = Path(td) / "MuMu" / "nx_main"
            mumu_dir.mkdir(parents=True)
            mgr = mumu_dir / "MuMuManager.exe"
            nx_main = mumu_dir / "MuMuNxMain.exe"
            mgr.write_text("", encoding="utf-8")
            nx_main.write_text("", encoding="utf-8")

            tomoe1 = cfg_dir / "tomoe1.json"
            tomoe1.write_text(
                json.dumps({
                    "config_name": "tomoe1",
                    "script": {
                        "device": {
                            "serial": "127.0.0.1:16384",
                            "handle": "12345",
                            "emulatorinfo_name": "MuMuPlayer-15.0-0",
                            "emulatorinfo_path": "",
                        }
                    },
                }),
                encoding="utf-8",
            )
            with patch.object(em, "OAS_CONFIG_DIR", cfg_dir):
                out = em.ensure_oas_config("tomoe1", "127.0.0.1:16480", vm_index="0", mumu_manager=mgr)
            self.assertEqual(out, tomoe1)
            updated = json.loads(tomoe1.read_text(encoding="utf-8"))
            dev = updated["script"]["device"]
            self.assertEqual(dev["serial"], "127.0.0.1:16480")
            self.assertEqual(dev["handle"], "")
            self.assertEqual(dev["emulatorinfo_path"], str(nx_main).replace("\\", "/"))

    def test_contribution_sync_protects_user_oas_configs_allows_module_config(self) -> None:
        self.assertTrue(cs._is_protected_rel("engine/oas_embedded/config/tomoe1.json"))
        self.assertTrue(cs._is_protected_rel("oas_embedded/config/custom_user.json"))
        self.assertTrue(cs._is_protected_rel("engine/data/profiles.json"))
        self.assertFalse(cs._is_protected_rel("engine/oas_embedded/config/template.json"))
        self.assertFalse(cs._is_protected_rel("engine/oas_embedded/module/config/config.pyc"))
        self.assertFalse(cs._is_protected_rel("engine/oas_embedded/module/config/argument/args.json"))

    def test_screenshot_nemu_ipc_falls_back_to_adb_on_str_enum(self) -> None:
        oas_root = str(WORKSPACE / "oas_embedded")
        added_path = oas_root not in sys.path
        before_mods = set(sys.modules)
        if added_path:
            sys.path.append(oas_root)
        try:
            from module.device.screenshot import Screenshot
            from module.exception import RequestHumanTakeover

            class FakeScreenshotMethod(str, Enum):
                NEMU_IPC = "nemu_ipc"

            class DummyShot(Screenshot):
                def __init__(self):
                    self._screenshot_interval = types.SimpleNamespace(wait=lambda: None, reset=lambda: None)
                    self.config = types.SimpleNamespace(
                        config_name="tomoe1",
                        script=types.SimpleNamespace(
                            device=types.SimpleNamespace(screenshot_method=FakeScreenshotMethod.NEMU_IPC),
                            error=types.SimpleNamespace(save_error=False),
                        ),
                    )
                    self.adb_calls = 0

                def screenshot_nemu_ipc(self):
                    raise RequestHumanTakeover("nemu_ipc missing")

                def screenshot_adb(self):
                    self.adb_calls += 1
                    return "ADB_FRAME"

                def check_screen_size(self):
                    return True

                def check_screen_black(self):
                    return True

            dummy = DummyShot()
            fake_client = types.SimpleNamespace(register_frame=lambda img, cfg: {"frame_id": "f1"})
            with patch("module.device.screenshot.get_image_client", return_value=fake_client):
                img1 = dummy.screenshot()
                img2 = dummy.screenshot()
            self.assertEqual(img1, "ADB_FRAME")
            self.assertEqual(img2, "ADB_FRAME")
            self.assertEqual(dummy.adb_calls, 2)
            self.assertTrue(dummy._nemu_ipc_fallback_adb)
        finally:
            for k in list(sys.modules):
                if k not in before_mods and (k == "module" or k.startswith("module.")):
                    sys.modules.pop(k, None)
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)

    def test_sourceless_pyc_page_key_and_category_inference(self) -> None:
        import importlib.util

        oas_root = str(WORKSPACE / "oas_embedded")
        added_path = oas_root not in sys.path
        before_mods = set(sys.modules)
        if added_path:
            sys.path.append(oas_root)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                py_src = td_path / "page.py"
                py_src.write_text(
                    "from tasks.GameUi.common import infer_page_key_and_name, infer_category\n"
                    "class _DummyPage:\n"
                    "    def __init__(self, flag=None, *, category=None):\n"
                    "        self.key, self.name = infer_page_key_and_name()\n"
                    "        self.category = category or infer_category()\n"
                    "page_demo_home = _DummyPage(1)\n"
                    "page_demo_kw = _DummyPage(1, category=None)\n",
                    encoding="utf-8",
                )
                pyc = td_path / "page.pyc"
                py_compile.compile(str(py_src), cfile=str(pyc), dfile="<oas>", doraise=True, optimize=2)
                py_src.unlink()

                spec = importlib.util.spec_from_file_location("tasks.DemoTask.page", str(pyc))
                mod = importlib.util.module_from_spec(spec)
                sys.modules["tasks.DemoTask.page"] = mod
                spec.loader.exec_module(mod)
                self.assertEqual(mod.page_demo_home.key, "page_demo_home")
                self.assertEqual(mod.page_demo_home.name, "page_demo_home")
                self.assertEqual(mod.page_demo_home.category, "demo_task")
                self.assertEqual(mod.page_demo_kw.key, "page_demo_kw")
                self.assertEqual(mod.page_demo_kw.category, "demo_task")
        finally:
            for k in list(sys.modules):
                if k not in before_mods and (k == "tasks" or k.startswith("tasks.")):
                    sys.modules.pop(k, None)
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)

    def test_operation_skills_catalog_works_without_py_files(self) -> None:
        from server.oas_knowledge import export_knowledge_bundle

        bundle = export_knowledge_bundle(WORKSPACE / "oas_embedded")
        with tempfile.TemporaryDirectory() as td:
            oas = Path(td) / "oas_sourceless"
            # Copy only the 4 PNG assets referenced by catalog()
            for mod in ("GameUi", "GlobalGame"):
                for aid, meta in (bundle["task_assets"].get(mod) or {}).items():
                    if aid in ("I_MAIN_GOTO_EXPLORATION", "I_CHECK_EXPLORATION", "I_MAIN_GOTO_TOWN", "I_UI_BACK_YELLOW"):
                        src_img = WORKSPACE / "oas_embedded" / meta["file"]
                        dst_img = oas / meta["file"]
                        dst_img.parent.mkdir(parents=True, exist_ok=True)
                        dst_img.write_bytes(src_img.read_bytes())
            with patch("server.oas_knowledge._load_prebaked_bundle", return_value=bundle):
                cat = ops.catalog(oas)
            self.assertEqual(len(cat["edges"]), 2)
            self.assertEqual(len(cat["assets"]), 4)

    def test_adbutils_v2_without_private_stream_connection_imports_cleanly(self) -> None:
        import importlib
        oas_root = str(WORKSPACE / "oas_embedded")
        added_path = oas_root not in sys.path
        if added_path:
            sys.path.append(oas_root)
        fake_adbutils = types.ModuleType("adbutils")

        class FakeAdbConnection:
            def __init__(self, conn):
                self.conn = conn

        fake_adbutils.AdbConnection = FakeAdbConnection
        fake_adbutils.AdbDevice = object
        fake_adbutils.AdbClient = object
        fake_adbutils.AdbTimeout = TimeoutError
        fake_adbutils.AdbError = RuntimeError
        fake_adbutils.Network = types.SimpleNamespace()

        orig_adbutils = sys.modules.get("adbutils")
        orig_utils = sys.modules.pop("module.device.method.utils", None)
        try:
            sys.modules["adbutils"] = fake_adbutils
            mod = importlib.import_module("module.device.method.utils")
            self.assertIs(mod._AdbConnBase, FakeAdbConnection)

            class FakeSock:
                def __init__(self):
                    self.timeouts = []
                    self.chunks = [b"hello", b""]

                def settimeout(self, t):
                    self.timeouts.append(t)

                def recv(self, n):
                    return self.chunks.pop(0)

            got = mod.recv_all(FakeAdbConnection(FakeSock()))
            self.assertEqual(got, b"hello")

            # Verify adb_client_connect supports both adbutils 2.x make_connection() and 0.11.x _connect()
            c_v2 = types.SimpleNamespace(make_connection=lambda: "v2-conn")
            c_v0 = types.SimpleNamespace(_connect=lambda: "v0-conn")
            self.assertEqual(mod.adb_client_connect(c_v2), "v2-conn")
            self.assertEqual(mod.adb_client_connect(c_v0), "v0-conn")
        finally:
            sys.modules.pop("module.device.method.utils", None)
            if orig_utils is not None:
                sys.modules["module.device.method.utils"] = orig_utils
            if orig_adbutils is not None:
                sys.modules["adbutils"] = orig_adbutils
            else:
                sys.modules.pop("adbutils", None)
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)

    def test_uiautomator2_v3_and_adbutils_v2_full_device_compat(self) -> None:
        import importlib
        from PIL import Image
        oas_root = str(WORKSPACE / "oas_embedded")
        added_path = oas_root not in sys.path
        if added_path:
            sys.path.append(oas_root)

        fake_adbutils = types.ModuleType("adbutils")
        fake_adbutils_errors = types.ModuleType("adbutils.errors")

        class FakeAdbError(RuntimeError):
            pass

        class FakeAdbConnection:
            def __init__(self, conn=None):
                self.conn = conn

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class FakeAdbClient:
            def __init__(self, host="127.0.0.1", port=5037):
                self.host = host
                self.port = port

            def make_connection(self, timeout=None):
                return FakeAdbConnection()

        class FakeAdbDevice:
            def __init__(self, client=None, serial=""):
                self.client = client
                self.serial = serial

        fake_adbutils.AdbConnection = FakeAdbConnection
        fake_adbutils.AdbDevice = FakeAdbDevice
        fake_adbutils.AdbClient = FakeAdbClient
        fake_adbutils.AdbTimeout = TimeoutError
        fake_adbutils.AdbError = FakeAdbError
        fake_adbutils.ForwardItem = tuple
        fake_adbutils.ReverseItem = tuple
        fake_adbutils.Network = types.SimpleNamespace(LOCAL_ABSTRACT="localabstract")
        fake_adbutils.adb_path = lambda: "adb"
        fake_adbutils_errors.AdbError = FakeAdbError

        fake_u2 = types.ModuleType("uiautomator2")
        fake_u2_exc = types.ModuleType("uiautomator2.exceptions")

        class FakeU2BaseException(Exception):
            pass

        class FakeU2AppNotFoundError(FakeU2BaseException):
            pass

        class FakeU2Device:
            def __init__(self, serial="127.0.0.1:16384"):
                self.serial = serial
                self.reset_called = False

            def screenshot(self, filename=None, format="pillow"):
                if format == "raw":
                    raise ValueError("Unsupported format: raw")
                return Image.new("RGB", (16, 8), color=(10, 20, 30))

            def window_size(self):
                return (1280, 720)

            def app_start(self, pkg):
                if pkg == "missing.pkg":
                    raise FakeU2AppNotFoundError("not found")

            def reset_uiautomator(self):
                self.reset_called = True

        fake_u2_exc.BaseException = FakeU2BaseException
        fake_u2_exc.AppNotFoundError = FakeU2AppNotFoundError
        fake_u2.exceptions = fake_u2_exc
        fake_u2.Device = FakeU2Device
        fake_u2.connect = lambda serial=None: FakeU2Device(serial or "127.0.0.1:16384")
        fake_u2.connect_usb = lambda serial=None: FakeU2Device(serial or "127.0.0.1:16384")

        swap_keys = [
            "adbutils",
            "adbutils.errors",
            "uiautomator2",
            "uiautomator2.exceptions",
            "module.device.method.utils",
            "module.device.connection_attr",
            "module.device.connection",
            "module.device.method.uiautomator_2",
            "module.device.method.minitouch",
            "module.device.method.droidcast",
            "module.device.method.scrcpy.core",
        ]
        saved = {k: sys.modules.pop(k, None) for k in swap_keys}
        try:
            sys.modules["adbutils"] = fake_adbutils
            sys.modules["adbutils.errors"] = fake_adbutils_errors
            sys.modules["uiautomator2"] = fake_u2
            sys.modules["uiautomator2.exceptions"] = fake_u2_exc

            utils_mod = importlib.import_module("module.device.method.utils")
            self.assertIsNone(utils_mod.IniterNoMinicap)
            self.assertTrue(issubclass(fake_u2.Device, FakeU2Device))

            minitouch_mod = importlib.import_module("module.device.method.minitouch")
            self.assertIs(minitouch_mod._Service, object)

            u2_mod = importlib.import_module("module.device.method.uiautomator_2")
            conn_mod = importlib.import_module("module.device.connection")
            importlib.import_module("module.device.method.droidcast")
            importlib.import_module("module.device.method.scrcpy.core")

            # Exercise u2 3.x runtime helpers without any u2.http or u2.init
            inst = u2_mod.Uiautomator2.__new__(u2_mod.Uiautomator2)
            inst.serial = "127.0.0.1:16384"
            inst.is_over_http = False
            inst.adb = FakeAdbDevice(FakeAdbClient(), inst.serial)
            inst.u2 = FakeU2Device(inst.serial)

            img = inst.screenshot_uiautomator2()
            self.assertEqual(img.shape, (8, 16, 3))
            self.assertEqual(tuple(img[0, 0]), (10, 20, 30))

            self.assertEqual(inst.resolution_uiautomator2(cal_rotation=True), (1280, 720))

            inst.adb_shell = lambda cmd, **kw: "123 1 app_process / ink.mol.droidcast_raw.Main\n"
            procs = inst.proc_list_uiautomator2()
            self.assertEqual(len(procs), 1)
            self.assertEqual(procs[0].pid, 123)
            self.assertIn("droidcast_raw", procs[0].cmdline)

            inst.adb_shell = lambda cmd, **kw: "4567\n"
            bg = inst.u2_shell_background(["echo", "hi"])
            self.assertTrue(bg.success)
            self.assertEqual(bg.pid, 4567)

            # install_uiautomator2 on u2 3.x should reset_uiautomator instead of calling u2.init
            inst.uninstall_minicap = lambda: None
            conn_mod.Connection.install_uiautomator2(inst)
            self.assertTrue(inst.u2.reset_called)
        finally:
            for k in swap_keys:
                sys.modules.pop(k, None)
                if saved[k] is not None:
                    sys.modules[k] = saved[k]
            if added_path and oas_root in sys.path:
                sys.path.remove(oas_root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
