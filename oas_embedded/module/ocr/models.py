import os

from module.ocr.rpc import get_ocr_client
from module.server.setting import State


def get_ocr_model(lang: str = "ch"):
    _ = lang
    if os.environ.get("TOMOE_USE_LEGACY_OAS_OCR", "").strip() != "1":
        try:
            from vision.ocr_bridge import get_tomoe_ocr_proxy
            return get_tomoe_ocr_proxy()
        except Exception:
            pass
    address = State.deploy_config.OcrClientAddress or "127.0.0.1:22268"
    return get_ocr_client(address=address)
