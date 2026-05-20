"""
JavaScript bridge API for the desktop UI.

Exposed to React via pywebview's js_api — calls run_pipeline directly in Python.
"""

from __future__ import annotations

from src.pipeline.run_pipeline import run_pipeline
from src.ui.debug_images import build_camera_preview, build_debug_images
from src.ui.image_utils import decode_image_payload


class MathGPTApi:
    """Methods on this class are callable from the React UI through pywebview."""

    def run_pipeline_from_base64(
        self,
        image_b64: str,
        include_debug: bool = False,
        source: str = "upload",
    ) -> dict:
        """
        Run the full MathGPT pipeline on an image sent from the UI.

        source: "draw" | "upload" | "camera"
        """
        try:
            image = decode_image_payload(image_b64)
        except Exception as exc:
            return _error_payload(str(exc))

        result = run_pipeline(image, source=source)

        if include_debug:
            try:
                result["debug"] = build_debug_images(image, source=source)
            except Exception as exc:
                result["debug_error"] = str(exc)

        return result

    def preview_camera_preprocess(self, image_b64: str) -> dict:
        """Return preprocessing debug images for a camera capture (no CNN)."""
        try:
            return build_camera_preview(image_b64)
        except Exception as exc:
            return {"status": "error", "error": str(exc), "debug": {}}

    def ping(self) -> dict:
        return {"ok": True, "bridge": "pywebview"}


def _error_payload(msg: str) -> dict:
    return {
        "status": "error",
        "recognized_expression": "",
        "solution": "",
        "explanation": "",
        "symbols": [],
        "error": msg,
    }
