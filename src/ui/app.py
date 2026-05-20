"""
Desktop launcher: embeds the React UI and exposes run_pipeline to JavaScript.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Project root on sys.path when launched as `python -m src.ui.app` or `python run_ui.py`
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.ui.api import MathGPTApi  # noqa: E402

UI_DIST = _ROOT / "UI" / "dist" / "index.html"


def _dist_ready() -> bool:
    return UI_DIST.is_file()


def main() -> None:
    if not _dist_ready():
        print(
            "MathGPT UI is not built yet.\n\n"
            "  cd UI\n"
            "  npm install\n"
            "  npm run build\n\n"
            "Then run:  python run_ui.py"
        )
        sys.exit(1)

    import webview

    api = MathGPTApi()
    window = webview.create_window(
        title="MathGPT",
        url=UI_DIST.as_uri(),
        js_api=api,
        width=1280,
        height=860,
        min_size=(900, 600),
    )
    webview.start(debug=False)


if __name__ == "__main__":
    main()
