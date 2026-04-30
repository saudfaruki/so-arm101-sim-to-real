"""Capture a single frame from the configured overhead camera and save it.

Saves to ./captures/frame_<YYYYMMDD_HHMMSS>.jpg relative to the current
working directory. Creates the directory if it does not exist.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2

# Make the src/ layout importable without requiring an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from so_arm.config import CAMERA_INDEX  # noqa: E402
from so_arm.perception import Camera  # noqa: E402


def main() -> int:
    if CAMERA_INDEX is None:
        print(
            "CAMERA_INDEX is not set in src/so_arm/config.py.\n"
            "Run `python scripts/discover_camera.py` first, then set CAMERA_INDEX "
            "to the index of the overhead workspace camera.",
            file=sys.stderr,
        )
        return 1

    captures_dir = Path.cwd() / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = captures_dir / f"frame_{timestamp}.jpg"

    with Camera(index=CAMERA_INDEX) as cam:
        frame = cam.capture()

    if not cv2.imwrite(str(out_path), frame):
        print(f"Failed to write image to {out_path}", file=sys.stderr)
        return 1

    print(out_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
