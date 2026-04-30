"""Probe USB camera indices 0–4 and report which ones work.

Bypasses the so_arm.perception.Camera wrapper deliberately: we want to log
the "device didn't open" case rather than raise on it, so this script
exercises cv2 directly. Doubles as a sanity check for the cv2 install
itself, independent of the project's wrapper.

Run after plugging/unplugging USB cameras, or when CAMERA_INDEX in
src/so_arm/config.py needs to be (re)set.
"""
from __future__ import annotations

import cv2

MAX_INDEX = 4
NON_BLACK_THRESHOLD = 5.0  # mean pixel value; black frames score near zero


def probe(index: int) -> dict:
    """Try to open and read one frame from the given index.

    Returns a dict with keys: index, opened, resolution, non_black, error.
    """
    result = {
        "index": index,
        "opened": False,
        "resolution": None,
        "non_black": None,
        "error": None,
    }
    cap = None
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            return result
        result["opened"] = True

        # Discard warmup frame; first read is often None / black.
        cap.read()
        ok, frame = cap.read()
        if not ok or frame is None:
            result["error"] = "read returned no frame"
            return result

        h, w = frame.shape[:2]
        result["resolution"] = f"{w}x{h}"
        result["non_black"] = bool(frame.mean() > NON_BLACK_THRESHOLD)
    except Exception as e:  # noqa: BLE001 — surface any cv2 oddity per-index
        result["error"] = repr(e)
    finally:
        if cap is not None:
            cap.release()
    return result


def main() -> None:
    print(f"Probing camera indices 0..{MAX_INDEX} via AVFoundation backend.\n")
    header = f"{'idx':>3} | {'opened':>6} | {'resolution':>11} | {'non-black':>9} | error"
    print(header)
    print("-" * len(header))
    for i in range(MAX_INDEX + 1):
        r = probe(i)
        opened = "yes" if r["opened"] else "no"
        resolution = r["resolution"] or "-"
        non_black = "-" if r["non_black"] is None else ("yes" if r["non_black"] else "no")
        error = r["error"] or ""
        print(f"{r['index']:>3} | {opened:>6} | {resolution:>11} | {non_black:>9} | {error}")
    print(
        "\nThe overhead workspace camera is the row with opened=yes, non-black=yes,\n"
        "and a resolution that isn't your built-in FaceTime camera. Set CAMERA_INDEX\n"
        "in src/so_arm/config.py to that index."
    )


if __name__ == "__main__":
    main()
