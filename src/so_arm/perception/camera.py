"""Single-camera capture wrapper around cv2.VideoCapture.

Intentionally minimal: one device, one frame at a time, no resolution/FPS
knobs, no async. We'll generalize once a second use case demands it.
"""
from __future__ import annotations

import time
from types import TracebackType
from typing import Optional, Type

import cv2
import numpy as np

# Auto-exposure on USB webcams (notably the icspring) needs ~2-3s of streaming
# before frames are usably bright. We discard this many reads after open(),
# spaced by _WARMUP_INTERVAL_S, so the first capture() returns a properly
# exposed frame.
_WARMUP_FRAMES = 30
_WARMUP_INTERVAL_S = 0.1


class Camera:
    """Minimal wrapper over a single USB camera, backed by cv2.VideoCapture.

    Uses the AVFoundation backend on macOS for reliable USB camera access.
    Performs ~3 seconds of discarded warmup reads after open(), since
    auto-exposure takes time to settle and the first frames are dark/black.

    Frames are returned in OpenCV's native BGR layout — downstream code is
    responsible for converting to RGB if needed.

    Example:
        cam = Camera(index=1)
        cam.open()
        frame = cam.capture()  # ndarray, shape (H, W, 3), BGR uint8
        cam.close()

    Or as a context manager:
        with Camera(index=1) as cam:
            frame = cam.capture()
    """

    def __init__(self, index: int) -> None:
        """Store the device index. Does not open the device."""
        self.index: int = index
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the device and discard one warmup frame.

        Raises:
            RuntimeError: if the device cannot be opened at the given index.
        """
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open camera at index {self.index}")
        # Warmup: discard frames while auto-exposure ramps up. Without this,
        # the first usable capture() can be near-black on slow-AE webcams.
        for _ in range(_WARMUP_FRAMES):
            cap.read()
            time.sleep(_WARMUP_INTERVAL_S)
        self._cap = cap

    def capture(self) -> np.ndarray:
        """Grab a single frame from the open device.

        Returns:
            ndarray of shape (H, W, 3), dtype uint8, BGR channel order.

        Raises:
            RuntimeError: if the camera is not open or the read fails.
        """
        if self._cap is None:
            raise RuntimeError("Camera is not open. Call .open() first.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from camera {self.index}")
        return frame

    def close(self) -> None:
        """Release the device. Safe to call multiple times."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close()
