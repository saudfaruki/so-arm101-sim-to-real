"""Central configuration for the so_arm package.

Plain module-level constants — no env loading, no config framework.
Update values here directly when hardware changes.
"""
from __future__ import annotations

# SO-ARM101 follower arm
ARM_PORT: str = "/dev/tty.usbmodem5C4C1269861"
ARM_CALIBRATION_ID: str = "saud_follower"

# Overhead USB camera index, as enumerated by cv2.VideoCapture.
# Run `python scripts/discover_camera.py` to find the right index, then set it here.
# Index 0 = icspring overhead workspace camera (640x480).
# Index 1 is the wrist USB cam; index 2 is the built-in FaceTime HD (1920x1080).
CAMERA_INDEX: int | None = 0
