"""Read-only smoke test for the SO-ARM101 follower arm.

Connects to the arm at ARM_PORT, disables torque, reads joint positions
once, prints them, and disconnects. No motion commanded — this only
verifies that USB + serial + the lerobot follower stack work end-to-end.

Run from the repo root in the lerobot env:
    conda run -n lerobot python scripts/arm_smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402

from so_arm.config import ARM_CALIBRATION_ID, ARM_PORT  # noqa: E402


def main() -> int:
    cfg = SO101FollowerConfig(port=ARM_PORT, id=ARM_CALIBRATION_ID)
    arm = SO101Follower(cfg)

    print(f"Connecting to {ARM_PORT} as id={ARM_CALIBRATION_ID}...")
    # calibrate=False avoids the interactive prompt in SOFollower.calibrate().
    # The existing calibration file is loaded automatically by Robot.__init__.
    arm.connect(calibrate=False)

    # Belt-and-suspenders: kill torque before reading. Position reads don't
    # need torque, and we want the arm fully limp during a smoke test.
    arm.bus.disable_torque()

    try:
        obs = arm.get_observation()
    finally:
        arm.disconnect()

    pos = {k: v for k, v in obs.items() if k.endswith(".pos")}
    print(f"\nRead {len(pos)} joint positions:")
    for name, value in pos.items():
        print(f"  {name:24s} {value:8.3f}")

    print("\nSmoke test passed: connect → read → disconnect succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
