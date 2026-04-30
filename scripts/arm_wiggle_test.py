"""Single-joint wiggle test for the SO-ARM101 follower arm.

Connects, holds the arm at its current pose, then nudges shoulder_pan
±3 degrees and returns to start. Confirms the write path (send_action →
Goal_Position) works end-to-end before any larger motion or teleop.

Safety choices:
- Only one joint moves; the others are pinned to their current pose.
- max_relative_target=3.0 caps any send_action delta to ±3 deg per call.
- Torque is left disabled until goal positions are pinned to present
  positions, so the arm cannot snap toward a stale Goal_Position when
  torque comes on.
- Torque is disabled in the finally block, even on errors.

Run from the repo root in the lerobot env, with workspace clear:
    conda run -n lerobot python scripts/arm_wiggle_test.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402

from so_arm.config import ARM_CALIBRATION_ID, ARM_PORT  # noqa: E402

WIGGLE_JOINT = "shoulder_pan"
WIGGLE_DEG = 3.0
SETTLE_S = 1.5


def main() -> int:
    cfg = SO101FollowerConfig(
        port=ARM_PORT,
        id=ARM_CALIBRATION_ID,
        max_relative_target=WIGGLE_DEG,
    )
    arm = SO101Follower(cfg)

    print(f"Connecting to {ARM_PORT}...")
    arm.connect(calibrate=False)

    # Pin every joint's Goal_Position to its current position before any
    # torque comes on for our motion, so the arm holds pose.
    arm.bus.disable_torque(num_retry=3)
    obs = arm.get_observation()
    start_pose = {k: v for k, v in obs.items() if k.endswith(".pos")}
    print("\nStart pose:")
    for name, value in start_pose.items():
        print(f"  {name:24s} {value:8.3f}")

    if WIGGLE_JOINT + ".pos" not in start_pose:
        print(f"\nERROR: joint '{WIGGLE_JOINT}' not in observation.", file=sys.stderr)
        arm.disconnect()
        return 1

    start_value = start_pose[WIGGLE_JOINT + ".pos"]
    targets = [
        ("hold start", start_pose),
        (f"+{WIGGLE_DEG} deg", {**start_pose, WIGGLE_JOINT + ".pos": start_value + WIGGLE_DEG}),
        ("return to start", start_pose),
        (f"-{WIGGLE_DEG} deg", {**start_pose, WIGGLE_JOINT + ".pos": start_value - WIGGLE_DEG}),
        ("return to start", start_pose),
    ]

    try:
        # Pin every motor's Goal_Position to its current position, then
        # enable torque per-motor with sleeps. Doing both per-motor (rather
        # than sync_write via send_action) avoids a race where motor id=3
        # is still responding to a bulk write when its individual
        # Torque_Enable write arrives, causing the write to time out.
        for key, value in targets[0][1].items():
            motor = key.removesuffix(".pos")
            arm.bus.write("Goal_Position", motor, value, num_retry=5)
            time.sleep(0.1)
        for motor in arm.bus.motors:
            arm.bus.enable_torque(motors=motor, num_retry=5)
            time.sleep(0.1)
        print(f"\nTorque ENABLED. Wiggling {WIGGLE_JOINT}...")

        for label, target in targets:
            print(f"  {label:18s} -> {WIGGLE_JOINT}.pos = {target[WIGGLE_JOINT + '.pos']:8.3f}")
            arm.send_action(target)
            time.sleep(SETTLE_S)
    finally:
        for motor in arm.bus.motors:
            try:
                arm.bus.disable_torque(motors=motor, num_retry=5)
            except Exception as e:  # noqa: BLE001 — keep disabling the rest
                print(f"  warning: disable_torque({motor}) failed: {e}", file=sys.stderr)
            time.sleep(0.1)
        print("\nTorque DISABLED. Disconnecting...")
        arm.disconnect()

    print("\nWiggle test passed: connect → hold → wiggle → return → disconnect succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
