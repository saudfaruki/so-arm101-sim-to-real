# SO-ARM101 Sim-to-Real

Sim-to-real imitation learning on the [SO-ARM101](https://github.com/TheRobotStudio/SO-ARM100), a $500 open-source 6-DOF robot arm built for the Hugging Face [LeRobot](https://github.com/huggingface/lerobot) framework.

## Goal

Train a policy in simulation that transfers to real hardware on a self-defined manipulation task. End state: a video of the physical arm autonomously executing the task, with reproducible training code in this repo.

## Status

Hardware in transit. Currently running pre-trained policies in simulation while ramping on the LeRobot stack.

## Stack

- LeRobot 0.4.4
- PyTorch 2.10 with MPS (Apple Silicon GPU)
- gym-pusht for early simulation experiments
- MuJoCo for SO-ARM101 sim (next phase)

## Camera setup

The overhead USB camera (`CAMERA_INDEX` in [`src/so_arm/config.py`](src/so_arm/config.py)) is wired through [`Camera`](src/so_arm/perception/camera.py), a thin `cv2.VideoCapture` wrapper.

Initial setup:
1. Run `python scripts/discover_camera.py` to enumerate USB cameras and identify the workspace cam by index.
2. Update `CAMERA_INDEX` in `src/so_arm/config.py`.
3. Run `python scripts/capture_frame.py` to save a sample frame to `./captures/`.

Notes:
- macOS will prompt for camera permission on first use. Grant it in **System Settings → Privacy & Security → Camera** for whichever app spawned the Python process, then rerun.
- Camera indices shift when USB topology changes (replug, hub change). Rerun discovery if frames stop coming.
- The `Camera` class uses the `cv2.CAP_AVFOUNDATION` backend explicitly for reliable USB access on macOS.

## Notes

This repo is a public build log. Commit history is the timeline.
