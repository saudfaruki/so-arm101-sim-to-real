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

## Notes

This repo is a public build log. Commit history is the timeline.
