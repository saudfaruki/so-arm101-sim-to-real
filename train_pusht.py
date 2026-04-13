"""
Train a diffusion policy from scratch on the pushT task.
Custom DDPM training loop — noise scheduling is explicit in this file.
"""
import argparse  # noqa: F401
from pathlib import Path  # noqa: F401
from itertools import cycle  # noqa: F401

import torch
import torch.nn.functional as F  # noqa: F401
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler  # noqa: F401

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: F401
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: F401

# Temporal windowing for pushT at 10 fps, n_obs_steps=2, horizon=16
FPS = 10
_OBS_IDX = list(range(-1, 1))    # [-1, 0]
_ACT_IDX = list(range(-1, 15))   # [-1, 0, ..., 14]

DELTA_TIMESTAMPS = {
    "observation.image": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "observation.state": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "action":            [i / FPS for i in _ACT_IDX],   # [-0.1, ..., 1.4]
}


def load_dataset(batch_size: int) -> tuple[LeRobotDataset, DataLoader]:
    dataset = LeRobotDataset("lerobot/pusht", delta_timestamps=DELTA_TIMESTAMPS)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,  # 0 avoids MPS/multiprocessing conflicts on Mac
    )
    return dataset, dataloader


if __name__ == "__main__":
    dataset, dataloader = load_dataset(batch_size=4)
    batch = next(iter(dataloader))
    print("observation.state:", batch["observation.state"].shape, batch["observation.state"].dtype)
    print("observation.image:", batch["observation.image"].shape, batch["observation.image"].dtype)
    print("action:           ", batch["action"].shape, batch["action"].dtype)
    print("image pixel range:", batch["observation.image"].min().item(), "to", batch["observation.image"].max().item())
    # NOTE: image pixel range is ~0.0–1.0 (already normalized by LeRobotDataset).
    # The minimum observed (~0.17) is not exactly 0 because no pixel is pure black in this dataset,
    # not because of a scaling issue. No additional normalization needed in the training loop.
