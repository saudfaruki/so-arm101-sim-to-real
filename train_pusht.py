"""
Train a diffusion policy from scratch on the pushT task.
Custom DDPM training loop — noise scheduling is explicit in this file.
"""
import argparse  # noqa: F401
import json
from itertools import cycle  # noqa: F401
from pathlib import Path  # noqa: F401

import torch
import torch.nn.functional as F  # noqa: F401
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.configs.types import FeatureType, PolicyFeature

# Temporal windowing for pushT at 10 fps, n_obs_steps=2, horizon=16
FPS = 10
_OBS_IDX = list(range(-1, 1))    # [-1, 0]
_ACT_IDX = list(range(-1, 15))   # [-1, 0, ..., 14]

DELTA_TIMESTAMPS = {
    "observation.image": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "observation.state": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "action":            [i / FPS for i in _ACT_IDX],   # [-0.1, ..., 1.4]
}


def build_model(device: str) -> tuple[DiffusionPolicy, DDPMScheduler]:
    """Create a fresh DiffusionPolicy with random weights and a matching noise scheduler.

    The architecture config is loaded from the pretrained HuggingFace checkpoint to
    guarantee correct feature shapes and U-Net dims for pushT — but weights are NOT
    loaded. DiffusionPolicy(config) always starts from random weights.

    Note: DiffusionConfig.from_pretrained() has a draccus bug with the "type" key in
    the hub JSON, so we download and parse the config manually instead.
    """
    config_file = hf_hub_download(repo_id="lerobot/diffusion_pusht", filename="config.json")
    with open(config_file) as f:
        cfg_data = json.load(f)

    cfg_data.pop("type", None)

    def _parse_features(raw: dict) -> dict:
        return {
            name: PolicyFeature(shape=tuple(feat["shape"]), type=FeatureType[feat["type"]])
            for name, feat in raw.items()
        }

    input_features = _parse_features(cfg_data.pop("input_features"))
    output_features = _parse_features(cfg_data.pop("output_features"))
    config = DiffusionConfig(input_features=input_features, output_features=output_features, **cfg_data)

    policy = DiffusionPolicy(config)
    policy.to(device)
    policy.train()

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config.num_train_timesteps,  # 100
        beta_start=config.beta_start,                    # 0.0001
        beta_end=config.beta_end,                        # 0.02
        beta_schedule=config.beta_schedule,              # "squaredcos_cap_v2"
        clip_sample=config.clip_sample,                  # True
        clip_sample_range=config.clip_sample_range,      # 1.0
        prediction_type=config.prediction_type,          # "epsilon"
    )
    return policy, noise_scheduler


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
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dataset, dataloader = load_dataset(batch_size=4)
    policy, noise_scheduler = build_model(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {n_params:,}")
    print(f"Scheduler timesteps: {noise_scheduler.config.num_train_timesteps}")
