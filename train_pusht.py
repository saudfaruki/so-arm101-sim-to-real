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
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

# Temporal windowing for pushT at 10 fps, n_obs_steps=2, horizon=16
FPS = 10
_OBS_IDX = list(range(-1, 1))    # [-1, 0]
_ACT_IDX = list(range(-1, 15))   # [-1, 0, ..., 14]

DELTA_TIMESTAMPS = {
    "observation.image": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "observation.state": [i / FPS for i in _OBS_IDX],   # [-0.1, 0.0]
    "action":            [i / FPS for i in _ACT_IDX],   # [-0.1, ..., 1.4]
}


def _load_diffusion_config() -> DiffusionConfig:
    """Load DiffusionConfig from lerobot/diffusion_pusht hub checkpoint.

    Workaround: DiffusionConfig.from_pretrained() calls draccus.parse() which fails
    when the JSON contains a "type" key (draccus treats it as a dispatch key, not a
    field). We download the config JSON directly and construct the dataclass manually,
    bypassing draccus entirely.

    Note: the hub JSON has device="cuda"; PreTrainedConfig.__post_init__ will emit a
    warning about switching to mps/cpu. This is expected and harmless — the device
    is set explicitly by the caller via policy.to(device).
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

    # Coerce types that JSON deserialization leaves as str/list instead of enum/tuple
    if "normalization_mapping" in cfg_data:
        cfg_data["normalization_mapping"] = {
            k: NormalizationMode(v) for k, v in cfg_data["normalization_mapping"].items()
        }
    if isinstance(cfg_data.get("crop_shape"), list):
        cfg_data["crop_shape"] = tuple(cfg_data["crop_shape"])
    if isinstance(cfg_data.get("down_dims"), list):
        cfg_data["down_dims"] = tuple(cfg_data["down_dims"])

    return DiffusionConfig(input_features=input_features, output_features=output_features, **cfg_data)


def build_model(device: str) -> tuple[DiffusionPolicy, DDPMScheduler]:
    """Create a fresh DiffusionPolicy with random weights and a matching noise scheduler.

    The architecture config is loaded from the pretrained HuggingFace checkpoint to
    guarantee correct feature shapes and U-Net dims for pushT — but weights are NOT
    loaded. DiffusionPolicy(config) always starts from random weights.
    """
    config = _load_diffusion_config()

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


def load_norm_stats(dataset: LeRobotDataset, device: str) -> dict[str, torch.Tensor]:
    stats = dataset.meta.stats
    return {
        "state_min": torch.tensor(stats["observation.state"]["min"], dtype=torch.float32).to(device),
        "state_max": torch.tensor(stats["observation.state"]["max"], dtype=torch.float32).to(device),
        "action_min": torch.tensor(stats["action"]["min"], dtype=torch.float32).to(device),
        "action_max": torch.tensor(stats["action"]["max"], dtype=torch.float32).to(device),
    }


def normalize_min_max(x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
    """Map x from [x_min, x_max] to [-1, 1].

x_min and x_max may be scalars or tensors broadcastable to x.
"""
    return 2.0 * (x - x_min) / (x_max - x_min + 1e-8) - 1.0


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
    norm_stats = load_norm_stats(dataset, device)
    batch = next(iter(dataloader))
    state_norm = normalize_min_max(
        batch["observation.state"].to(device),
        norm_stats["state_min"], norm_stats["state_max"],
    )
    action_norm = normalize_min_max(
        batch["action"].to(device),
        norm_stats["action_min"], norm_stats["action_max"],
    )
    print("state_norm range: ", state_norm.min().item(), "to", state_norm.max().item())
    print("action_norm range:", action_norm.min().item(), "to", action_norm.max().item())
