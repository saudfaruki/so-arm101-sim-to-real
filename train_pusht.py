"""
Train a diffusion policy from scratch on the pushT task.
Custom DDPM training loop — noise scheduling is explicit in this file.
"""
import argparse
import json
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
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


def training_step(
    batch: dict,
    policy: DiffusionPolicy,
    noise_scheduler: DDPMScheduler,
    norm_stats: dict[str, torch.Tensor],
    device: str,
) -> torch.Tensor:
    """One DDPM training step. Returns scalar loss.

    This is the core of diffusion policy training:
    1. Encode observations into a global conditioning vector
    2. Corrupt clean actions with Gaussian noise at a random timestep (DDPM forward process)
    3. Ask the U-Net to predict that noise
    4. Minimize MSE between predicted and actual noise
    """
    # Normalize state and action to [-1, 1]; images are already [0, 1] from dataset
    obs_state = normalize_min_max(
        batch["observation.state"].to(device),
        norm_stats["state_min"], norm_stats["state_max"],
    )  # (B, n_obs_steps=2, 2)

    obs_image = batch["observation.image"].to(device)
    # Images are already [0, 1] float from LeRobotDataset (verified in Task 2)

    actions = normalize_min_max(
        batch["action"].to(device),
        norm_stats["action_min"], norm_stats["action_max"],
    )  # (B, horizon=16, 2)

    # _prepare_global_conditioning expects "observation.images" with a camera dim:
    # (B, n_obs_steps, C, H, W) -> (B, n_obs_steps, 1_camera, C, H, W)
    model_batch = {
        "observation.state": obs_state,
        "observation.images": obs_image.unsqueeze(2),
    }

    # Step 1: encode observations into conditioning vector for the U-Net
    global_cond = policy.diffusion._prepare_global_conditioning(model_batch)

    # Step 2: DDPM forward process — corrupt clean actions with noise at a random timestep
    if noise_scheduler.config.prediction_type != "epsilon":
        raise NotImplementedError(
            f"training_step only supports prediction_type='epsilon', "
            f"got {noise_scheduler.config.prediction_type!r}"
        )
    noise = torch.randn_like(actions)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (actions.shape[0],),
        device=device,
    )
    noisy_actions = noise_scheduler.add_noise(actions, noise, timesteps)

    # Step 3: U-Net predicts the noise that was added
    noise_pred = policy.diffusion.unet(noisy_actions, timesteps, global_cond=global_cond)

    # Step 4: MSE between predicted and actual noise
    return F.mse_loss(noise_pred, noise)


def save_checkpoint(
    path: Path,
    step: int,
    policy: DiffusionPolicy,
    optimizer: torch.optim.Optimizer,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)
    print(f"  -> checkpoint saved: {path}")


def load_checkpoint(
    path: Path,
    policy: DiffusionPolicy,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Load checkpoint weights. Returns the step the checkpoint was saved at."""
    ckpt = torch.load(path, map_location="cpu")
    policy.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    # Move optimizer state tensors to the same device as the model parameters.
    # Without this, the optimizer's momentum buffers stay on CPU while parameters
    # are on MPS, causing a device mismatch error on the first optimizer.step().
    device = next(policy.parameters()).device
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    return ckpt["step"]


def train(
    steps: int,
    batch_size: int,
    checkpoint_dir: Path,
    log_interval: int,
    checkpoint_interval: int,
    resume: Path | None,
) -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on {device} | steps: {steps} | batch: {batch_size}")

    dataset, dataloader = load_dataset(batch_size)
    policy, noise_scheduler = build_model(device)
    norm_stats = load_norm_stats(dataset, device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=1e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6
    )

    start_step = 0
    if resume is not None:
        last_step = load_checkpoint(resume, policy, optimizer)
        start_step = last_step + 1  # +1 so we don't re-execute the already-completed step
        print(f"Resumed from step {last_step}, continuing from step {start_step}")

    data_iter = cycle(dataloader)
    for step in range(start_step, steps):
        batch = next(data_iter)
        optimizer.zero_grad()
        loss = training_step(batch, policy, noise_scheduler, norm_stats, device)
        loss.backward()
        optimizer.step()

        if step % log_interval == 0:
            print(f"step {step:7d} | loss {loss.item():.4f}")

        if step > 0 and step % checkpoint_interval == 0:
            save_checkpoint(
                checkpoint_dir / f"step_{step:07d}.pt", step, policy, optimizer
            )

    # Always save a final checkpoint
    save_checkpoint(
        checkpoint_dir / f"step_{steps:07d}.pt", steps, policy, optimizer
    )
    print("Training complete.")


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
    parser = argparse.ArgumentParser(description="Train diffusion policy on pushT from scratch")
    parser.add_argument("--steps", type=int, default=200_000,
                        help="Total training steps (default: 200k for full run)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size — reduce to 32 if MPS runs out of memory")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"),
                        help="Directory to save checkpoints")
    parser.add_argument("--log-interval", type=int, default=100,
                        help="Print loss every N steps")
    parser.add_argument("--checkpoint-interval", type=int, default=5_000,
                        help="Save a checkpoint every N steps")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to a checkpoint to resume training from")
    args = parser.parse_args()

    train(
        steps=args.steps,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
        log_interval=args.log_interval,
        checkpoint_interval=args.checkpoint_interval,
        resume=args.resume,
    )
