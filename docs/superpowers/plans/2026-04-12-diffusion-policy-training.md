# Diffusion Policy Training — pushT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a diffusion policy from scratch on lerobot/pusht using an explicit DDPM training loop, producing checkpoints that can be evaluated for success rate.

**Architecture:** `train_pusht.py` uses `DiffusionPolicy` as a model container, calls `DDPMScheduler.add_noise()` explicitly in the training loop (the visible DDPM step), and normalizes state/action with min/max from dataset stats. `eval_pusht.py` loads a checkpoint, runs N gym rollouts, and reports success rate.

**Tech Stack:** LeRobot 0.4.4, PyTorch MPS, HuggingFace diffusers, gym-pusht

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `.gitignore` | Modify | Add `checkpoints/` |
| `train_pusht.py` | Create | Full training loop (~230 lines) |
| `eval_pusht.py` | Create | Checkpoint evaluation via gym rollouts (~80 lines) |

---

### Task 1: Update .gitignore

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Add checkpoints/ to .gitignore**

Open `.gitignore` and add these two lines at the end:

```
# Checkpoints
checkpoints/
```

- [ ] **Step 2: Commit**

```bash
git add .gitignore
git commit -m "chore: ignore checkpoints directory"
```

---

### Task 2: Scaffold train_pusht.py — dataset loading and batch inspection

**Files:**
- Create: `train_pusht.py`

- [ ] **Step 1: Create train_pusht.py with imports and dataset loader**

Create `train_pusht.py`:

```python
"""
Train a diffusion policy from scratch on the pushT task.
Custom DDPM training loop — noise scheduling is explicit in this file.
"""
import argparse
from pathlib import Path
from itertools import cycle

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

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
```

- [ ] **Step 2: Run and verify shapes**

```bash
conda run -n lerobot python train_pusht.py
```

Expected output:
```
observation.state: torch.Size([4, 2, 2]) torch.float32
observation.image: torch.Size([4, 2, 3, 96, 96]) torch.float32
action:            torch.Size([4, 16, 2]) torch.float32
image pixel range: 0.0 to 1.0
```

If image range is NOT 0.0–1.0 (e.g. 0–255), divide by 255 in `training_step` when building `obs_image`. Note the range before continuing.

- [ ] **Step 3: Commit**

```bash
git add train_pusht.py
git commit -m "feat: scaffold train_pusht with dataset loading and shape verification"
```

---

### Task 3: Model initialization

**Files:**
- Modify: `train_pusht.py`

- [ ] **Step 1: Add build_model function after the DELTA_TIMESTAMPS block**

```python
def build_model(device: str) -> tuple[DiffusionPolicy, DDPMScheduler]:
    """Create a fresh DiffusionPolicy with random weights and a matching noise scheduler.

    The config is loaded from the pretrained checkpoint to guarantee correct feature
    shapes and U-Net architecture for pushT — but weights are NOT loaded.
    DiffusionPolicy(config) always starts from random weights.
    """
    config = DiffusionConfig.from_pretrained("lerobot/diffusion_pusht")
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
```

- [ ] **Step 2: Update __main__ to verify model loads on MPS**

```python
if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dataset, dataloader = load_dataset(batch_size=4)
    policy, noise_scheduler = build_model(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {n_params:,}")
    print(f"Scheduler timesteps: {noise_scheduler.config.num_train_timesteps}")
```

- [ ] **Step 3: Run and verify**

```bash
conda run -n lerobot python train_pusht.py
```

Expected:
```
Device: mps
Parameters: ~62,000,000
Scheduler timesteps: 100
```

Exact parameter count varies but should be tens of millions.

- [ ] **Step 4: Commit**

```bash
git add train_pusht.py
git commit -m "feat: add model initialization with config loaded from pretrained"
```

---

### Task 4: Normalization utilities

**Files:**
- Modify: `train_pusht.py`

- [ ] **Step 1: Add norm stats loader and normalize/denormalize functions after build_model**

```python
def load_norm_stats(dataset: LeRobotDataset, device: str) -> dict:
    stats = dataset.meta.stats
    return {
        "state_min": torch.tensor(stats["observation.state"]["min"], dtype=torch.float32).to(device),
        "state_max": torch.tensor(stats["observation.state"]["max"], dtype=torch.float32).to(device),
        "action_min": torch.tensor(stats["action"]["min"], dtype=torch.float32).to(device),
        "action_max": torch.tensor(stats["action"]["max"], dtype=torch.float32).to(device),
    }


def normalize_min_max(x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
    """Map x from [x_min, x_max] to [-1, 1]."""
    return 2.0 * (x - x_min) / (x_max - x_min + 1e-8) - 1.0
```

- [ ] **Step 2: Update __main__ to verify normalization output is in [-1, 1]**

```python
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
```

- [ ] **Step 3: Run and verify**

```bash
conda run -n lerobot python train_pusht.py
```

Expected: both ranges within [-1.0, 1.0].

- [ ] **Step 4: Commit**

```bash
git add train_pusht.py
git commit -m "feat: add min/max normalization for state and action"
```

---

### Task 5: Single DDPM training step

**Files:**
- Modify: `train_pusht.py`

- [ ] **Step 1: Add training_step function after the normalization utilities**

```python
def training_step(
    batch: dict,
    policy: DiffusionPolicy,
    noise_scheduler: DDPMScheduler,
    norm_stats: dict,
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
    # If image range is [0, 255] uncomment: obs_image = obs_image / 255.0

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
```

- [ ] **Step 2: Update __main__ to verify training step runs and produces finite loss**

```python
if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dataset, dataloader = load_dataset(batch_size=4)
    policy, noise_scheduler = build_model(device)
    norm_stats = load_norm_stats(dataset, device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=1e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6
    )

    batch = next(iter(dataloader))
    optimizer.zero_grad()
    loss = training_step(batch, policy, noise_scheduler, norm_stats, device)
    loss.backward()
    optimizer.step()

    print(f"Loss: {loss.item():.4f}")
    assert torch.isfinite(loss), "Loss is not finite — check normalization"
    print("Training step OK")
```

- [ ] **Step 3: Run and verify**

```bash
conda run -n lerobot python train_pusht.py
```

Expected:
```
Loss: ~1.0000   (near 1.0 for random weights — this is correct)
Training step OK
```

Loss near 1.0 is expected for a random model: the U-Net predicts random noise, which on average has MSE ≈ 1 against the true Gaussian noise.

- [ ] **Step 4: Commit**

```bash
git add train_pusht.py
git commit -m "feat: add explicit DDPM training step with visible noise scheduling"
```

---

### Task 6: Full training loop and checkpointing

**Files:**
- Modify: `train_pusht.py`

- [ ] **Step 1: Add save_checkpoint and load_checkpoint functions after training_step**

```python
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
    return ckpt["step"]
```

- [ ] **Step 2: Add train function after the checkpoint functions**

```python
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
        start_step = load_checkpoint(resume, policy, optimizer)
        print(f"Resumed from step {start_step}")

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
```

- [ ] **Step 3: Update __main__ to call train for 20 steps as a smoke test**

```python
if __name__ == "__main__":
    train(
        steps=20,
        batch_size=4,
        checkpoint_dir=Path("checkpoints"),
        log_interval=5,
        checkpoint_interval=10,
        resume=None,
    )
```

- [ ] **Step 4: Run and verify loop and checkpointing**

```bash
conda run -n lerobot python train_pusht.py
```

Expected: ~4 loss log lines, checkpoint files created at `checkpoints/step_0000010.pt` and `checkpoints/step_0000020.pt`, loss values all finite.

```bash
ls checkpoints/
```

Expected: `step_0000010.pt  step_0000020.pt`

- [ ] **Step 5: Commit**

```bash
git add train_pusht.py
git commit -m "feat: add full training loop with checkpointing and resume"
```

---

### Task 7: CLI interface

**Files:**
- Modify: `train_pusht.py`

- [ ] **Step 1: Replace the __main__ block with argparse**

```python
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
```

- [ ] **Step 2: Run a 10-step validation pass to confirm CLI works end-to-end**

```bash
conda run -n lerobot python train_pusht.py --steps 10 --batch-size 4 --log-interval 1 --checkpoint-interval 5
```

Expected: 10 logged steps, two checkpoints saved, no errors. This is the pipeline validation pass.

- [ ] **Step 3: Commit**

```bash
git add train_pusht.py
git commit -m "feat: add argparse CLI to train_pusht"
```

---

### Task 8: Evaluation script

**Files:**
- Create: `eval_pusht.py`

- [ ] **Step 1: Create eval_pusht.py**

```python
"""
Evaluate a trained diffusion policy checkpoint on the pushT gym environment.
Runs N rollouts and reports success rate.
"""
import argparse
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401 — registers gym_pusht environments
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


def load_policy(checkpoint_path: Path, device: str) -> tuple[DiffusionPolicy, int]:
    """Load a checkpoint into a fresh DiffusionPolicy. Returns (policy, step)."""
    config = DiffusionConfig.from_pretrained("lerobot/diffusion_pusht")
    policy = DiffusionPolicy(config)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.to(device)
    policy.eval()
    return policy, ckpt["step"]


def run_rollouts(policy: DiffusionPolicy, device: str, n_rollouts: int) -> float:
    """Run N rollouts in gym_pusht/PushT-v0. Returns success rate in [0, 1]."""
    dataset = LeRobotDataset("lerobot/pusht")
    stats = dataset.meta.stats
    state_min = torch.tensor(stats["observation.state"]["min"], dtype=torch.float32).to(device)
    state_max = torch.tensor(stats["observation.state"]["max"], dtype=torch.float32).to(device)
    action_min = torch.tensor(stats["action"]["min"], dtype=torch.float32).to(device)
    action_max = torch.tensor(stats["action"]["max"], dtype=torch.float32).to(device)

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        observation_width=96,
        observation_height=96,
        render_mode="rgb_array",
    )

    successes = 0
    for ep in range(n_rollouts):
        obs, _ = env.reset(seed=ep)
        policy.reset()
        done = False
        step = 0

        while not done and step < 300:
            # Normalize state to [-1, 1]
            state_raw = torch.from_numpy(obs["agent_pos"]).float().to(device)
            state = (2.0 * (state_raw - state_min) / (state_max - state_min + 1e-8) - 1.0).unsqueeze(0)

            # Image: uint8 HWC from gym -> float CHW in [0, 1]
            image = torch.from_numpy(obs["pixels"]).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

            with torch.no_grad():
                action_norm = policy.select_action({
                    "observation.state": state,
                    "observation.image": image,
                })

            # Denormalize action from [-1, 1] back to pixel space
            action = (
                (action_norm.squeeze(0) + 1.0) / 2.0 * (action_max - action_min) + action_min
            ).cpu().numpy()

            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            step += 1

        if terminated:
            successes += 1
        print(f"  ep {ep + 1:3d}/{n_rollouts} | {'SUCCESS' if terminated else 'fail  '} | {step} steps")

    env.close()
    return successes / n_rollouts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a diffusion policy checkpoint on pushT")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--n-rollouts", type=int, default=50, help="Number of rollouts")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    policy, step = load_policy(args.checkpoint, device)
    print(f"Evaluating checkpoint from step {step} on {device}")

    success_rate = run_rollouts(policy, device, args.n_rollouts)
    n_success = round(success_rate * args.n_rollouts)
    print(f"\nstep {step} | rollouts: {args.n_rollouts} | success: {n_success}/{args.n_rollouts} ({success_rate:.1%})")
```

- [ ] **Step 2: Run a 5-rollout eval on the step_10 checkpoint from Task 7**

```bash
conda run -n lerobot python eval_pusht.py --checkpoint checkpoints/step_0000010.pt --n-rollouts 5
```

Expected: 5 episode lines printed, success rate near 0% (random weights), no errors. Near-zero success is correct — the model hasn't learned anything yet. The goal here is just confirming the pipeline runs.

- [ ] **Step 3: Commit**

```bash
git add eval_pusht.py
git commit -m "feat: add eval_pusht for checkpoint evaluation via gym rollouts"
```

---

## Pipeline validated when

1. `python train_pusht.py --steps 1000 --batch-size 64` completes without error and loss is visibly decreasing by step 1000
2. `python eval_pusht.py --checkpoint checkpoints/step_0001000.pt --n-rollouts 10` prints a success rate (even 0% is fine)

## Full training run

Once pipeline is validated:

```bash
conda run -n lerobot python train_pusht.py --steps 200000 --batch-size 64
```

This will run for several hours on MPS. Final checkpoint at `checkpoints/step_0200000.pt`. Evaluate with:

```bash
conda run -n lerobot python eval_pusht.py --checkpoint checkpoints/step_0200000.pt --n-rollouts 50
```

Target: ~80-90% success rate, comparable to the pretrained `lerobot/diffusion_pusht` baseline.
