# Diffusion Policy Training — pushT

**Date:** 2026-04-12
**Status:** Approved

## Goal

Train a diffusion policy from scratch on the `lerobot/pusht` dataset on a local Mac (Apple Silicon MPS). Primary goal is pipeline validation: confirm training runs end-to-end, loss decreases, checkpoints save, and eval runs without errors. Secondary goal is a trained checkpoint with a reportable success rate for college application context.

## Approach

Custom training loop (Approach 2: diffusers-native). The DDPM training steps — noise addition, U-Net forward, MSE loss — live explicitly in `train_pusht.py`, not inside a library method. Uses LeRobot's `DiffusionPolicy` as a model container (U-Net + image encoder) and HuggingFace `DDPMScheduler` called explicitly.

This is distinct from Approach 1 (calling `policy.diffusion.compute_loss(batch)`, which hides the DDPM logic) and Approach 3 (implementing the noise scheduler and U-Net from scratch).

## Architecture & Components

**New files:**

| File | Purpose | Size |
|------|---------|------|
| `train_pusht.py` | Custom training loop | ~200-250 lines |
| `eval_pusht.py` | Checkpoint evaluation via gym rollouts | ~80 lines |

**Components in `train_pusht.py`:**

| Component | Source | Role |
|-----------|--------|------|
| `LeRobotDataset('lerobot/pusht')` | lerobot | Dataset with temporal windowing via `delta_timestamps` |
| `DiffusionConfig` + fresh `DiffusionPolicy` | lerobot | U-Net + image encoder with random weights; config loaded from `lerobot/diffusion_pusht` to guarantee correct architecture, weights re-initialized |
| `DDPMScheduler` | diffusers | Called explicitly for `add_noise` — visible in training script |
| `AdamW` | torch | Optimizer |
| Manual min/max normalization | custom | Applied to `observation.state` and `action` using dataset stats; images are normalized separately by dividing by 255 |

## Training Data Flow

**Dataset temporal configuration:**

```python
delta_timestamps = {
    "observation.image": [-0.1, 0.0],  # n_obs_steps=2
    "observation.state": [-0.1, 0.0],
    "action": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
               0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],  # horizon=16
}
```

**Core training step (lives in `train_pusht.py`):**

```python
global_cond = policy.diffusion._prepare_global_conditioning(batch)  # encode image + state
noise = torch.randn_like(normalized_actions)
t = torch.randint(0, 100, (batch_size,), device=device)             # random timestep
noisy_actions = scheduler.add_noise(normalized_actions, noise, t)   # DDPM forward process
noise_pred = policy.diffusion.unet(noisy_actions, t, global_cond)   # U-Net predicts noise
loss = F.mse_loss(noise_pred, noise)                                 # MSE loss
loss.backward()
optimizer.step()
```

**Hyperparameters:**

| Parameter | Value | Notes |
|-----------|-------|-------|
| `horizon` | 16 | Action chunk length |
| `n_obs_steps` | 2 | Observation history |
| `n_action_steps` | 8 | Actions executed per chunk |
| `num_train_timesteps` | 100 | DDPM noise steps |
| Learning rate | 1e-4 | AdamW |
| Batch size | 64 | Reduce to 32 if MPS OOMs |
| Training steps | 200k (default) | CLI arg; use 1k for validation pass |

**Logging & checkpointing:**

- Print loss to stdout every 100 steps
- Save checkpoint to `checkpoints/step_{n}.pt` every 5k steps; each checkpoint contains model state_dict, optimizer state_dict, and current step number (enables resuming)
- Save final checkpoint at end of run

## Evaluation

`eval_pusht.py` loads a checkpoint and runs N gym rollouts:

```bash
python eval_pusht.py --checkpoint checkpoints/step_5000.pt --n-rollouts 50
```

Reuses rollout logic from `run_pretrained_rollout.py`. Reports:

```
step 5000 | rollouts: 50 | success: 12/50 (24%)
```

**Validation workflow:**
1. Train for 1k steps (a few minutes) — confirm no errors
2. Run eval on 1k checkpoint — success rate near 0% is expected and fine
3. Kick off full 200k run
4. Eval final checkpoint — target ~80-90% success rate (comparable to pretrained `lerobot/diffusion_pusht`)

## File Structure

```
so-arm101-sim-to-real/
├── run_pretrained_rollout.py   # existing
├── train_pusht.py              # new
├── eval_pusht.py               # new
└── checkpoints/                # new, gitignored
```

`checkpoints/` is added to `.gitignore`. No config files, no package structure — consistent with existing flat script style.

## Out of Scope

- Weights & Biases / TensorBoard logging
- Multi-GPU or distributed training
- Hyperparameter search
- MuJoCo / SO-ARM101 sim (next phase after hardware arrives)
