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

from train_pusht import _load_diffusion_config  # reuse the draccus workaround


def load_policy(checkpoint_path: Path, device: str) -> tuple[DiffusionPolicy, int]:
    """Load a checkpoint into a fresh DiffusionPolicy. Returns (policy, step)."""
    config = _load_diffusion_config()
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
