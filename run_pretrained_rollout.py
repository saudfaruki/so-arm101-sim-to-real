"""
Run a pre-trained LeRobot diffusion policy on the pushT task.
Manually normalizes state and action using dataset stats, since
checkpoint normalization buffers are incompatible with current
LeRobot API.
"""
import gymnasium as gym
import gym_pusht
import torch
import imageio
import numpy as np
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset('lerobot/pusht')
stats = dataset.meta.stats
device = 'mps'

state_min = torch.tensor(stats['observation.state']['min'], dtype=torch.float32).to(device)
state_max = torch.tensor(stats['observation.state']['max'], dtype=torch.float32).to(device)
action_min = torch.tensor(stats['action']['min'], dtype=torch.float32).to(device)
action_max = torch.tensor(stats['action']['max'], dtype=torch.float32).to(device)

policy = DiffusionPolicy.from_pretrained('lerobot/diffusion_pusht')
policy.to(device)
policy.eval()
policy.reset()

env = gym.make(
    'gym_pusht/PushT-v0',
    obs_type='pixels_agent_pos',
    observation_width=96,
    observation_height=96,
    render_mode='rgb_array',
)
obs, info = env.reset(seed=42)
frames = [env.render()]
done = False
step = 0

while not done and step < 300:
    state_raw = torch.from_numpy(obs['agent_pos']).float().to(device)
    state = (2 * (state_raw - state_min) / (state_max - state_min) - 1).unsqueeze(0)
    image = torch.from_numpy(obs['pixels']).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        action_norm = policy.select_action({
            'observation.state': state,
            'observation.image': image,
        })

    action = ((action_norm.squeeze(0) + 1) / 2 * (action_max - action_min) + action_min).cpu().numpy()
    obs, reward, terminated, truncated, info = env.step(action)
    frames.append(env.render())
    done = terminated or truncated
    step += 1

print(f'Episode finished in {step} steps, success: {terminated}')
imageio.mimsave('rollout.mp4', frames, fps=30)
print('Saved rollout.mp4')
