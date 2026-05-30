"""Simple DQN training loop with convergence monitoring."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from tensordict import TensorDict
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))

from src.env import parallel_env
from train import (
	_build_net_config,
	_epsilon_by_step,
	_flat_obs_space,
	_flatten_obs,
	_group_agent_ids,
	_import_agilerl,
	_obs_to_tensor,
)


def _window_avg(reward_history, window) -> Optional[float]:
	if len(reward_history) < window:
		return None
	return float(np.mean(reward_history[-window:]))


def train_with_convergence(args):
	DQN, _, ReplayBuffer, *_ = _import_agilerl()

	env = parallel_env(render_mode=None, seed=args.seed)
	obs, _ = env.reset(seed=args.seed)

	human_ids, yautja_ids = _group_agent_ids(env.agents)
	if not human_ids or not yautja_ids:
		raise RuntimeError("Expected both human and yautja agents for DQN training.")

	net_config = _build_net_config()

	human_flat_obs_space = _flat_obs_space(env.observation_spaces[human_ids[0]])
	yautja_flat_obs_space = _flat_obs_space(env.observation_spaces[yautja_ids[0]])

	human_agent = DQN(
		observation_space=human_flat_obs_space,
		action_space=env.action_spaces[human_ids[0]],
		net_config=net_config,
		device=args.device,
	)
	yautja_agent = DQN(
		observation_space=yautja_flat_obs_space,
		action_space=env.action_spaces[yautja_ids[0]],
		net_config=net_config,
		device=args.device,
	)
	human_agent.set_training_mode(True)
	yautja_agent.set_training_mode(True)

	human_memory = ReplayBuffer(max_size=args.memory_size, device=args.device)
	yautja_memory = ReplayBuffer(max_size=args.memory_size, device=args.device)

	reward_history = []
	no_improve_windows = 0
	best_window_avg = None
	total_steps = 0
	progress = tqdm(total=args.episodes, desc="DQN convergence", unit="ep")

	for episode in range(args.episodes):
		obs, _ = env.reset()
		episode_rewards = {agent_id: 0.0 for agent_id in obs.keys()}

		for step in range(args.max_steps):
			prev_obs = obs
			prev_agents = list(prev_obs.keys())

			epsilon = _epsilon_by_step(total_steps, args.eps_start, args.eps_end, args.eps_decay)
			actions: Dict[str, int] = {}
			for agent_id in prev_agents:
				agent = human_agent if agent_id.startswith("human") else yautja_agent
				flat_obs = _flatten_obs(prev_obs[agent_id])
				action = np.asarray(agent.get_action(flat_obs, epsilon))
				actions[agent_id] = int(action.reshape(-1)[0])

			obs, rewards, terminations, truncations, _ = env.step(actions)

			for agent_id in prev_agents:
				done = bool(terminations.get(agent_id, False) or truncations.get(agent_id, False))
				next_obs = obs.get(agent_id, prev_obs[agent_id])
				reward = float(rewards.get(agent_id, 0.0))
				episode_rewards[agent_id] += reward

				transition = TensorDict(
					{
						"obs": _obs_to_tensor(prev_obs[agent_id]),
						"action": torch.tensor([[actions[agent_id]]], dtype=torch.int64),
						"reward": torch.tensor([[reward]], dtype=torch.float32),
						"next_obs": _obs_to_tensor(next_obs),
						"done": torch.tensor([[int(done)]], dtype=torch.int64),
					},
					batch_size=[1],
				)

				if agent_id.startswith("human"):
					human_memory.add(transition)
				else:
					yautja_memory.add(transition)

			total_steps += 1

			if len(human_memory) >= human_agent.batch_size and total_steps % human_agent.learn_step == 0:
				experiences = human_memory.sample(human_agent.batch_size)
				human_agent.learn(experiences)

			if len(yautja_memory) >= yautja_agent.batch_size and total_steps % yautja_agent.learn_step == 0:
				experiences = yautja_memory.sample(yautja_agent.batch_size)
				yautja_agent.learn(experiences)

			if all(terminations.get(agent_id, False) or truncations.get(agent_id, False) for agent_id in prev_agents):
				break

		mean_reward = float(np.mean(list(episode_rewards.values()))) if episode_rewards else 0.0
		reward_history.append(mean_reward)
		if (episode + 1) % args.log_interval == 0:
			progress.set_postfix({"mean_reward": f"{mean_reward:.3f}"})

		if args.save_dir and args.checkpoint_interval > 0 and (episode + 1) % args.checkpoint_interval == 0:
			checkpoint_dir = os.path.join(args.save_dir, "checkpoints", f"episode_{episode + 1:06d}")
			os.makedirs(checkpoint_dir, exist_ok=True)
			human_agent.save_checkpoint(os.path.join(checkpoint_dir, "human_dqn.pt"))
			yautja_agent.save_checkpoint(os.path.join(checkpoint_dir, "yautja_dqn.pt"))

		window_avg = _window_avg(reward_history, args.convergence_window)
		if window_avg is not None:
			progress.set_postfix({
				"mean_reward": f"{mean_reward:.3f}",
				"window_avg": f"{window_avg:.3f}",
			})
			if best_window_avg is None or window_avg > best_window_avg + args.min_delta:
				best_window_avg = window_avg
				no_improve_windows = 0
			else:
				no_improve_windows += 1

			if no_improve_windows >= args.patience:
				progress.update(1)
				break

		progress.update(1)

	progress.close()

	if args.save_dir:
		os.makedirs(args.save_dir, exist_ok=True)
		human_agent.save_checkpoint(os.path.join(args.save_dir, "human_dqn.pt"))
		yautja_agent.save_checkpoint(os.path.join(args.save_dir, "yautja_dqn.pt"))

	env.close()
	return reward_history


def main():
	parser = argparse.ArgumentParser(description="Quick DQN convergence run")
	parser.add_argument("--episodes", type=int, default=300)
	parser.add_argument("--max-steps", type=int, default=2000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--memory-size", type=int, default=50_000)
	parser.add_argument("--eps-start", type=float, default=1.0)
	parser.add_argument("--eps-end", type=float, default=0.05)
	parser.add_argument("--eps-decay", type=float, default=25_000)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--checkpoint-interval", type=int, default=0)
	parser.add_argument("--save-dir", type=str, default=None)
	parser.add_argument("--convergence-window", type=int, default=20)
	parser.add_argument("--patience", type=int, default=4)
	parser.add_argument("--min-delta", type=float, default=0.1)
	args = parser.parse_args()

	train_with_convergence(args)


if __name__ == "__main__":
	main()
