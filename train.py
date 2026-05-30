"""Train Yautja vs Human agents with AgileRL (DQN or Independent PPO)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tensordict import TensorDict
from tqdm import tqdm

from src.env import parallel_env


def _import_agilerl():
	try:
		from agilerl.algorithms.dqn import DQN
		from agilerl.algorithms.ppo import PPO  # Imported PPO instead of MADDPG
		from agilerl.components.replay_buffer import ReplayBuffer
		from agilerl.utils.utils import create_population, default_progress_bar, make_multi_agent_vect_envs
	except Exception as exc:
		raise SystemExit(f"AgileRL import failed: {exc}") from exc

	return DQN, PPO, ReplayBuffer, create_population, default_progress_bar, make_multi_agent_vect_envs


def _build_net_config() -> Dict:
	"""Official AgileRL PPO network configuration format for vector inputs."""
	return {
		"encoder_config": {
			"hidden_size": [256, 128] # Defines the dense layers for the actor and critic
		}
	}


def _group_agent_ids(agent_ids: List[str]) -> Tuple[List[str], List[str]]:
	humans = [agent_id for agent_id in agent_ids if agent_id.startswith("human")]
	yautja = [agent_id for agent_id in agent_ids if agent_id.startswith("yautja")]
	return humans, yautja


def _epsilon_by_step(step: int, eps_start: float, eps_end: float, eps_decay: float) -> float:
	return float(eps_end + (eps_start - eps_end) * np.exp(-step / max(1.0, eps_decay)))


def _flatten_obs(obs) -> np.ndarray:
	"""Flatten a dict or array observation into a single 1-D float32 array."""
	if isinstance(obs, dict):
		return np.concatenate([np.asarray(v, dtype=np.float32).flatten() for v in obs.values()], axis=0)
	return np.asarray(obs, dtype=np.float32).flatten()


def _flat_obs_space(obs_space):
	"""Return a flat Box observation space matching the flattened obs shape."""
	from gymnasium import spaces
	if isinstance(obs_space, spaces.Dict):
		flat_size = sum(int(np.prod(v.shape)) for v in obs_space.spaces.values())
	else:
		flat_size = int(np.prod(obs_space.shape))
	return spaces.Box(low=-np.inf, high=np.inf, shape=(flat_size,), dtype=np.float32)


def _obs_to_tensor(value) -> torch.Tensor:
	"""Convert a (possibly dict) observation to a (1, flat_dim) float32 tensor."""
	flat = _flatten_obs(value)
	return torch.as_tensor(flat, dtype=torch.float32).unsqueeze(0)


def train_dqn(args):
	DQN, _, ReplayBuffer, _, default_progress_bar, _ = _import_agilerl()

	env = parallel_env(render_mode=None, seed=args.seed)
	obs, _ = env.reset(seed=args.seed)

	human_ids, yautja_ids = _group_agent_ids(env.agents)
	if not human_ids or not yautja_ids:
		raise RuntimeError("Expected both human and yautja agents for DQN training.")

	net_config = _build_net_config()

	human_flat_obs_space  = _flat_obs_space(env.observation_spaces[human_ids[0]])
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

	total_steps = 0
	pbar = tqdm(total=args.episodes, desc="DQN episodes", unit="ep")
	
	inner_env = env.unwrapped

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
				
				# Reward Shaping
				reward = float(rewards.get(agent_id, 0.0))
				try:
					agent_pos = np.array(inner_env._get_agent_position(agent_id))
					if agent_id.startswith("human"):
						if hasattr(inner_env, "extraction_zones") and len(inner_env.extraction_zones) > 0:
							active_zone = inner_env.extraction_zones[getattr(inner_env, "active_zone_index", 0)]
							zone_centroid = np.mean(list(active_zone), axis=0)
							dist_to_zone = np.linalg.norm(agent_pos - zone_centroid)
							reward += -0.05 * dist_to_zone
					elif agent_id.startswith("yautja"):
						human_positions = [np.array(inner_env._get_agent_position(h_id)) for h_id in prev_agents if h_id.startswith("human")]
						if human_positions:
							min_dist_to_human = min([np.linalg.norm(agent_pos - h_pos) for h_pos in human_positions])
							reward += -0.05 * min_dist_to_human
				except Exception:
					pass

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

		mean_reward = np.mean(list(episode_rewards.values())) if episode_rewards else 0.0
		if (episode + 1) % args.log_interval == 0:
			pbar.set_postfix({"mean_reward": f"{mean_reward:.3f}"})

		pbar.update(1)

	pbar.close()
	env.close()


def train_ippo(args):
	"""Train independent teams using PPO to handle discrete mechanics stably."""
	from agilerl.algorithms.ppo import PPO
	from agilerl.utils.utils import default_progress_bar, make_multi_agent_vect_envs

	def make_env():
		return parallel_env(render_mode=None, seed=args.seed)

	env = make_multi_agent_vect_envs(env=make_env, num_envs=args.num_envs)
	agent_ids = list(env.agents)
	human_ids, yautja_ids = _group_agent_ids(agent_ids)

	# Build flat dimension shapes for the models
	human_flat_space = _flat_obs_space(env.single_observation_space(human_ids[0]))
	yautja_flat_space = _flat_obs_space(env.single_observation_space(yautja_ids[0]))

	net_config = _build_net_config()

	init_hp = {
		"BATCH_SIZE": args.batch_size,
		"LR": 1e-4,
		"GAMMA": 0.99,
		"GAE_LAMBDA": 0.95,
		"CLIP_COEF": 0.2,
		"ENT_COEF": 0.01,
		"VF_COEF": 0.5,
		"MAX_GRAD_NORM": 0.5,
		"TARGET_KL": None,
		"UPDATE_EPOCHS": 4,
	}

	# Explicitly setting share_encoders=False prevents the internal 
	# 'EvolvableNetwork' weight-sync assertion from executing.
	human_agent = PPO(
		observation_space=human_flat_space,
		action_space=env.single_action_space(human_ids[0]),
		net_config=net_config,
		batch_size=args.batch_size,
		lr=init_hp["LR"],
		gamma=init_hp["GAMMA"],
		gae_lambda=init_hp["GAE_LAMBDA"],
		clip_coef=init_hp["CLIP_COEF"],
		ent_coef=init_hp["ENT_COEF"],
		vf_coef=init_hp["VF_COEF"],
		max_grad_norm=init_hp["MAX_GRAD_NORM"],
		target_kl=init_hp["TARGET_KL"],
		update_epochs=init_hp["UPDATE_EPOCHS"],
		share_encoders=False,  # CRITICAL: Disables the broken shared-encoder validation check
		device=args.device,
	)

	yautja_agent = PPO(
		observation_space=yautja_flat_space,
		action_space=env.single_action_space(yautja_ids[0]),
		net_config=net_config,
		batch_size=args.batch_size,
		lr=init_hp["LR"],
		gamma=init_hp["GAMMA"],
		gae_lambda=init_hp["GAE_LAMBDA"],
		clip_coef=init_hp["CLIP_COEF"],
		ent_coef=init_hp["ENT_COEF"],
		vf_coef=init_hp["VF_COEF"],
		max_grad_norm=init_hp["MAX_GRAD_NORM"],
		target_kl=init_hp["TARGET_KL"],
		update_epochs=init_hp["UPDATE_EPOCHS"],
		share_encoders=False,  # CRITICAL: Disables the broken shared-encoder validation check
		device=args.device,
	)

	human_agent.set_training_mode(True)
	yautja_agent.set_training_mode(True)

	# 4. TRAJECTORY TRACKING LAYOUT
	obs_b, action_b, reward_b, done_b, value_b, logprob_b = {}, {}, {}, {}, {}, {}
	next_obs_b = {}
	total_steps = 0
	pbar = default_progress_bar(args.max_steps)

	while total_steps < args.max_steps:
		obs, info = env.reset()
		
		for a_id in agent_ids:
			obs_b[a_id], action_b[a_id], reward_b[a_id] = [], [], []
			done_b[a_id], value_b[a_id], logprob_b[a_id] = [], [], []
			next_obs_b[a_id] = []

		for step in range(args.max_steps):
			actions = {}
			
			for a_id in agent_ids:
				agent = human_agent if a_id.startswith("human") else yautja_agent
				flat_obs = _flatten_obs(obs[a_id])
				
				# AgileRL PPO get_action outputs: (action, log_prob, state_value)
				action, log_prob, _, value = agent.get_action(flat_obs)
				
				raw_act = action[0] if isinstance(action, np.ndarray) else action
				actions[a_id] = [int(raw_act)]
				
				obs_b[a_id].append(flat_obs)
				action_b[a_id].append(action)
				value_b[a_id].append(value)

				if hasattr(log_prob, "cpu"):
					logprob_b[a_id].append(log_prob.cpu().detach().numpy())
				else:
					logprob_b[a_id].append(log_prob)

			next_obs, reward, termination, truncation, info = env.step(actions)

			for a_id in agent_ids:
				done = termination[a_id] or truncation[a_id]
				reward_b[a_id].append(reward[a_id])
				done_b[a_id].append(done)

				next_obs_b[a_id].append(_flatten_obs(next_obs.get(a_id, obs[a_id])))

			total_steps += args.num_envs
			pbar.update(args.num_envs)
			obs = next_obs

			if len(obs_b[agent_ids[0]]) >= args.batch_size:
				# Loop through each independent agent separately
				for a_id in agent_ids:
					agent = human_agent if a_id.startswith("human") else yautja_agent
					
					# 1. Standardize arrays into flat, manageable sequence lengths
					agent_obs = np.array(obs_b[a_id])
					agent_act = np.array(action_b[a_id]).flatten()
					agent_rew = np.array(reward_b[a_id]).flatten()
					agent_don = np.array(done_b[a_id]).flatten()
					agent_val = np.array(value_b[a_id]).flatten()
					agent_log = np.array(logprob_b[a_id]).flatten()
					agent_next_obs = np.array(next_obs_b[a_id])
					agent_next_dones = np.zeros_like(agent_don)

					# 2. Iterate step-by-step through the timeline to satisfy AgileRL's internal loop
					for t in range(len(agent_obs)):
						step_experiences = (
							torch.tensor(agent_obs[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_act[t], dtype=torch.long, device=args.device).unsqueeze(0),
							torch.tensor(agent_log[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_rew[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_don[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_val[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_next_obs[t], dtype=torch.float32, device=args.device).unsqueeze(0),
							torch.tensor(agent_next_dones[t], dtype=torch.float32, device=args.device).unsqueeze(0),
						)

						# Pass the individual transition slice to the optimizer
						agent.learn(step_experiences)

				# Clear the trajectory tracking history dictionaries safely
				for a_id in agent_ids:
					obs_b[a_id], action_b[a_id], reward_b[a_id] = [], [], []
					done_b[a_id], value_b[a_id], logprob_b[a_id] = [], [], []
					next_obs_b[a_id] = []
					
			if total_steps >= args.max_steps:
				break

	if args.save_dir:
		os.makedirs(args.save_dir, exist_ok=True)
		human_agent.save_checkpoint(os.path.join(args.save_dir, "human_ippo.pt"))
		yautja_agent.save_checkpoint(os.path.join(args.save_dir, "yautja_ippo.pt"))

	pbar.close()
	env.close()


def main():
	parser = argparse.ArgumentParser(description="Train Yautja vs Human agents with AgileRL")
	parser.add_argument("--algo", choices=["dqn", "ippo"], default="ippo")
	parser.add_argument("--human-algo", choices=["dqn", "ippo"], default=None)
	parser.add_argument("--yautja-algo", choices=["dqn", "ippo"], default=None)
	parser.add_argument("--episodes", type=int, default=50)
	parser.add_argument("--max-steps", type=int, default=10_000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--num-envs", type=int, default=1)
	parser.add_argument("--batch-size", type=int, default=128)
	parser.add_argument("--memory-size", type=int, default=20_000)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--save-dir", type=str, default=None)
	
	parser.add_argument("--eps-start", type=float, default=1.0)
	parser.add_argument("--eps-end", type=float, default=0.05)
	parser.add_argument("--eps-decay", type=float, default=25_000)

	args = parser.parse_args()

	human_algo = args.human_algo or args.algo
	yautja_algo = args.yautja_algo or args.algo

	if human_algo == "dqn" and yautja_algo == "dqn":
		if args.save_dir is None:
			args.save_dir = os.path.join(os.path.dirname(__file__), "models", "baseline_q")
		train_dqn(args)
	elif human_algo == "ippo" and yautja_algo == "ippo":
		if args.save_dir is None:
			args.save_dir = os.path.join(os.path.dirname(__file__), "models", "ippo")
		train_ippo(args)


if __name__ == "__main__":
	main()