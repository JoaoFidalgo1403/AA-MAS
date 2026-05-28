"""Train Yautja vs Human agents with AgileRL (DQN baseline or MADDPG)."""

from __future__ import annotations

import argparse
import os
import importlib.machinery
import importlib.util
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
		from agilerl.algorithms.maddpg import MADDPG
		from agilerl.components.multi_agent_replay_buffer import MultiAgentReplayBuffer
		from agilerl.components.replay_buffer import ReplayBuffer
		from agilerl.utils.utils import create_population, default_progress_bar, make_multi_agent_vect_envs
	except Exception as exc:  # pragma: no cover - import guard only
		raise SystemExit(
			f"AgileRL import failed: {exc}"
		) from exc

	return DQN, MADDPG, ReplayBuffer, MultiAgentReplayBuffer, create_population, default_progress_bar, make_multi_agent_vect_envs


def _build_net_config() -> Dict[str, Dict[str, Dict[str, List[int]]]]:
	return {
		"latent_dim": 128,
		"encoder_config": {
			"channel_size": [16, 32],
			"kernel_size": [2, 2],
			"stride_size": [1, 1],
		},
		"head_config": {"hidden_size": [128]},
	}


def _group_agent_ids(agent_ids: List[str]) -> Tuple[List[str], List[str]]:
	humans = [agent_id for agent_id in agent_ids if agent_id.startswith("human")]
	yautja = [agent_id for agent_id in agent_ids if agent_id.startswith("yautja")]
	return humans, yautja


def _epsilon_by_step(step: int, eps_start: float, eps_end: float, eps_decay: float) -> float:
	return float(eps_end + (eps_start - eps_end) * np.exp(-step / max(1.0, eps_decay)))


def _obs_to_tensor(value):
	tensor = torch.as_tensor(value, dtype=torch.float32)
	if tensor.ndim == 0:
		tensor = tensor.view(1, 1)
	else:
		tensor = tensor.unsqueeze(0)
	return tensor


def train_dqn(args):
	DQN, _, ReplayBuffer, _, _, _, _ = _import_agilerl()

	env = parallel_env(render_mode=None, seed=args.seed)
	obs, _ = env.reset(seed=args.seed)

	human_ids, yautja_ids = _group_agent_ids(env.agents)
	if not human_ids or not yautja_ids:
		raise RuntimeError("Expected both human and yautja agents for DQN training.")

	net_config = _build_net_config()

	human_agent = DQN(
		observation_space=env.observation_spaces[human_ids[0]],
		action_space=env.action_spaces[human_ids[0]],
		net_config=net_config,
		device=args.device,
	)
	yautja_agent = DQN(
		observation_space=env.observation_spaces[yautja_ids[0]],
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
				action = np.asarray(agent.get_action(prev_obs[agent_id], epsilon))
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

		mean_reward = np.mean(list(episode_rewards.values())) if episode_rewards else 0.0
		if (episode + 1) % args.log_interval == 0:
			pbar.set_postfix({"mean_reward": f"{mean_reward:.3f}"})

		# Periodic snapshotting by episode (DQN)
		if args.snapshot_interval and args.snapshot_interval > 0 and (episode + 1) % args.snapshot_interval == 0 and args.save_dir:
			os.makedirs(os.path.join(args.save_dir, "snapshots"), exist_ok=True)
			human_agent.save_checkpoint(os.path.join(args.save_dir, "snapshots", f"human_dqn_ep{episode+1}.pt"))
			yautja_agent.save_checkpoint(os.path.join(args.save_dir, "snapshots", f"yautja_dqn_ep{episode+1}.pt"))

		pbar.update(1)

		if args.save_dir and args.checkpoint_interval > 0 and (episode + 1) % args.checkpoint_interval == 0:
			checkpoint_dir = os.path.join(args.save_dir, "checkpoints", f"episode_{episode + 1:06d}")
			os.makedirs(checkpoint_dir, exist_ok=True)
			human_agent.save_checkpoint(os.path.join(checkpoint_dir, "human_dqn.pt"))
			yautja_agent.save_checkpoint(os.path.join(checkpoint_dir, "yautja_dqn.pt"))

	pbar.close()

	if args.save_dir:
		os.makedirs(args.save_dir, exist_ok=True)
		human_agent.save_checkpoint(os.path.join(args.save_dir, "human_dqn.pt"))
		yautja_agent.save_checkpoint(os.path.join(args.save_dir, "yautja_dqn.pt"))

	env.close()


def train_maddpg(args):
	_, MADDPG, _, MultiAgentReplayBuffer, create_population, default_progress_bar, make_multi_agent_vect_envs = _import_agilerl()

	def make_env():
		return parallel_env(render_mode=None, seed=args.seed)

	env = make_multi_agent_vect_envs(env=make_env, num_envs=args.num_envs)
	agent_ids = list(env.agents)

	observation_spaces = [env.single_observation_space(agent) for agent in agent_ids]
	action_spaces = [env.single_action_space(agent) for agent in agent_ids]

	net_config = _build_net_config()
	init_hp = {
		"POPULATION_SIZE": 1,
		"ALGO": "MADDPG",
		"BATCH_SIZE": args.batch_size,
		"O_U_NOISE": True,
		"EXPL_NOISE": 0.1,
		"MEAN_NOISE": 0.0,
		"THETA": 0.15,
		"DT": 0.01,
		"LR_ACTOR": 1e-4,
		"LR_CRITIC": 1e-3,
		"GAMMA": 0.95,
		"MEMORY_SIZE": args.memory_size,
		"LEARN_STEP": args.learn_step,
		"TAU": 0.01,
		"AGENT_IDS": agent_ids,
	}

	agent: MADDPG = create_population(
		init_hp["ALGO"],
		net_config,
		init_hp,
		observation_space=observation_spaces,
		action_space=action_spaces,
		population_size=init_hp["POPULATION_SIZE"],
		num_envs=args.num_envs,
		device=args.device,
	)[0]

	agent.set_training_mode(True)

	memory = MultiAgentReplayBuffer(
		init_hp["MEMORY_SIZE"],
		field_names=["obs", "action", "reward", "next_obs", "done"],
		agent_ids=agent_ids,
		device=args.device,
	)

	total_steps = 0
	learning_delay = args.learning_delay
	next_checkpoint_step = args.checkpoint_interval if args.checkpoint_interval > 0 else None
	pbar = default_progress_bar(args.max_steps)

	while total_steps < args.max_steps:
		obs, info = env.reset()
		steps = 0

		while steps < args.max_steps:
			action, raw_action = agent.get_action(obs=obs, infos=info)
			next_obs, reward, termination, truncation, info = env.step(action)

			memory.save_to_memory(
				obs,
				raw_action,
				reward,
				next_obs,
				termination,
				is_vectorised=True,
			)

			total_steps += args.num_envs
			steps += args.num_envs
			pbar.update(args.num_envs)

			if args.save_dir and next_checkpoint_step is not None:
				while total_steps >= next_checkpoint_step:
					checkpoint_dir = os.path.join(args.save_dir, "checkpoints", f"step_{next_checkpoint_step:08d}")
					os.makedirs(checkpoint_dir, exist_ok=True)
					agent.save_checkpoint(os.path.join(checkpoint_dir, "maddpg_agent.pt"))
					next_checkpoint_step += args.checkpoint_interval

			if len(memory) >= agent.batch_size and memory.counter > learning_delay:
				if agent.learn_step > args.num_envs:
					learn_step = max(1, agent.learn_step // args.num_envs)
					if (steps // args.num_envs) % learn_step == 0:
						experiences = memory.sample(agent.batch_size)
						agent.learn(experiences)
				else:
					for _ in range(max(1, args.num_envs // agent.learn_step)):
						experiences = memory.sample(agent.batch_size)
						agent.learn(experiences)

			obs = next_obs

			term_array = np.array(list(termination.values())).transpose()
			trunc_array = np.array(list(truncation.values())).transpose()
			reset_indices = [idx for idx, (d, t) in enumerate(zip(term_array, trunc_array, strict=False)) if np.any(d) or np.any(t)]
			if reset_indices:
				agent.reset_action_noise(reset_indices)

			if total_steps >= args.max_steps:
				break

		if args.max_steps <= total_steps:
			break

		# Periodic snapshotting by step count (MADDPG)
		if args.snapshot_interval and args.snapshot_interval > 0 and args.save_dir:
			if total_steps and total_steps % args.snapshot_interval == 0:
				os.makedirs(os.path.join(args.save_dir, "snapshots"), exist_ok=True)
				agent.save_checkpoint(os.path.join(args.save_dir, "snapshots", f"maddpg_steps{total_steps}.pt"))

	if args.save_dir:
		os.makedirs(args.save_dir, exist_ok=True)
		agent.save_checkpoint(os.path.join(args.save_dir, "maddpg_agent.pt"))

	pbar.close()
	env.close()


def main():
	parser = argparse.ArgumentParser(description="Train Yautja vs Human agents with AgileRL")
	parser.add_argument("--algo", choices=["dqn", "maddpg"], default="dqn", help="(deprecated) single-algo shorthand")
	parser.add_argument("--human-algo", choices=["dqn", "maddpg"], default=None, help="Algorithm for human agents")
	parser.add_argument("--yautja-algo", choices=["dqn", "maddpg"], default=None, help="Algorithm for yautja agents")
	parser.add_argument("--mode", choices=["co_train", "train_human_only", "train_yautja_only", "eval_only"], default="co_train", help="Training mode: co-train or freeze one side")
	parser.add_argument("--episodes", type=int, default=50)
	parser.add_argument("--max-steps", type=int, default=10_000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--num-envs", type=int, default=1)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--learn-step", type=int, default=5)
	parser.add_argument("--memory-size", type=int, default=50_000)
	parser.add_argument("--learning-delay", type=int, default=1_000)
	parser.add_argument("--eps-start", type=float, default=1.0)
	parser.add_argument("--eps-end", type=float, default=0.05)
	parser.add_argument("--eps-decay", type=float, default=25_000)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument(
		"--checkpoint-interval",
		type=int,
		default=0,
		help="Snapshot cadence: episodes for DQN, steps for MADDPG. Use 0 to disable.",
	)
	parser.add_argument("--save-dir", type=str, default=None)
	parser.add_argument("--snapshot-interval", type=int, default=0, help="Interval (steps for MADDPG / episodes for DQN) to save snapshot checkpoints. 0 disables snapshots.")
	args = parser.parse_args()

	# Resolve per-species algorithms (CLI precedence: explicit per-species args > --algo)
	human_algo = args.human_algo or args.algo
	yautja_algo = args.yautja_algo or args.algo

	# Dispatch to existing training routines for supported homogeneous combos
	if human_algo == "dqn" and yautja_algo == "dqn":
		if args.save_dir is None:
			args.save_dir = os.path.join(os.path.dirname(__file__), "models", "baseline_q")
		train_dqn(args)
	elif human_algo == "maddpg" and yautja_algo == "maddpg":
		if args.save_dir is None:
			args.save_dir = os.path.join(os.path.dirname(__file__), "models", "maddpg")
		train_maddpg(args)
	else:
		# Mixed-algo training (e.g., MADDPG vs DQN) not yet implemented in this harness.
		raise NotImplementedError(
			"Mixed human/yautja algorithm training is not implemented yet."
			" Use homogeneous combos (both dqn or both maddpg) for now, or ask to implement mixed training."
		)


if __name__ == "__main__":
	main()
