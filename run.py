"""Evaluate pretrained agents and compare available algorithms."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.env import parallel_env


def _import_agilerl():
	try:
		from agilerl.algorithms.dqn import DQN
		from agilerl.algorithms.maddpg import MADDPG
		from agilerl.utils.utils import create_population
	except Exception as exc:  # pragma: no cover - import guard only
		raise SystemExit(
			f"AgileRL import failed: {exc}"
		) from exc

	return DQN, MADDPG, create_population


def _build_net_config() -> Dict[str, Any]:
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


def _load_checkpoint(agent, path: Path) -> None:
	if hasattr(agent, "load_checkpoint"):
		agent.load_checkpoint(str(path))
		return
	if hasattr(agent, "load"):
		agent.load(str(path))
		return
	raise RuntimeError(f"Agent type {type(agent).__name__} cannot load checkpoints")


def _set_seed(seed: Optional[int]) -> None:
	if seed is None:
		return
	np.random.seed(seed)
	torch.manual_seed(seed)


def _infer_winner(extracted_any: bool, agents: List[str]) -> str:
	if extracted_any:
		return "human"
	humans_alive = any(agent_id.startswith("human") for agent_id in agents)
	yautja_alive = any(agent_id.startswith("yautja") for agent_id in agents)
	if humans_alive and not yautja_alive:
		return "human"
	if yautja_alive and not humans_alive:
		return "yautja"
	return "draw"


def _team_rewards(episode_rewards: Dict[str, float]) -> Tuple[float, float]:
	human_reward = sum(reward for agent_id, reward in episode_rewards.items() if agent_id.startswith("human"))
	yautja_reward = sum(reward for agent_id, reward in episode_rewards.items() if agent_id.startswith("yautja"))
	return float(human_reward), float(yautja_reward)


def _run_episodes(env, episodes: int, max_steps: int, seed: Optional[int], policy_fn):
	results = []
	for episode in range(episodes):
		episode_seed = seed + episode if seed is not None else None
		observations, infos = env.reset(seed=episode_seed)
		episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}
		extracted_any = False

		for _ in range(max_steps):
			if not observations:
				break
			prev_agents = list(observations.keys())
			actions = policy_fn(observations, infos, env)
			observations, rewards, terminations, truncations, infos = env.step(actions)

			for agent_id, reward in rewards.items():
				episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + float(reward)

			if getattr(env, "last_extracted", []):
				extracted_any = True

			if all(terminations.get(agent_id, False) or truncations.get(agent_id, False) for agent_id in prev_agents):
				break

		human_reward, yautja_reward = _team_rewards(episode_rewards)
		winner = _infer_winner(extracted_any, list(env.agents))
		results.append({
			"human_reward": human_reward,
			"yautja_reward": yautja_reward,
			"extracted": extracted_any,
			"winner": winner,
		})

	return results


def _summarize(results: List[Dict[str, float | bool | str]]) -> Dict[str, float]:
	if not results:
		return {
			"human_reward_mean": 0.0,
			"yautja_reward_mean": 0.0,
			"extraction_rate": 0.0,
			"human_win_rate": 0.0,
			"yautja_win_rate": 0.0,
			"draw_rate": 0.0,
		}

	human_rewards = [float(item["human_reward"]) for item in results]
	yautja_rewards = [float(item["yautja_reward"]) for item in results]
	extraction_rate = float(np.mean([1.0 if item["extracted"] else 0.0 for item in results]))
	human_win_rate = float(np.mean([1.0 if item["winner"] == "human" else 0.0 for item in results]))
	yautja_win_rate = float(np.mean([1.0 if item["winner"] == "yautja" else 0.0 for item in results]))
	draw_rate = max(0.0, 1.0 - human_win_rate - yautja_win_rate)

	return {
		"human_reward_mean": float(np.mean(human_rewards)),
		"yautja_reward_mean": float(np.mean(yautja_rewards)),
		"extraction_rate": extraction_rate,
		"human_win_rate": human_win_rate,
		"yautja_win_rate": yautja_win_rate,
		"draw_rate": draw_rate,
	}


def _print_summary(label: str, summary: Dict[str, float]) -> None:
	print(f"\n{label}")
	print(f"  human_reward_mean: {summary['human_reward_mean']:.3f}")
	print(f"  yautja_reward_mean: {summary['yautja_reward_mean']:.3f}")
	print(f"  extraction_rate:   {summary['extraction_rate']:.3f}")
	print(f"  human_win_rate:    {summary['human_win_rate']:.3f}")
	print(f"  yautja_win_rate:   {summary['yautja_win_rate']:.3f}")
	print(f"  draw_rate:         {summary['draw_rate']:.3f}")


def _dqn_policy(human_agent, yautja_agent):
	def policy(observations, infos, env):
		actions = {}
		for agent_id, obs in observations.items():
			agent = human_agent if agent_id.startswith("human") else yautja_agent
			action = np.asarray(agent.get_action(obs, epsilon=0.0))
			actions[agent_id] = int(action.reshape(-1)[0])
		return actions

	return policy


def _maddpg_policy(agent, agent_ids):
	def policy(observations, infos, env):
		action, _ = agent.get_action(obs=observations, infos=infos)
		if isinstance(action, dict):
			return {agent_id: int(np.asarray(action[agent_id]).reshape(-1)[0]) for agent_id in action.keys()}
		if isinstance(action, (list, tuple, np.ndarray)):
			return {agent_id: int(np.asarray(action[idx]).reshape(-1)[0]) for idx, agent_id in enumerate(agent_ids)}
		raise RuntimeError("Unexpected MADDPG action format")

	return policy


def _discover_models(model_dir: Path):
	baseline_dir = model_dir / "baseline_q"
	maddpg_dir = model_dir / "maddpg"
	return {
		"dqn_human": baseline_dir / "human_dqn.pt",
		"dqn_yautja": baseline_dir / "yautja_dqn.pt",
		"maddpg": maddpg_dir / "maddpg_agent.pt",
	}


def _evaluate_dqn(args, model_paths: Dict[str, Path]) -> Dict[str, float]:
	DQN, _, _ = _import_agilerl()
	_set_seed(args.seed)

	env = parallel_env(render_mode=args.render_mode, seed=args.seed)
	observations, _ = env.reset(seed=args.seed)

	human_ids, yautja_ids = _group_agent_ids(env.agents)
	if not human_ids or not yautja_ids:
		raise RuntimeError("DQN evaluation requires both human and yautja agents.")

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

	_load_checkpoint(human_agent, model_paths["dqn_human"])
	_load_checkpoint(yautja_agent, model_paths["dqn_yautja"])
	human_agent.set_training_mode(False)
	yautja_agent.set_training_mode(False)

	results = _run_episodes(
		env,
		episodes=args.episodes,
		max_steps=args.max_steps,
		seed=args.seed,
		policy_fn=_dqn_policy(human_agent, yautja_agent),
	)
	env.close()
	return _summarize(results)


def _evaluate_maddpg(args, model_paths: Dict[str, Path]) -> Dict[str, float]:
	_, MADDPG, create_population = _import_agilerl()
	_set_seed(args.seed)

	env = parallel_env(render_mode=args.render_mode, seed=args.seed)
	env.reset(seed=args.seed)
	agent_ids = list(env.agents)

	observation_spaces: Any = [env.observation_spaces[agent_id] for agent_id in agent_ids]
	action_spaces: Any = [env.action_spaces[agent_id] for agent_id in agent_ids]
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

	agent = create_population(
		init_hp["ALGO"],
		observation_spaces,
		action_spaces,
		_build_net_config(),
		init_hp,
		population_size=init_hp["POPULATION_SIZE"],
		num_envs=1,
		device=args.device,
	)[0]

	_load_checkpoint(agent, model_paths["maddpg"])
	agent_any: Any = agent
	if hasattr(agent_any, "set_training_mode"):
		agent_any.set_training_mode(False)

	results = _run_episodes(
		env,
		episodes=args.episodes,
		max_steps=args.max_steps,
		seed=args.seed,
		policy_fn=_maddpg_policy(agent, agent_ids),
	)
	env.close()
	return _summarize(results)


def _parse_render_mode(value: Optional[str]) -> Optional[str]:
	if value is None:
		return None
	value = value.strip()
	if value.lower() in {"none", "off", "false", "0"}:
		return None
	return value


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate pretrained agents and compare algorithms")
	parser.add_argument("--episodes", type=int, default=20)
	parser.add_argument("--max-steps", type=int, default=1000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--learn-step", type=int, default=5)
	parser.add_argument("--memory-size", type=int, default=50_000)
	parser.add_argument(
		"--model-dir",
		type=str,
		default=None,
		help="Base models directory (defaults to AA-MAS/models)",
	)
	parser.add_argument(
		"--render-mode",
		type=str,
		default=None,
		help="Reserved for future visualization support (default: none)",
	)
	args = parser.parse_args()

	args.render_mode = _parse_render_mode(args.render_mode)
	base_dir = Path(args.model_dir) if args.model_dir else Path(__file__).resolve().parent / "models"
	model_paths = _discover_models(base_dir)

	dqn_available = model_paths["dqn_human"].exists() and model_paths["dqn_yautja"].exists()
	maddpg_available = model_paths["maddpg"].exists()

	if not dqn_available and not maddpg_available:
		raise SystemExit(
			"No compatible checkpoints found. Expected DQN in models/baseline_q and/or MADDPG in models/maddpg."
		)

	if dqn_available:
		summary = _evaluate_dqn(args, model_paths)
		_print_summary("DQN (baseline_q)", summary)
	else:
		print("\nDQN (baseline_q) skipped: missing human_dqn.pt or yautja_dqn.pt")

	if maddpg_available:
		summary = _evaluate_maddpg(args, model_paths)
		_print_summary("MADDPG", summary)
	else:
		print("\nMADDPG skipped: missing maddpg_agent.pt")


if __name__ == "__main__":
	main()