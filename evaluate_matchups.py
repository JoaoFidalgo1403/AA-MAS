"""Evaluate mixed and ensemble matchups between DQN baseline and MADDPG checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.env import parallel_env


def _import_agilerl():
	try:
		from agilerl.algorithms.dqn import DQN
		from agilerl.algorithms.maddpg import MADDPG
		from agilerl.utils.utils import create_population
	except Exception as exc:  # pragma: no cover - import guard only
		raise SystemExit(f"AgileRL import failed: {exc}") from exc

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


def _set_seed(seed: Optional[int]) -> None:
	if seed is None:
		return
	np.random.seed(seed)
	torch.manual_seed(seed)


def _load_checkpoint(agent: Any, path: Path) -> None:
	if hasattr(agent, "load_checkpoint"):
		agent.load_checkpoint(str(path))
		return
	if hasattr(agent, "load"):
		agent.load(str(path))
		return
	raise RuntimeError(f"Agent type {type(agent).__name__} cannot load checkpoints")


def _group_agent_ids(agent_ids: Sequence[str]) -> Tuple[List[str], List[str]]:
	humans = [agent_id for agent_id in agent_ids if agent_id.startswith("human")]
	yautja = [agent_id for agent_id in agent_ids if agent_id.startswith("yautja")]
	return humans, yautja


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


def _print_summary(summary: Dict[str, float]) -> None:
	print(f"  human_reward_mean: {summary['human_reward_mean']:.3f}")
	print(f"  yautja_reward_mean: {summary['yautja_reward_mean']:.3f}")
	print(f"  extraction_rate:   {summary['extraction_rate']:.3f}")
	print(f"  human_win_rate:    {summary['human_win_rate']:.3f}")
	print(f"  yautja_win_rate:   {summary['yautja_win_rate']:.3f}")
	print(f"  draw_rate:         {summary['draw_rate']:.3f}")


@dataclass
class MaddpgCandidate:
	agent: Any
	agent_ids: List[str]


def _make_dqn_agent(env, agent_id: str, path: Path, device: str):
	DQN, _, _ = _import_agilerl()
	agent = DQN(
		observation_space=env.observation_spaces[agent_id],
		action_space=env.action_spaces[agent_id],
		net_config=_build_net_config(),
		device=device,
	)
	_load_checkpoint(agent, path)
	agent.set_training_mode(False)
	return agent


def _make_maddpg_agent(env, path: Path, device: str, batch_size: int, learn_step: int, memory_size: int):
	_, _, create_population = _import_agilerl()
	agent_ids = list(env.agents)
	observation_spaces = [env.observation_spaces[agent_id] for agent_id in agent_ids]
	action_spaces = [env.action_spaces[agent_id] for agent_id in agent_ids]

	init_hp = {
		"POPULATION_SIZE": 1,
		"ALGO": "MADDPG",
		"BATCH_SIZE": batch_size,
		"O_U_NOISE": True,
		"EXPL_NOISE": 0.1,
		"MEAN_NOISE": 0.0,
		"THETA": 0.15,
		"DT": 0.01,
		"LR_ACTOR": 1e-4,
		"LR_CRITIC": 1e-3,
		"GAMMA": 0.95,
		"MEMORY_SIZE": memory_size,
		"LEARN_STEP": learn_step,
		"TAU": 0.01,
		"AGENT_IDS": agent_ids,
	}

	agent = create_population(
		init_hp["ALGO"],
		observation_spaces,
		action_spaces,
		_build_net_config(),
		init_hp,
		population_size=1,
		num_envs=1,
		device=device,
	)[0]

	_load_checkpoint(agent, path)
	if hasattr(agent, "set_training_mode"):
		agent.set_training_mode(False)
	return MaddpgCandidate(agent=agent, agent_ids=agent_ids)


def _coerce_int_action(value: Any) -> int:
	return int(np.asarray(value).reshape(-1)[0])


def _extract_maddpg_actions(raw_action: Any, agent_ids: List[str]) -> Dict[str, int]:
	if isinstance(raw_action, dict):
		return {agent_id: _coerce_int_action(action) for agent_id, action in raw_action.items()}
	if isinstance(raw_action, (list, tuple, np.ndarray)):
		return {
			agent_id: _coerce_int_action(raw_action[idx])
			for idx, agent_id in enumerate(agent_ids)
			if idx < len(raw_action)
		}
	raise RuntimeError("Unexpected MADDPG action format during evaluation.")


def _resolve_paths(paths: Optional[Sequence[str]]) -> List[Path]:
	if not paths:
		return []
	return [Path(path).resolve() for path in paths]


def _require_exists(paths: Sequence[Path], label: str) -> None:
	for path in paths:
		if not path.exists():
			raise SystemExit(f"{label} checkpoint not found: {path}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate mixed and ensemble DQN/MADDPG matchups.")
	parser.add_argument("--episodes", type=int, default=20)
	parser.add_argument("--max-steps", type=int, default=1000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--learn-step", type=int, default=5)
	parser.add_argument("--memory-size", type=int, default=50_000)
	parser.add_argument("--human-controller", choices=["dqn", "maddpg"], default="dqn")
	parser.add_argument("--yautja-controller", choices=["dqn", "maddpg"], default="dqn")
	parser.add_argument("--human-dqn", type=str, default=None, help="Path to human DQN checkpoint.")
	parser.add_argument("--yautja-dqn", type=str, default=None, help="Path to yautja DQN checkpoint.")
	parser.add_argument(
		"--human-maddpg",
		type=str,
		action="append",
		default=None,
		help="Path to MADDPG checkpoint controlling humans (repeat to build an ensemble).",
	)
	parser.add_argument(
		"--yautja-maddpg",
		type=str,
		action="append",
		default=None,
		help="Path to MADDPG checkpoint controlling yautja (repeat to build an ensemble).",
	)
	parser.add_argument("--report-json", type=str, default=None, help="Optional JSON output path.")
	args = parser.parse_args()

	_set_seed(args.seed)
	rng = random.Random(args.seed)

	env = parallel_env(render_mode=None, seed=args.seed)
	env.reset(seed=args.seed)
	human_ids, yautja_ids = _group_agent_ids(env.agents)
	if not human_ids or not yautja_ids:
		raise SystemExit("Environment must include both human and yautja agents.")

	human_dqn = Path(args.human_dqn).resolve() if args.human_dqn else None
	yautja_dqn = Path(args.yautja_dqn).resolve() if args.yautja_dqn else None
	human_maddpg_paths = _resolve_paths(args.human_maddpg)
	yautja_maddpg_paths = _resolve_paths(args.yautja_maddpg)

	if args.human_controller == "dqn":
		if human_dqn is None:
			raise SystemExit("--human-controller dqn requires --human-dqn.")
		_require_exists([human_dqn], "Human DQN")
	if args.yautja_controller == "dqn":
		if yautja_dqn is None:
			raise SystemExit("--yautja-controller dqn requires --yautja-dqn.")
		_require_exists([yautja_dqn], "Yautja DQN")
	if args.human_controller == "maddpg":
		if not human_maddpg_paths:
			raise SystemExit("--human-controller maddpg requires --human-maddpg.")
		_require_exists(human_maddpg_paths, "Human MADDPG")
	if args.yautja_controller == "maddpg":
		if not yautja_maddpg_paths:
			raise SystemExit("--yautja-controller maddpg requires --yautja-maddpg.")
		_require_exists(yautja_maddpg_paths, "Yautja MADDPG")

	human_dqn_agent = _make_dqn_agent(env, human_ids[0], human_dqn, args.device) if human_dqn else None
	yautja_dqn_agent = _make_dqn_agent(env, yautja_ids[0], yautja_dqn, args.device) if yautja_dqn else None
	human_maddpg_pool = [
		_make_maddpg_agent(env, path, args.device, args.batch_size, args.learn_step, args.memory_size)
		for path in human_maddpg_paths
	]
	yautja_maddpg_pool = [
		_make_maddpg_agent(env, path, args.device, args.batch_size, args.learn_step, args.memory_size)
		for path in yautja_maddpg_paths
	]

	results = []
	for episode in range(args.episodes):
		episode_seed = args.seed + episode if args.seed is not None else None
		observations, infos = env.reset(seed=episode_seed)
		episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}
		extracted_any = False

		human_maddpg_model = rng.choice(human_maddpg_pool) if human_maddpg_pool else None
		yautja_maddpg_model = rng.choice(yautja_maddpg_pool) if yautja_maddpg_pool else None

		for _ in range(args.max_steps):
			if not observations:
				break
			prev_agents = list(observations.keys())
			actions: Dict[str, int] = {}

			if args.human_controller == "dqn":
				for agent_id in prev_agents:
					if not agent_id.startswith("human"):
						continue
					actions[agent_id] = _coerce_int_action(human_dqn_agent.get_action(observations[agent_id], epsilon=0.0))
			else:
				h_actions, _ = human_maddpg_model.agent.get_action(obs=observations, infos=infos)
				h_actions = _extract_maddpg_actions(h_actions, human_maddpg_model.agent_ids)
				for agent_id in prev_agents:
					if agent_id.startswith("human") and agent_id in h_actions:
						actions[agent_id] = h_actions[agent_id]

			if args.yautja_controller == "dqn":
				for agent_id in prev_agents:
					if not agent_id.startswith("yautja"):
						continue
					actions[agent_id] = _coerce_int_action(yautja_dqn_agent.get_action(observations[agent_id], epsilon=0.0))
			else:
				y_actions, _ = yautja_maddpg_model.agent.get_action(obs=observations, infos=infos)
				y_actions = _extract_maddpg_actions(y_actions, yautja_maddpg_model.agent_ids)
				for agent_id in prev_agents:
					if agent_id.startswith("yautja") and agent_id in y_actions:
						actions[agent_id] = y_actions[agent_id]

			for agent_id in prev_agents:
				if agent_id not in actions:
					actions[agent_id] = 0

			observations, rewards, terminations, truncations, infos = env.step(actions)

			for agent_id, reward in rewards.items():
				episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + float(reward)

			if getattr(env, "last_extracted", []):
				extracted_any = True

			if all(terminations.get(agent_id, False) or truncations.get(agent_id, False) for agent_id in prev_agents):
				break

		human_reward, yautja_reward = _team_rewards(episode_rewards)
		results.append(
			{
				"human_reward": human_reward,
				"yautja_reward": yautja_reward,
				"extracted": extracted_any,
				"winner": _infer_winner(extracted_any, list(env.agents)),
			}
		)

	summary = _summarize(results)
	print("\nMatchup summary")
	print(f"  humans: {args.human_controller} ({len(human_maddpg_pool) if args.human_controller == 'maddpg' else 1} policy/policies)")
	print(f"  yautja: {args.yautja_controller} ({len(yautja_maddpg_pool) if args.yautja_controller == 'maddpg' else 1} policy/policies)")
	_print_summary(summary)

	if args.report_json:
		report_path = Path(args.report_json).resolve()
		report_path.parent.mkdir(parents=True, exist_ok=True)
		report = {
			"config": {
				"episodes": args.episodes,
				"max_steps": args.max_steps,
				"seed": args.seed,
				"human_controller": args.human_controller,
				"yautja_controller": args.yautja_controller,
				"human_dqn": str(human_dqn) if human_dqn else None,
				"yautja_dqn": str(yautja_dqn) if yautja_dqn else None,
				"human_maddpg": [str(path) for path in human_maddpg_paths],
				"yautja_maddpg": [str(path) for path in yautja_maddpg_paths],
			},
			"summary": summary,
		}
		report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
		print(f"\nSaved report to: {report_path}")

	env.close()


if __name__ == "__main__":
	main()
