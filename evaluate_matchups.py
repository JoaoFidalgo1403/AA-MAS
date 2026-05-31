"""Evaluate mixed matchups between DQN baseline and IPPO checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch

from src.env import parallel_env
from src.logger import ExperimentLogger


def _import_agilerl():
	try:
		from agilerl.algorithms.dqn import DQN
		from agilerl.algorithms.ppo import PPO
	except Exception as exc:  # pragma: no cover - import guard only
		raise SystemExit(f"AgileRL import failed: {exc}") from exc

	return DQN, PPO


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


def _make_dqn_agent(env, agent_id: str, path: Path, device: str):
	DQN, PPO = _import_agilerl()
	agent = DQN(
		observation_space=env.observation_spaces[agent_id],
		action_space=env.action_spaces[agent_id],
		net_config=_build_net_config(),
		device=device,
	)
	_load_checkpoint(agent, path)
	agent.set_training_mode(False)
	return agent
def _coerce_int_action(value: Any) -> int:
	return int(np.asarray(value).reshape(-1)[0])


def _make_ippo_agent(env, agent_id: str, path: Path, device: str):
	DQN, PPO = _import_agilerl()
	agent = PPO(
		observation_space=env.observation_spaces[agent_id],
		action_space=env.action_spaces[agent_id],
		net_config=_build_net_config(),
		share_encoders=False,
		device=device,
	)
	_load_checkpoint(agent, path)
	agent.set_training_mode(False)
	return agent


def _resolve_paths(paths: Optional[Sequence[str]]) -> List[Path]:
	if not paths:
		return []
	return [Path(path).resolve() for path in paths]


def _require_exists(paths: Sequence[Path], label: str) -> None:
	for path in paths:
		if not path.exists():
			raise SystemExit(f"{label} checkpoint not found: {path}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate mixed DQN/IPPO matchups.")
	parser.add_argument("--episodes", type=int, default=20)
	parser.add_argument("--max-steps", type=int, default=1000)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--learn-step", type=int, default=5)
	parser.add_argument("--memory-size", type=int, default=50_000)
	parser.add_argument("--human-controller", choices=["dqn", "ippo"], default="dqn")
	parser.add_argument("--yautja-controller", choices=["dqn", "ippo"], default="dqn")
	parser.add_argument("--human-dqn", type=str, default=None, help="Path to human DQN checkpoint.")
	parser.add_argument("--yautja-dqn", type=str, default=None, help="Path to yautja DQN checkpoint.")
	parser.add_argument("--human-ippo", type=str, default=None, help="Path to human IPPO checkpoint.")
	parser.add_argument("--yautja-ippo", type=str, default=None, help="Path to yautja IPPO checkpoint.")
	parser.add_argument("--report-json", type=str, default=None, help="Optional JSON output path.")
	parser.add_argument("--log-csv", type=str, default=None, help="Optional CSV filename to append per-episode metrics.")
	parser.add_argument("--run-name", type=str, default=None, help="Optional run name to include in CSV logs.")
	parser.add_argument("--auto-matchups", action="store_true", help="Run all 4 controller matchups (dqn/ippo) if checkpoints provided.")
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
	human_ippo = Path(args.human_ippo).resolve() if args.human_ippo else None
	yautja_ippo = Path(args.yautja_ippo).resolve() if args.yautja_ippo else None

	if args.human_controller == "dqn":
		if human_dqn is None:
			raise SystemExit("--human-controller dqn requires --human-dqn.")
		_require_exists([human_dqn], "Human DQN")
	if args.yautja_controller == "dqn":
		if yautja_dqn is None:
			raise SystemExit("--yautja-controller dqn requires --yautja-dqn.")
		_require_exists([yautja_dqn], "Yautja DQN")
	if args.human_controller == "ippo":
		if human_ippo is None:
			raise SystemExit("--human-controller ippo requires --human-ippo.")
		_require_exists([human_ippo], "Human IPPO")
	if args.yautja_controller == "ippo":
		if yautja_ippo is None:
			raise SystemExit("--yautja-controller ippo requires --yautja-ippo.")
		_require_exists([yautja_ippo], "Yautja IPPO")

	human_dqn_agent = _make_dqn_agent(env, human_ids[0], human_dqn, args.device) if human_dqn else None
	yautja_dqn_agent = _make_dqn_agent(env, yautja_ids[0], yautja_dqn, args.device) if yautja_dqn else None
	human_ippo_agent = _make_ippo_agent(env, human_ids[0], human_ippo, args.device) if human_ippo else None
	yautja_ippo_agent = _make_ippo_agent(env, yautja_ids[0], yautja_ippo, args.device) if yautja_ippo else None

	# Ensure agent variables are present for chosen controllers (helps static analysis)
	if args.human_controller == "dqn":
		assert human_dqn_agent is not None, "human_dqn_agent missing"
	if args.human_controller == "ippo":
		assert human_ippo_agent is not None, "human_ippo_agent missing"
	if args.yautja_controller == "dqn":
		assert yautja_dqn_agent is not None, "yautja_dqn_agent missing"
	if args.yautja_controller == "ippo":
		assert yautja_ippo_agent is not None, "yautja_ippo_agent missing"

	# Optional per-episode CSV logging
	logger = None
	if args.log_csv:
		filename = args.log_csv
		run_name = args.run_name or f"{args.human_controller}_vs_{args.yautja_controller}_s{args.seed}"
		logger = ExperimentLogger(filename=filename, run_name=run_name)

	results = []
	for episode in range(args.episodes):
		episode_seed = args.seed + episode if args.seed is not None else None
		observations, infos = env.reset(seed=episode_seed)
		# Track initial alive humans for death accounting
		initial_humans = sum(1 for a in env.agents if a.startswith("human"))
		episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}
		extracted_any = False
		extraction_count_ep = 0
		survival_steps = 0

		# IPPO/DQN agents are single-policy per role here
		# IPPO/DQN agents are single-policy per role here
		human_ippo_model = human_ippo_agent
		yautja_ippo_model = yautja_ippo_agent

		# Local non-Optional refs for static analysis
		human_dqn_agent_local = cast(Any, human_dqn_agent)
		yautja_dqn_agent_local = cast(Any, yautja_dqn_agent)
		human_ippo_model_local = cast(Any, human_ippo_model)
		yautja_ippo_model_local = cast(Any, yautja_ippo_model)

		for _ in range(args.max_steps):
			if not observations:
				break
			prev_agents = list(observations.keys())
			actions: Dict[str, int] = {}

			if args.human_controller == "dqn":
				for agent_id in prev_agents:
					if not agent_id.startswith("human"):
						continue
					actions[agent_id] = _coerce_int_action(human_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
			else:
				# IPPO: independent PPO per-agent policy
				for agent_id in prev_agents:
					if not agent_id.startswith("human"):
						continue
					act, *_ = human_ippo_model_local.get_action(observations[agent_id])
					actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

			if args.yautja_controller == "dqn":
				for agent_id in prev_agents:
					if not agent_id.startswith("yautja"):
						continue
					actions[agent_id] = _coerce_int_action(yautja_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
			else:
				for agent_id in prev_agents:
					if not agent_id.startswith("yautja"):
						continue
					act, *_ = yautja_ippo_model_local.get_action(observations[agent_id])
					actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

			for agent_id in prev_agents:
				if agent_id not in actions:
					actions[agent_id] = 0

			observations, rewards, terminations, truncations, infos = env.step(actions)

			for agent_id, reward in rewards.items():
				episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + float(reward)

			# Count extractions this step (env.last_extracted is set by env.step())
			last_ex = getattr(env, "last_extracted", []) or []
			if last_ex:
				extracted_any = True
				extraction_count_ep += len(last_ex)

			survival_steps += 1

			if all(terminations.get(agent_id, False) or truncations.get(agent_id, False) for agent_id in prev_agents):
				break

		human_reward, yautja_reward = _team_rewards(episode_rewards)

		# Compute human deaths: removed humans minus extracted humans
		final_alive_humans = sum(1 for a in env.agents if a.startswith("human"))
		removed_humans = max(0, initial_humans - final_alive_humans)
		human_deaths = max(0, removed_humans - extraction_count_ep)

		results.append({
			"human_reward": human_reward,
			"yautja_reward": yautja_reward,
			"extracted": extracted_any,
			"winner": _infer_winner(extracted_any, list(env.agents)),
		})

		# Log per-episode metrics if requested
		rng = random.Random(args.seed)

		# Helper to run a single matchup given controller choices and model paths
		def _run_matchup(human_controller: str, yautja_controller: str,
			human_dqn_path: Optional[Path], yautja_dqn_path: Optional[Path],
			human_ippo_path: Optional[Path], yautja_ippo_path: Optional[Path],
			logger_base: Optional[str] = None, run_name_base: Optional[str] = None):
			"""Run episodes for one matchup and return the summary dict."""
			print(f"\nRunning matchup: humans={human_controller} vs yautja={yautja_controller}")
			env = parallel_env(render_mode=args.render_mode, seed=args.seed)
			env.reset(seed=args.seed)
			human_ids, yautja_ids = _group_agent_ids(env.agents)
			if not human_ids or not yautja_ids:
				raise SystemExit("Environment must include both human and yautja agents.")

			# Validate required checkpoints
			if human_controller == "dqn":
				if human_dqn_path is None:
					raise SystemExit("--human-controller dqn requires --human-dqn.")
				_require_exists([human_dqn_path], "Human DQN")
			if yautja_controller == "dqn":
				if yautja_dqn_path is None:
					raise SystemExit("--yautja-controller dqn requires --yautja-dqn.")
				_require_exists([yautja_dqn_path], "Yautja DQN")
			if human_controller == "ippo":
				if human_ippo_path is None:
					raise SystemExit("--human-controller ippo requires --human-ippo.")
				_require_exists([human_ippo_path], "Human IPPO")
			if yautja_controller == "ippo":
				if yautja_ippo_path is None:
					raise SystemExit("--yautja-controller ippo requires --yautja-ippo.")
				_require_exists([yautja_ippo_path], "Yautja IPPO")

			# Prepare agents / pools
			human_dqn_agent = _make_dqn_agent(env, human_ids[0], human_dqn_path, args.device) if human_dqn_path else None
			yautja_dqn_agent = _make_dqn_agent(env, yautja_ids[0], yautja_dqn_path, args.device) if yautja_dqn_path else None
			human_ippo_agent = _make_ippo_agent(env, human_ids[0], human_ippo_path, args.device) if human_ippo_path else None
			yautja_ippo_agent = _make_ippo_agent(env, yautja_ids[0], yautja_ippo_path, args.device) if yautja_ippo_path else None

			# Ensure agents exist for chosen controllers (static analysis)
			if human_controller == "dqn":
				assert human_dqn_agent is not None, "human_dqn_agent missing"
			if human_controller == "ippo":
				assert human_ippo_agent is not None, "human_ippo_agent missing"
			if yautja_controller == "dqn":
				assert yautja_dqn_agent is not None, "yautja_dqn_agent missing"
			if yautja_controller == "ippo":
				assert yautja_ippo_agent is not None, "yautja_ippo_agent missing"

			# Setup logger for this matchup
			logger = None
			if logger_base:
				# if logger_base is a directory, write per-matchup file
				log_path = Path(logger_base)
				if log_path.is_dir() or logger_base.endswith("/"):
					out_dir = str(log_path)
					filename = f"{human_controller}_vs_{yautja_controller}.csv"
				else:
					out_dir = str(log_path.parent)
					filename = log_path.name
				run_name = run_name_base or f"{human_controller}_vs_{yautja_controller}_s{args.seed}"
				logger = ExperimentLogger(filename=filename, run_name=run_name, output_dir=out_dir)

			# Run episodes
			results = []
			for episode in range(args.episodes):
				episode_seed = args.seed + episode if args.seed is not None else None
				observations, infos = env.reset(seed=episode_seed)
				# Track initial alive humans for death accounting
				initial_humans = sum(1 for a in env.agents if a.startswith("human"))
				episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}
				extracted_any = False
				extraction_count_ep = 0
				survival_steps = 0

				human_ippo_model = human_ippo_agent
				yautja_ippo_model = yautja_ippo_agent

				for _ in range(args.max_steps):
					if not observations:
						break
					prev_agents = list(observations.keys())
					actions: Dict[str, int] = {}

					if human_controller == "dqn":
						for agent_id in prev_agents:
							if not agent_id.startswith("human"):
								continue
							actions[agent_id] = _coerce_int_action(human_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
					else:
						for agent_id in prev_agents:
							if not agent_id.startswith("human"):
								continue
							act, *_ = human_ippo_model_local.get_action(observations[agent_id])
							actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

					if yautja_controller == "dqn":
						for agent_id in prev_agents:
							if not agent_id.startswith("yautja"):
								continue
							actions[agent_id] = _coerce_int_action(yautja_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
					else:
						for agent_id in prev_agents:
							if not agent_id.startswith("yautja"):
								continue
							act, *_ = yautja_ippo_model_local.get_action(observations[agent_id])
							actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

					for agent_id in prev_agents:
						if agent_id not in actions:
							actions[agent_id] = 0

					observations, rewards, terminations, truncations, infos = env.step(actions)

					for agent_id, reward in rewards.items():
						episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + float(reward)

					# Count extractions this step (env.last_extracted is set by env.step())
					last_ex = getattr(env, "last_extracted", []) or []
					if last_ex:
						extracted_any = True
						extraction_count_ep += len(last_ex)

					survival_steps += 1

					if all(terminations.get(agent_id, False) or truncations.get(agent_id, False) for agent_id in prev_agents):
						break

				human_reward, yautja_reward = _team_rewards(episode_rewards)

				# Compute human deaths: removed humans minus extracted humans
				final_alive_humans = sum(1 for a in env.agents if a.startswith("human"))
				removed_humans = max(0, initial_humans - final_alive_humans)
				human_deaths = max(0, removed_humans - extraction_count_ep)

				results.append({
					"human_reward": human_reward,
					"yautja_reward": yautja_reward,
					"extracted": extracted_any,
					"winner": _infer_winner(extracted_any, list(env.agents)),
				})

				# Log per-episode metrics if requested
				if logger:
					metrics = {
						"human_reward": human_reward,
						"yautja_reward": yautja_reward,
						"survival_steps": survival_steps,
						"extraction_count": extraction_count_ep,
						"human_deaths": human_deaths,
						"alliance_steps": 0,
					}
					logger.log_episode(episode + 1, metrics)

			# Close env and summarize
			env.close()
			summary = _summarize(results)
			print(f"\nMatchup summary: humans={human_controller} vs yautja={yautja_controller}")
			_print_summary(summary)
			return summary

		# If auto-matchups requested, iterate over the 4 combos
		all_summaries = {}
		if args.auto_matchups:
			combos = [("dqn", "dqn"), ("dqn", "ippo"), ("ippo", "dqn"), ("ippo", "ippo")]
			# Resolve raw paths once
			human_dqn = Path(args.human_dqn).resolve() if args.human_dqn else None
			yautja_dqn = Path(args.yautja_dqn).resolve() if args.yautja_dqn else None
			human_ippo = Path(args.human_ippo).resolve() if args.human_ippo else None
			yautja_ippo = Path(args.yautja_ippo).resolve() if args.yautja_ippo else None
			for h_ctrl, y_ctrl in combos:
				# Select appropriate path for this matchup
				human_dqn_path = human_dqn if h_ctrl == "dqn" else None
				yautja_dqn_path = yautja_dqn if y_ctrl == "dqn" else None
				human_ippo_path = human_ippo if h_ctrl == "ippo" else None
				yautja_ippo_path = yautja_ippo if y_ctrl == "ippo" else None
				# Determine logger base: if args.log_csv points to dir, pass it; else pass filename
				logger_base = args.log_csv
				run_name_base = args.run_name
				try:
					summary = _run_matchup(h_ctrl, y_ctrl, human_dqn_path, yautja_dqn_path, human_ippo_path, yautja_ippo_path, logger_base, run_name_base)
					all_summaries[f"{h_ctrl}_vs_{y_ctrl}"] = summary
				except SystemExit as exc:
					print(f"Skipping matchup {h_ctrl}_vs_{y_ctrl}: {exc}")

			# Write combined JSON report if requested
			if args.report_json:
				report_path = Path(args.report_json).resolve()
				report_path.parent.mkdir(parents=True, exist_ok=True)
				report = {"matchups": all_summaries}
				report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
			print(f"\nSaved combined report to: {args.report_json}")
			return

		# Non-auto path: fall back to single-matchup behavior
		env = parallel_env(render_mode=args.render_mode, seed=args.seed)
		env.reset(seed=args.seed)
		human_ids, yautja_ids = _group_agent_ids(env.agents)
		if not human_ids or not yautja_ids:
			raise SystemExit("Environment must include both human and yautja agents.")

		human_dqn = Path(args.human_dqn).resolve() if args.human_dqn else None
		yautja_dqn = Path(args.yautja_dqn).resolve() if args.yautja_dqn else None
		human_ippo = Path(args.human_ippo).resolve() if args.human_ippo else None
		yautja_ippo = Path(args.yautja_ippo).resolve() if args.yautja_ippo else None

		if args.human_controller == "dqn":
			if human_dqn is None:
				raise SystemExit("--human-controller dqn requires --human-dqn.")
			_require_exists([human_dqn], "Human DQN")
		if args.yautja_controller == "dqn":
			if yautja_dqn is None:
				raise SystemExit("--yautja-controller dqn requires --yautja-dqn.")
			_require_exists([yautja_dqn], "Yautja DQN")
		if args.human_controller == "ippo":
			if human_ippo is None:
				raise SystemExit("--human-controller ippo requires --human-ippo.")
			_require_exists([human_ippo], "Human IPPO")
		if args.yautja_controller == "ippo":
			if yautja_ippo is None:
				raise SystemExit("--yautja-controller ippo requires --yautja-ippo.")
			_require_exists([yautja_ippo], "Yautja IPPO")

		human_dqn_agent = _make_dqn_agent(env, human_ids[0], human_dqn, args.device) if human_dqn else None
		yautja_dqn_agent = _make_dqn_agent(env, yautja_ids[0], yautja_dqn, args.device) if yautja_dqn else None
		human_ippo_agent = _make_ippo_agent(env, human_ids[0], human_ippo, args.device) if human_ippo else None
		yautja_ippo_agent = _make_ippo_agent(env, yautja_ids[0], yautja_ippo, args.device) if yautja_ippo else None

		# Ensure agent variables exist for the selected controllers
		if args.human_controller == "dqn":
			assert human_dqn_agent is not None, "human_dqn_agent missing"
		if args.human_controller == "ippo":
			assert human_ippo_agent is not None, "human_ippo_agent missing"
		if args.yautja_controller == "dqn":
			assert yautja_dqn_agent is not None, "yautja_dqn_agent missing"
		if args.yautja_controller == "ippo":
			assert yautja_ippo_agent is not None, "yautja_ippo_agent missing"

		results = []
		for episode in range(args.episodes):
			episode_seed = args.seed + episode if args.seed is not None else None
			observations, infos = env.reset(seed=episode_seed)
			episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}
			extracted_any = False

			human_ippo_model = human_ippo_agent
			yautja_ippo_model = yautja_ippo_agent

			for _ in range(args.max_steps):
				if not observations:
					break
				prev_agents = list(observations.keys())
				actions: Dict[str, int] = {}
				if args.human_controller == "dqn":
					for agent_id in prev_agents:
						if not agent_id.startswith("human"):
							continue
						actions[agent_id] = _coerce_int_action(human_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
					else:
						for agent_id in prev_agents:
							if not agent_id.startswith("human"):
								continue
							act, *_ = human_ippo_model_local.get_action(observations[agent_id])
							actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

				if args.yautja_controller == "dqn":
					for agent_id in prev_agents:
						if not agent_id.startswith("yautja"):
							continue
						actions[agent_id] = _coerce_int_action(yautja_dqn_agent_local.get_action(observations[agent_id], epsilon=0.0))
					else:
						for agent_id in prev_agents:
							if not agent_id.startswith("yautja"):
								continue
							act, *_ = yautja_ippo_model_local.get_action(observations[agent_id])
							actions[agent_id] = int(np.asarray(act).reshape(-1)[0])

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
		results.append({
			"human_reward": human_reward,
			"yautja_reward": yautja_reward,
			"extracted": extracted_any,
			"winner": _infer_winner(extracted_any, list(env.agents)),
		})

		summary = _summarize(results)
		print("\nMatchup summary")
		print(f"  humans: {args.human_controller} ({1 if args.human_controller in ['dqn','ippo'] else 0} policy/policies)")
		print(f"  yautja: {args.yautja_controller} ({1 if args.yautja_controller in ['dqn','ippo'] else 0} policy/policies)")
		_print_summary(summary)
