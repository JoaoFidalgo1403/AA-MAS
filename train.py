"""Train Yautja vs Human agents with AgileRL (DQN or Independent PPO)."""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

faulthandler.enable()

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


def _save_ippo(human_agent, yautja_agent, out_dir: str):
	"""Save both IPPO policies into out_dir (created if needed)."""
	os.makedirs(out_dir, exist_ok=True)
	human_agent.save_checkpoint(os.path.join(out_dir, "human_ippo.pt"))
	yautja_agent.save_checkpoint(os.path.join(out_dir, "yautja_ippo.pt"))


def _save_dqn(human_agent, yautja_agent, out_dir: str):
	"""Save both DQN policies into out_dir (created if needed)."""
	os.makedirs(out_dir, exist_ok=True)
	human_agent.save_checkpoint(os.path.join(out_dir, "human_dqn.pt"))
	yautja_agent.save_checkpoint(os.path.join(out_dir, "yautja_dqn.pt"))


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
	"""Convert a (possibly dict) observation to a (1, flat_dim) float32 tensor.
	NaN/inf are sanitized here so replay buffer never stores bad data."""
	flat = _flatten_obs(value)
	if not np.isfinite(flat).all():
		flat = np.nan_to_num(flat, nan=0.0, posinf=1.0, neginf=0.0)
	return torch.as_tensor(flat, dtype=torch.float32).unsqueeze(0)


def train_dqn(args):
	import torch._dynamo
	torch._dynamo.config.suppress_errors = True

	DQN, _, ReplayBuffer, _, default_progress_bar, _ = _import_agilerl()

	env = parallel_env(render_mode=None, seed=args.seed,
	                   map_size=getattr(args, "map_size", None),
	                   n_humans=getattr(args, "n_humans", None),
	                   n_yautja=getattr(args, "n_yautja", None))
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

	SHAPE_COEF        = float(getattr(args, "shape_coef", 25.0))
	KILL_BONUS        = float(getattr(args, "kill_bonus", 15.0))
	WHIFF_PENALTY     = float(getattr(args, "whiff_penalty", -0.2))
	STEP_REWARD_HUMAN  = float(getattr(args, "step_reward_human", -0.005))
	STEP_REWARD_YAUTJA = float(getattr(args, "step_reward_yautja", -0.05))
	move_bias         = float(getattr(args, "move_bias", 0.0))

	checkpoint_steps = sorted(getattr(args, "checkpoint_steps", None) or [])

	# Precompute move-action IDs for humans so biased exploration doesn't need
	# to recompute them every step. Attack action IDs come from the env itself
	# (already derived from the loaded config), so this stays in sync automatically.
	inner_env = env.unwrapped
	human_action_n  = env.action_spaces[human_ids[0]].n
	human_move_ids  = np.array(
		[a for a in range(human_action_n) if a not in inner_env.HUMAN_ATTACK_ACTION_IDS],
		dtype=np.int64,
	)
	yautja_action_n    = env.action_spaces[yautja_ids[0]].n
	yautja_melee_ids   = np.array(sorted(inner_env.YAUTJA_MELEE_ACTION_IDS), dtype=np.int64)
	yautja_attack_range = int(inner_env.agent_cfg["yautja"]["attack_range"])

	# Resume DQN weights if requested.
	resume_dir = getattr(args, "resume", None)
	if resume_dir:
		h_ckpt = os.path.join(resume_dir, "human_dqn.pt")
		y_ckpt = os.path.join(resume_dir, "yautja_dqn.pt")
		if not (os.path.exists(h_ckpt) and os.path.exists(y_ckpt)):
			raise SystemExit(f"--resume: expected human_dqn.pt and yautja_dqn.pt in {resume_dir}")
		human_agent.load_checkpoint(h_ckpt)
		yautja_agent.load_checkpoint(y_ckpt)
		print(f"▶ resumed DQN weights from {resume_dir}")

	total_steps = 0
	pbar = tqdm(total=args.episodes, desc="DQN episodes", unit="ep")

	for episode in range(args.episodes):
		obs, _ = env.reset()
		episode_rewards = {agent_id: 0.0 for agent_id in obs.keys()}
		prev_potential: Dict[str, float] = {}

		for step in range(args.max_steps):
			prev_obs = obs
			prev_agents = list(prev_obs.keys())

			epsilon = _epsilon_by_step(total_steps, args.eps_start, args.eps_end, args.eps_decay)
			actions: Dict[str, int] = {}
			for agent_id in prev_agents:
				agent = human_agent if agent_id.startswith("human") else yautja_agent
				flat_obs = _flatten_obs(prev_obs[agent_id])
				if not np.isfinite(flat_obs).all():
					flat_obs = np.nan_to_num(flat_obs, nan=0.0, posinf=1.0, neginf=0.0)
				if np.random.random() < epsilon:
					# Biased exploration for humans: move_bias fraction of random
					# actions are drawn only from movement IDs, avoiding the
					# attack-heavy uniform distribution that creates camp-and-fire.
					if agent_id.startswith("human") and move_bias > 0 and np.random.random() < move_bias:
						chosen = int(np.random.choice(human_move_ids))
					elif (
						agent_id.startswith("yautja")
						and len(yautja_melee_ids) > 0
						and np.random.random() < 0.5
					):
						# Bias half of yautja random steps toward melee attacks when a
						# human is within striking range — directional attacks are hard to
						# discover by chance, so without this the yautja idles next to a
						# human without attacking for the entire episode.
						y_pos = inner_env._get_agent_position(agent_id)
						in_range = y_pos is not None and any(
							np.linalg.norm(np.array(y_pos) - np.array(h_pos)) <= yautja_attack_range
							for h in prev_agents if h.startswith("human")
							for h_pos in [inner_env._get_agent_position(h)]
							if h_pos is not None
						)
						if in_range:
							chosen = int(np.random.choice(yautja_melee_ids))
						else:
							chosen = int(np.random.randint(yautja_action_n))
					else:
						chosen = int(np.random.randint(env.action_spaces[agent_id].n))
				else:
					chosen = int(np.asarray(agent.get_action(flat_obs, 0.0)).reshape(-1)[0])
				actions[agent_id] = chosen

			obs, rewards, terminations, truncations, _ = env.step(actions)

			map_size = inner_env.map_size

			for agent_id in prev_agents:
				done = bool(terminations.get(agent_id, False) or truncations.get(agent_id, False))
				next_obs = obs.get(agent_id, prev_obs[agent_id])

				reward = float(rewards.get(agent_id, 0.0))
				reward += STEP_REWARD_HUMAN if agent_id.startswith("human") else STEP_REWARD_YAUTJA
				try:
					phi = None
					if agent_id.startswith("human"):
						h_pos = inner_env._get_agent_position(agent_id)
						if h_pos is not None and inner_env.active_zone_index is not None and inner_env.extraction_zones:
							zone = inner_env.extraction_zones[inner_env.active_zone_index]
							centroid = np.mean(zone, axis=0)
							dist = np.linalg.norm(np.array(h_pos) - centroid)
							phi = max(0.0, (map_size - dist) / map_size)
					elif agent_id.startswith("yautja"):
						y_pos = inner_env._get_agent_position(agent_id)
						if y_pos is not None:
							h_positions = [inner_env._get_agent_position(h) for h in prev_agents if h.startswith("human")]
							h_positions = [p for p in h_positions if p is not None]
							if h_positions:
								min_dist = min(np.linalg.norm(np.array(y_pos) - np.array(h)) for h in h_positions)
								phi = 1.0 / (1.0 + min_dist)
					if phi is not None:
						reward += SHAPE_COEF * (phi - prev_potential.get(agent_id, phi))
						prev_potential[agent_id] = phi
				except Exception:
					pass

				# Kill bonus: mirrors the IPPO training loop — humans that terminated
				# without extracting were killed by the yautja.
				if agent_id.startswith("yautja"):
					killed = [
						h for h in actions
						if h.startswith("human")
						and terminations.get(h, False)
						and h not in getattr(inner_env, "last_extracted", [])
					]
					reward += KILL_BONUS * len(killed)

				# Whiff penalty: mirrors IPPO — penalise attacking when no yautja
				# is within range to discourage mindless shooting.
				elif agent_id.startswith("human"):
					try:
						if actions[agent_id] in inner_env.HUMAN_ATTACK_ACTION_IDS:
							h_pos = inner_env._get_agent_position(agent_id)
							atk_r = int(inner_env.agent_cfg["humans"]["attack_range"])
							y_near = h_pos is not None and any(
								(h_pos[0] - yp[0]) ** 2 + (h_pos[1] - yp[1]) ** 2 <= atk_r * atk_r
								for a in actions if a.startswith("yautja")
								for yp in [inner_env._get_agent_position(a)]
								if yp is not None
							)
							if not y_near:
								reward += WHIFF_PENALTY
					except Exception:
						pass

				if not np.isfinite(reward):
					reward = 0.0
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

			while checkpoint_steps and total_steps >= checkpoint_steps[0]:
				milestone = checkpoint_steps.pop(0)
				if args.save_dir:
					_save_dqn(human_agent, yautja_agent,
					          os.path.join(args.save_dir, f"step_{milestone}"))
					pbar.write(f"✓ checkpoint saved at {milestone} steps")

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

	if args.save_dir:
		_save_dqn(human_agent, yautja_agent, args.save_dir)


def train_ippo(args):
	"""Train independent PPO agents — single env, no vectorization."""
	from agilerl.algorithms.ppo import PPO
	from agilerl.utils.utils import default_progress_bar

	# Single env — avoids async worker crashes from AgileRL vectorized env
	env = parallel_env(render_mode=None, seed=args.seed,
	                   map_size=getattr(args, "map_size", None),
	                   n_humans=getattr(args, "n_humans", None),
	                   n_yautja=getattr(args, "n_yautja", None))
	obs, _ = env.reset(seed=args.seed)

	all_agent_ids         = list(env.possible_agents)
	human_ids, yautja_ids = _group_agent_ids(all_agent_ids)

	human_flat_space  = _flat_obs_space(env.observation_spaces[human_ids[0]])
	yautja_flat_space = _flat_obs_space(env.observation_spaces[yautja_ids[0]])

	net_config = _build_net_config()

	human_agent = PPO(
		observation_space=human_flat_space,
		action_space=env.action_spaces[human_ids[0]],
		net_config=net_config,
		batch_size=args.batch_size,
		lr=1e-4,
		gamma=0.99,
		gae_lambda=0.95,
		clip_coef=0.2,
		ent_coef=0.05,   # higher entropy → more exploration early on
		vf_coef=0.5,
		max_grad_norm=0.5,
		target_kl=None,
		update_epochs=4,
		share_encoders=False,
		device=args.device,
	)

	yautja_agent = PPO(
		observation_space=yautja_flat_space,
		action_space=env.action_spaces[yautja_ids[0]],
		net_config=net_config,
		batch_size=args.batch_size,
		lr=1e-4,
		gamma=0.99,
		gae_lambda=0.95,
		clip_coef=0.2,
		ent_coef=0.05,   # higher entropy → more exploration early on
		vf_coef=0.5,
		max_grad_norm=0.5,
		target_kl=None,
		update_epochs=4,
		share_encoders=False,
		device=args.device,
	)

	# Resume from a previous checkpoint dir — loads weights/optimizer so a finished
	# run can be extended. Note: the step counter restarts at 0, so --max-steps is
	# the number of ADDITIONAL steps to train, and milestones are relative to this run.
	resume_dir = getattr(args, "resume", None)
	if resume_dir:
		h_ckpt = os.path.join(resume_dir, "human_ippo.pt")
		y_ckpt = os.path.join(resume_dir, "yautja_ippo.pt")
		if not (os.path.isfile(h_ckpt) and os.path.isfile(y_ckpt)):
			raise SystemExit(f"--resume: expected human_ippo.pt and yautja_ippo.pt in {resume_dir}")
		human_agent.load_checkpoint(h_ckpt)
		yautja_agent.load_checkpoint(y_ckpt)
		print(f"▶ resumed weights from {resume_dir}")

	human_agent.set_training_mode(True)
	yautja_agent.set_training_mode(True)

	# Per-agent trajectory buffers
	obs_b      = {a: [] for a in all_agent_ids}
	action_b   = {a: [] for a in all_agent_ids}
	reward_b   = {a: [] for a in all_agent_ids}
	done_b     = {a: [] for a in all_agent_ids}
	value_b    = {a: [] for a in all_agent_ids}
	logprob_b  = {a: [] for a in all_agent_ids}
	next_obs_b = {a: [] for a in all_agent_ids}

	total_steps = 0
	pbar        = default_progress_bar(args.max_steps)

	# Potential-based shaping coefficient. Per-step progress reward is
	# SHAPE_COEF · (speed / map_size); at 25 on a 50-map that's ~0.5 per cell of
	# progress toward the goal — a strong dense gradient that bootstraps the sparse
	# terminal rewards (without which both sides just idle near spawn). It telescopes
	# (farm-proof) and is NOT applied in eval, so it doesn't pollute eval scores.
	SHAPE_COEF = float(getattr(args, "shape_coef", 25.0))

	# Training-only behaviour shaping (never applied in eval — keeps eval scores
	# on the clean zero-sum env rewards while still teaching these behaviours).
	KILL_BONUS         = float(getattr(args, "kill_bonus", 15.0))      # yautja: per human killed → commit to the kill
	WHIFF_PENALTY      = float(getattr(args, "whiff_penalty", -0.2))   # human: attacking with no yautja in range
	STEP_REWARD_HUMAN  = float(getattr(args, "step_reward_human", -0.005))
	STEP_REWARD_YAUTJA = float(getattr(args, "step_reward_yautja", -0.05))

	# Sorted list of step counts at which to snapshot policies (consumed as we pass them)
	checkpoint_steps = sorted(getattr(args, "checkpoint_steps", None) or [])

	while total_steps < args.max_steps:
		obs, _ = env.reset()
		active = set(env.agents)   # agents alive this episode
		prev_potential: Dict[str, float] = {}   # per-agent shaping potential, reset each episode

		while True:
			actions = {}

			for a_id in list(obs.keys()):
				if a_id not in active:
					continue

				raw_obs = obs[a_id]
				flat_obs = _flatten_obs(raw_obs)

				# Sanitize — dead agents can return nan obs from vectorized env
				if not np.isfinite(flat_obs).all():
					flat_obs = np.nan_to_num(flat_obs, nan=0.0, posinf=1.0, neginf=0.0)

				agent = human_agent if a_id.startswith("human") else yautja_agent
				action, log_prob, _, value = agent.get_action(flat_obs)

				raw_act      = int(action[0]) if isinstance(action, np.ndarray) else int(action)
				actions[a_id] = raw_act   # plain int for single env

				obs_b[a_id].append(flat_obs)
				action_b[a_id].append(raw_act)
				value_b[a_id].append(float(value) if not hasattr(value, "__len__") else float(value[0]))
				if hasattr(log_prob, "cpu"):
					lp = log_prob.cpu().detach().numpy().flatten()[0]
				else:
					lp = np.asarray(log_prob, dtype=np.float32).flatten()[0]
				logprob_b[a_id].append(float(lp))

			if not actions:
				break   # all agents dead

			next_obs, reward, termination, truncation, _ = env.step(actions)

			inner     = env.unwrapped
			map_size  = inner.map_size

			for a_id in list(actions.keys()):
				done = bool(termination.get(a_id, False) or truncation.get(a_id, False))
				r    = float(reward.get(a_id, 0.0))
				r   += STEP_REWARD_HUMAN if a_id.startswith("human") else STEP_REWARD_YAUTJA

				# ── Dense reward shaping (potential-based) ────────────────
				# phi ∈ [0, 1] is a proximity potential (1 = at the goal). The
				# reward is SHAPE_COEF · (phi_now − phi_prev), so it pays for
				# *progress* and telescopes to a small bounded total per episode
				# instead of accumulating like the old absolute-proximity term.
				try:
					phi = None
					if a_id.startswith("human"):
						h_pos = inner._get_agent_position(a_id)
						if h_pos is not None and inner.active_zone_index is not None and inner.extraction_zones:
							zone     = inner.extraction_zones[inner.active_zone_index]
							centroid = np.mean(zone, axis=0)
							dist     = np.linalg.norm(np.array(h_pos) - centroid)
							phi      = max(0.0, (map_size - dist) / map_size)   # 1 = at extraction zone

					elif a_id.startswith("yautja"):
						y_pos = inner._get_agent_position(a_id)
						if y_pos is not None:
							h_positions = [
								inner._get_agent_position(h)
								for h in env.agents if h.startswith("human")
							]
							h_positions = [p for p in h_positions if p is not None]
							if h_positions:
								min_dist = min(
									np.linalg.norm(np.array(y_pos) - np.array(h))
									for h in h_positions
								)
								phi = 1.0 / (1.0 + min_dist)

					if phi is not None:
						r += SHAPE_COEF * (phi - prev_potential.get(a_id, phi))
						prev_potential[a_id] = phi
				except Exception:
					pass
				# ─────────────────────────────────────────────────────────

				# ── Training-only behaviour shaping (NOT applied in eval, so it
				#    teaches commitment/discipline without polluting eval scores) ──
				try:
					if a_id.startswith("yautja"):
						# Kill bonus: humans that terminated this step but did NOT
						# extract were killed by the yautja. Rewarding this strongly
						# teaches it to commit to the kill instead of loitering near
						# the cluster (proximity shaping alone gives ~0 once close).
						killed = [
							h for h in actions
							if h.startswith("human")
							and termination.get(h, False)
							and h not in getattr(inner, "last_extracted", [])
						]
						r += KILL_BONUS * len(killed)

					elif a_id.startswith("human"):
						# Whiff penalty: attacking while no yautja is within attack
						# range wastes the turn (and keeps the human stationary).
						if actions[a_id] in inner.HUMAN_ATTACK_ACTION_IDS:
							h_pos = inner._get_agent_position(a_id)
							atk_r = int(inner.agent_cfg["humans"]["attack_range"])
							y_near = False
							if h_pos is not None:
								for y in actions:
									if not y.startswith("yautja"):
										continue
									y_pos = inner._get_agent_position(y)
									if y_pos is not None and (h_pos[0]-y_pos[0])**2 + (h_pos[1]-y_pos[1])**2 <= atk_r*atk_r:
										y_near = True
										break
							if not y_near:
								r += WHIFF_PENALTY   # negative
				except Exception:
					pass
				# ─────────────────────────────────────────────────────────

				reward_b[a_id].append(r)
				done_b[a_id].append(done)

				# next obs — fall back to current if agent just died
				if a_id in next_obs:
					n_obs = _flatten_obs(next_obs[a_id])
					if not np.isfinite(n_obs).all():
						n_obs = np.nan_to_num(n_obs, nan=0.0, posinf=1.0, neginf=0.0)
				else:
					n_obs = obs_b[a_id][-1]   # repeat last valid obs
				next_obs_b[a_id].append(n_obs)

				if done:
					active.discard(a_id)

			total_steps += 1
			pbar.update(1)
			obs = next_obs

			# Snapshot policies when crossing a requested step milestone
			while checkpoint_steps and total_steps >= checkpoint_steps[0]:
				milestone = checkpoint_steps.pop(0)
				if args.save_dir:
					_save_ippo(human_agent, yautja_agent,
					           os.path.join(args.save_dir, f"step_{milestone}"))
					pbar.write(f"✓ checkpoint saved at {milestone} steps")

			# Learn when any agent has accumulated enough steps — pass full batch at once
			for a_id in all_agent_ids:
				if len(obs_b[a_id]) < args.batch_size:
					continue

				agent = human_agent if a_id.startswith("human") else yautja_agent

				a_obs      = torch.tensor(np.array(obs_b[a_id],      dtype=np.float32), device=args.device)
				a_act      = torch.tensor(np.array(action_b[a_id],   dtype=np.int64).flatten(),  device=args.device)
				a_log      = torch.tensor(np.array(logprob_b[a_id],  dtype=np.float32).flatten(), device=args.device)
				a_rew      = torch.tensor(np.array(reward_b[a_id],   dtype=np.float32).flatten(), device=args.device)
				a_don      = torch.tensor(np.array(done_b[a_id],     dtype=np.float32).flatten(), device=args.device)
				a_val      = torch.tensor(np.array(value_b[a_id],    dtype=np.float32).flatten(), device=args.device)
				a_next_obs = torch.tensor(np.array([next_obs_b[a_id][-1]], dtype=np.float32), device=args.device)
				a_next_don = torch.tensor(0.0, device=args.device)

				experiences = (a_obs, a_act, a_log, a_rew, a_don, a_val, a_next_obs, a_next_don)
				agent.learn(experiences)

				# Clear buffer for this agent
				obs_b[a_id].clear()
				action_b[a_id].clear()
				reward_b[a_id].clear()
				done_b[a_id].clear()
				value_b[a_id].clear()
				logprob_b[a_id].clear()
				next_obs_b[a_id].clear()

			if total_steps >= args.max_steps or not active:
				break

	if args.save_dir:
		_save_ippo(human_agent, yautja_agent, args.save_dir)

	pbar.close()
	env.close()


def main():
	parser = argparse.ArgumentParser(description="Train Yautja vs Human agents with AgileRL")
	parser.add_argument("--algo", choices=["dqn", "ippo"], default="ippo")
	parser.add_argument("--human-algo", choices=["dqn", "ippo"], default=None)
	parser.add_argument("--yautja-algo", choices=["dqn", "ippo"], default=None)
	parser.add_argument("--episodes", type=int, default=75)
	parser.add_argument("--max-steps", type=int, default=500_000)  # minimum for meaningful convergence
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--num-envs", type=int, default=1)
	parser.add_argument("--batch-size", type=int, default=128)
	parser.add_argument("--memory-size", type=int, default=20_000)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--save-dir", type=str, default=None)
	parser.add_argument("--checkpoint-steps", type=lambda s: [int(x) for x in s.split(",") if x.strip()],
	                    default=[], help="Comma-separated step counts to snapshot policies, e.g. 500000,700000,850000,1000000")
	parser.add_argument("--shape-coef", type=float, default=12.0,
	                    help="Potential-based shaping strength (higher = stronger pull to objective; ~25 gives 0.5/cell on a 50-map)")
	parser.add_argument("--kill-bonus", type=float, default=5.0,
	                    help="Training-only yautja reward per human killed (teaches commitment; not in eval)")
	parser.add_argument("--whiff-penalty", type=float, default=-0.2,
	                    help="Training-only human penalty for attacking with no yautja in range (not in eval)")
	parser.add_argument("--step-reward-human", type=float, default=-0.005,
	                    help="Training-only per-step time pressure for humans (not in eval)")
	parser.add_argument("--step-reward-yautja", type=float, default=-0.05,
	                    help="Training-only per-step time pressure for yautja (not in eval)")
	parser.add_argument("--resume", type=str, default=None,
	                    help="Checkpoint dir (with human_ippo.pt + yautja_ippo.pt) to resume weights from; --max-steps is then ADDITIONAL steps")
	parser.add_argument("--log-csv", type=str, default=None,
	                    help="Write per-episode rewards (episode,total_steps,human_reward,yautja_reward) to this CSV for plotting the learning curve")
	parser.add_argument("--map-size", type=int, default=50,   help="Map size — smaller = faster interactions")
	parser.add_argument("--n-humans", type=int, default=10,    help="Number of human agents")
	parser.add_argument("--n-yautja", type=int, default=1,    help="Number of yautja agents")
	
	parser.add_argument("--eps-start", type=float, default=1.0)
	parser.add_argument("--eps-end", type=float, default=0.05)
	parser.add_argument("--eps-decay", type=float, default=25_000)
	parser.add_argument("--move-bias", type=float, default=0.0,
	                    help="DQN only: fraction of random-exploration steps that sample "
	                         "exclusively from movement actions (0=uniform, 1=always move "
	                         "when exploring). Reduces attack-heavy bias without altering "
	                         "the learned Q-function or eval policy.")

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