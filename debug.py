"""Manual debug harness for step-by-step mechanics checks."""

from __future__ import annotations

import argparse
from typing import Dict

import numpy as np

from src.env import parallel_env


def _find_first_agent(agents, prefix):
	return next((agent for agent in agents if agent.startswith(prefix)), None)


def _count_nonzero(map_array: np.ndarray) -> int:
	return int(np.count_nonzero(map_array))


def run_debug(steps: int, seed: int | None):
	env = parallel_env(render_mode=None, seed=seed)
	observations, _ = env.reset(seed=seed)

	human_id = _find_first_agent(env.agents, "human")
	yautja_id = _find_first_agent(env.agents, "yautja")

	if human_id is None or yautja_id is None:
		print("No agents found for debug run.")
		return

	print(f"Agents: humans={len([a for a in env.agents if 'human' in a])}, yautja={len([a for a in env.agents if 'yautja' in a])}")
	print(f"Human attack actions: {sorted(env.HUMAN_ATTACK_ACTION_IDS)}")
	print(f"Yautja extra actions: plasma={env.PLASMA_ACTION_ID}, cloak={env.CLOAK_ACTION_ID}")

	for step in range(steps):
		actions: Dict[str, int] = {}
		for agent_id in env.agents:
			actions[agent_id] = 0

		# Step 0: provoke a noise event by making the human attack (only if noise enabled)
		if step == 0 and env.HUMAN_ATTACK_ACTION_IDS and getattr(env, "include_noise_map", False):
			actions[human_id] = next(iter(env.HUMAN_ATTACK_ACTION_IDS))

		# Step 1: Yautja cloaks
		if step == 1:
			actions[yautja_id] = env.CLOAK_ACTION_ID

		# Step 2: Yautja attempts to fire plasma (should break cloak)
		if step == 2:
			actions[yautja_id] = env.PLASMA_ACTION_ID

		observations, rewards, terminations, truncations, _ = env.step(actions)

		print(f"Step {step} rewards: human={rewards.get(human_id, 0.0):.2f}, yautja={rewards.get(yautja_id, 0.0):.2f}")

		y_obs = observations.get(yautja_id)
		if getattr(env, "include_noise_map", False) and isinstance(y_obs, dict) and "noise" in y_obs:
			noise_count = _count_nonzero(y_obs["noise"])
			print(f"  Noise map nonzero: {noise_count}")

		h_obs = observations.get(human_id)
		if isinstance(h_obs, dict) and "extraction" in h_obs:
			extraction_count = _count_nonzero(h_obs["extraction"])
			print(f"  Extraction map nonzero: {extraction_count}")

		# Visibility check: compute whether human vision contains the yautja
		human_pos = env._get_agent_position(human_id)
		y_pos = env._get_agent_position(yautja_id)
		if h_obs is not None and isinstance(h_obs, dict) and "vision" in h_obs and human_pos and y_pos:
			vision = h_obs["vision"]
			center = vision.shape[0] // 2
			r = center + (y_pos[0] - human_pos[0])
			c = center + (y_pos[1] - human_pos[1])
			seen = False
			if 0 <= r < vision.shape[0] and 0 <= c < vision.shape[1]:
				pix = vision[r, c]
				if hasattr(pix, "any"):
					seen = bool(pix.any())
				else:
					seen = bool(pix)
			print(f"  Human sees Yautja at relative pos (r={r},c={c}): {seen}")

		# HP / cloak checks: report cloak state and HP before/after plasma
		y_cloaked = yautja_id in env.cloaked_agents
		print(f"  Cloaked Yautja: {len(env.cloaked_agents)} (this agent cloaked={y_cloaked})")

		# Report yautja HP if available
		handle, local_idx = env._get_agent_handle_and_local_index(yautja_id)
		if handle is not None:
			try:
				hp_arr = env.env.get_agent_hp(handle)
				y_hp = int(hp_arr[int(local_idx)])
				print(f"  Yautja HP: {y_hp}")
			except Exception:
				pass



		if terminations.get(human_id) or truncations.get(human_id):
			print("Human terminated or truncated.")
			break

	env.close()


def main():
	parser = argparse.ArgumentParser(description="Debug Yautja vs Human mechanics")
	parser.add_argument("--steps", type=int, default=5)
	parser.add_argument("--seed", type=int, default=None)
	args = parser.parse_args()

	run_debug(args.steps, args.seed)


if __name__ == "__main__":
	main()