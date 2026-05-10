from __future__ import annotations

from typing import Dict, Iterable, List


def apply_extraction_rewards(
	rewards: Dict[str, float],
	extracted_agents: Iterable[str],
	human_agents: List[str],
	extraction_reward: float,
	global_reward: float,
):
	extracted = list(extracted_agents)
	if not extracted:
		return

	for agent_id in extracted:
		rewards[agent_id] = rewards.get(agent_id, 0.0) + float(extraction_reward)

	if global_reward == 0.0:
		return

	for agent_id in human_agents:
		if agent_id in extracted:
			continue
		rewards[agent_id] = rewards.get(agent_id, 0.0) + float(global_reward)
