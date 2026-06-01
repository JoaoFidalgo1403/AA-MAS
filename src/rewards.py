from __future__ import annotations

from typing import Dict, Iterable, List


def apply_extraction_rewards(
	rewards: Dict[str, float],
	extracted_agents: Iterable[str],
	human_agents: List[str],
	extraction_reward: float,
	global_reward: float,
	yautja_agents: Iterable[str] = (),
	yautja_penalty: float = 0.0,
):
	extracted = list(extracted_agents)
	if not extracted:
		return

	for agent_id in extracted:
		rewards[agent_id] = rewards.get(agent_id, 0.0) + float(extraction_reward)

	# Zero-sum: every yautja loses `yautja_penalty` for each human that escapes.
	# This is what makes "1 extraction beats N kills" hold in the score comparison.
	if yautja_penalty != 0.0:
		for agent_id in yautja_agents:
			rewards[agent_id] = rewards.get(agent_id, 0.0) - float(yautja_penalty) * len(extracted)

	if global_reward == 0.0:
		return

	for agent_id in human_agents:
		if agent_id in extracted:
			continue
		rewards[agent_id] = rewards.get(agent_id, 0.0) + float(global_reward)
