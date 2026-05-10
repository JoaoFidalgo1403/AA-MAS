"""Minimal smoke tests for the Yautja vs Human environment."""

from __future__ import annotations

import unittest

from src.env import parallel_env


class EnvSmokeTests(unittest.TestCase):
	def test_env_reset(self):
		env = parallel_env(render_mode=None, seed=123)
		observations, infos = env.reset(seed=123)
		self.assertTrue(isinstance(observations, dict))
		self.assertTrue(isinstance(infos, dict))
		self.assertGreater(len(env.agents), 0)
		env.close()

	def test_action_space_extensions(self):
		env = parallel_env(render_mode=None, seed=123)
		env.reset(seed=123)

		yautja = next((agent for agent in env.agents if agent.startswith("yautja")), None)
		human = next((agent for agent in env.agents if agent.startswith("human")), None)
		self.assertIsNotNone(yautja)
		self.assertIsNotNone(human)

		self.assertGreater(env.action_spaces[yautja].n, env.BASE_YAUTJA_ACTION_N - 1)
		self.assertGreater(len(env.HUMAN_ATTACK_ACTION_IDS), 0)
		env.close()


if __name__ == "__main__":
	unittest.main()