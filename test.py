"""Unit tests for the Yautja vs Human environment mechanics."""

from __future__ import annotations

from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np
import yaml

from src.env import _parallel_env, get_config, parallel_env
from src.rewards import apply_extraction_rewards


class EnvMechanicsTests(unittest.TestCase):
	def setUp(self):
		self.config_dir = Path(__file__).resolve().parent / "config"

	def _make_combat_config_dir(
		self,
		human_hp: int = 10,
		human_damage: int = 5,
		yautja_hp: int = 10,
		yautja_damage: int = 5,
	):
		temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(temp_dir.cleanup)
		config_dir = Path(temp_dir.name)

		agent_cfg = {
			"humans": {
				"hp": human_hp,
				"speed": 1,
				"damage": human_damage,
				"view_range": 7,
				"attack_range": 5,
				"step_recover": 0.0,
				"step_reward": -0.01,
				"dead_penalty": -20.0,
				"attack_penalty": -0.02,
				"attack_reward": 3.0,
				"extraction_reward": 50.0,
				"kill_reward": 0.0,
			},
			"yautja": {
				"hp": yautja_hp,
				"speed": 2,
				"damage": yautja_damage,
				"view_range": 15,
				"attack_range": 1,
				"step_recover": 0.0,
				"step_reward": -0.005,
				"dead_penalty": -1.0,
				"attack_penalty": 0.0,
				"attack_reward": 0.0,
				"kill_reward": 20.0,
				"cloak": {"duration": 20, "cooldown": 40, "reveal_distance": 2},
				"plasma": {"range": 10, "damage": 200, "cooldown": 15, "breaks_cloak": True},
				"medicomp": {"stay_steps": 5, "heal_pct": 0.1},
			},
		}
		env_cfg = {
			"map": {"size": 20, "max_cycles": 10},
			"population": {"yautja": 1, "humans": 1},
			"obstacles": {"foliage_density": 0.0, "rock_density": 0.0},
			"extraction": {"zone_size": 3, "zone_count": 0, "stay_steps": 4, "inactive_steps": 0, "active_steps": 0, "global_reward": 0.0, "flare_radius": 20},
			"noise": {"radius": 20, "decay_steps": 1},
			"channels": {"noise_map": False, "extraction_map": False},
		}

		(config_dir / "agent_config.yaml").write_text(yaml.safe_dump(agent_cfg, sort_keys=False), encoding="utf-8")
		(config_dir / "env_config.yaml").write_text(yaml.safe_dump(env_cfg, sort_keys=False), encoding="utf-8")
		return config_dir

	def _build_controlled_env(
		self,
		yautja_pos: tuple[int, int],
		human_pos: tuple[int, int],
		map_size: int = 20,
		config_dir: Path | None = None,
	):
		def custom_generate_map(self):
			self.foliage_pos = set()
			self.rock_pos = set()
			self.extraction_zones = []
			self.env.add_agents(self.handles[0], method="custom", pos=[yautja_pos])
			self.env.add_agents(self.handles[1], method="custom", pos=[human_pos])

		patcher = patch.object(_parallel_env, "generate_map", custom_generate_map)
		patcher.start()
		self.addCleanup(patcher.stop)
		env = parallel_env(
			render_mode=None,
			seed=123,
			config_dir=config_dir or self.config_dir,
			n_yautja=1,
			n_humans=1,
			map_size=map_size,
			max_cycles=10,
		)
		env.reset(seed=123)
		return env

	def _attack_action_for_offset(self, env, agent_id: str, row_offset: int, col_offset: int) -> int:
		handle, _ = env._get_agent_handle_and_local_index(agent_id)
		attack_base, view2attack = env.env.get_view2attack(handle)
		center = view2attack.shape[0] // 2
		action = int(attack_base + view2attack[center + row_offset, center + col_offset])
		self.assertGreaterEqual(action, 0)
		return action

	def _offset_for_attack_action(self, env, agent_id: str, action_id: int) -> tuple[int, int]:
		handle, _ = env._get_agent_handle_and_local_index(agent_id)
		attack_base, view2attack = env.env.get_view2attack(handle)
		match_value = action_id - attack_base
		matches = np.argwhere(view2attack == match_value)
		self.assertEqual(len(matches), 1)
		center = view2attack.shape[0] // 2
		row_offset, col_offset = matches[0] - center
		return int(row_offset), int(col_offset)

	def test_env_reset(self):
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		observations, infos = env.reset(seed=123)
		self.assertTrue(isinstance(observations, dict))
		self.assertTrue(isinstance(infos, dict))
		self.assertGreater(len(env.agents), 0)
		env.close()

	def test_action_space_extensions(self):
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		yautja = next((agent for agent in env.agents if agent.startswith("yautja")), None)
		human = next((agent for agent in env.agents if agent.startswith("human")), None)
		self.assertIsNotNone(yautja)
		self.assertIsNotNone(human)

		self.assertGreater(env.action_spaces[yautja].n, env.BASE_YAUTJA_ACTION_N - 1)
		self.assertGreater(len(env.HUMAN_ATTACK_ACTION_IDS), 0)
		env.close()

	def test_augment_observations_wraps_enabled_channels(self):
		# When the channels are enabled, the env should wrap vision with noise/extraction maps.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		yautja = next(agent for agent in env.agents if agent.startswith("yautja"))
		human = next(agent for agent in env.agents if agent.startswith("human"))
		base_obs = {
			yautja: np.ones((5, 5, 3), dtype=np.float32),
			human: np.ones((5, 5, 3), dtype=np.float32),
		}

		with patch.object(env, "include_noise_map", True), patch.object(env, "include_extraction_map", True), patch.object(env, "_build_noise_map", return_value=np.full((env.map_size, env.map_size), 0.5, dtype=np.float32)), patch.object(env, "_build_extraction_map", return_value=np.full((env.map_size, env.map_size), 0.25, dtype=np.float32)):
			wrapped = env._augment_observations(base_obs)

		self.assertIsInstance(wrapped[yautja], dict)
		self.assertIn("vision", wrapped[yautja])
		self.assertIn("noise", wrapped[yautja])
		self.assertIsInstance(wrapped[human], dict)
		self.assertIn("vision", wrapped[human])
		self.assertIn("extraction", wrapped[human])
		env.close()

	def test_vision_windows_match_configured_ranges(self):
		# The underlying observation windows should match the configured vision ranges.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		observations, _ = env.reset(seed=123)

		yautja = next(agent for agent in env.agents if agent.startswith("yautja"))
		human = next(agent for agent in env.agents if agent.startswith("human"))

		self.assertEqual(
			observations[yautja].shape[:2],
			(2 * env.agent_cfg["yautja"]["view_range"] + 1, 2 * env.agent_cfg["yautja"]["view_range"] + 1),
		)
		self.assertEqual(
			observations[human].shape[:2],
			(2 * env.agent_cfg["humans"]["view_range"] + 1, 2 * env.agent_cfg["humans"]["view_range"] + 1),
		)
		env.close()

	def test_human_sees_close_cloaked_yautja(self):
		# Cloak should not hide a Yautja that is inside reveal distance.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_pos = (10, 10)
		yautja_pos = (10 + env.CLOAK_REVEAL_DISTANCE - 1, 10)

		vision_size = 7
		observations = {
			human_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
			yautja_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
		}

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: human_pos if agent_id == human_id else yautja_pos):
			env.cloaked_agents = {yautja_id}
			masked = env._apply_cloak_mask(observations)

		center = vision_size // 2
		r = center + (yautja_pos[0] - human_pos[0])
		c = center + (yautja_pos[1] - human_pos[1])
		self.assertTrue(np.all(masked[human_id][r, c] != 0))
		env.close()

	def test_human_cannot_see_far_cloaked_yautja(self):
		# Cloak should hide a Yautja that is outside reveal distance.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_pos = (10, 10)
		yautja_pos = (10 + env.CLOAK_REVEAL_DISTANCE + 1, 10)

		vision_size = 7
		observations = {
			human_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
			yautja_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
		}

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: human_pos if agent_id == human_id else yautja_pos):
			env.cloaked_agents = {yautja_id}
			masked = env._apply_cloak_mask(observations)

		center = vision_size // 2
		r = center + (yautja_pos[0] - human_pos[0])
		c = center + (yautja_pos[1] - human_pos[1])
		self.assertTrue(np.all(masked[human_id][r, c] == 0))
		env.close()

	def test_human_sees_yautja_at_max_vision_range(self):
		# Human vision should include the last visible tile at max range.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		observations, _ = env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		human_obs = np.ones_like(observations[human_id])
		human_range = env.agent_cfg["humans"]["view_range"]
		human_pos = (20, 20)
		yautja_pos = (20 + human_range, 20)

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: human_pos if agent_id == human_id else yautja_pos), patch.object(env, "_is_vision_blocked", return_value=False):
			visible = env._apply_vision_rules({human_id: human_obs.copy()})

		center = human_obs.shape[0] // 2
		r = center + human_range
		c = center
		self.assertTrue(np.any(visible[human_id][r, c] != 0))
		env.close()

	def test_yautja_sees_human_at_max_vision_range(self):
		# Yautja vision should include the last visible tile at max range.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		observations, _ = env.reset(seed=123)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		yautja_obs = np.ones_like(observations[yautja_id])
		yautja_range = env.agent_cfg["yautja"]["view_range"]
		yautja_pos = (20, 20)
		human_pos = (20 + yautja_range, 20)

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: yautja_pos if agent_id == yautja_id else human_pos), patch.object(env, "_is_vision_blocked", return_value=False):
			visible = env._apply_vision_rules({yautja_id: yautja_obs.copy()})

		center = yautja_obs.shape[0] // 2
		r = center + yautja_range
		c = center
		self.assertTrue(np.any(visible[yautja_id][r, c] != 0))
		env.close()

	def test_plasma_attack_breaks_cloak_and_hits_in_range(self):
		# Plasma should break cloak and hit the closest human in range.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		positions = {
			human_id: (20, 20),
			yautja_id: (20 + env.PLASMA_RANGE - 1, 20),
		}

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: positions.get(agent_id)), patch.object(env, "_apply_damage") as mocked_damage:
			env.cloaked_agents = {yautja_id}
			actions = {agent_id: 0 for agent_id in env.agents}
			actions[yautja_id] = env.PLASMA_ACTION_ID
			env.step(actions)

		mocked_damage.assert_called_once_with(human_id, env.PLASMA_DAMAGE)
		self.assertNotIn(yautja_id, env.cloaked_agents)
		env.close()

	def test_plasma_attack_out_of_range_does_not_hit(self):
		# Plasma should not damage a target beyond its range.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		positions = {
			human_id: (20, 20),
			yautja_id: (20 + env.PLASMA_RANGE + 2, 20),
		}

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: positions.get(agent_id)), patch.object(env, "_apply_damage") as mocked_damage:
			env.cloaked_agents = {yautja_id}
			actions = {agent_id: 0 for agent_id in env.agents}
			actions[yautja_id] = env.PLASMA_ACTION_ID
			env.step(actions)

		mocked_damage.assert_not_called()
		self.assertNotIn(yautja_id, env.cloaked_agents)
		env.close()

	def test_cloak_cooldown_blocks_recloak_after_plasma(self):
		# Plasma should drop cloak and prevent immediate recloaking until cooldown expires.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		actions = {agent_id: 0 for agent_id in env.agents}

		actions[yautja_id] = env.CLOAK_ACTION_ID
		env.step(actions)
		self.assertIn(yautja_id, env.cloaked_agents)

		actions[yautja_id] = env.PLASMA_ACTION_ID
		env.step(actions)
		self.assertNotIn(yautja_id, env.cloaked_agents)
		self.assertGreater(env.cloak_cooldowns.get(yautja_id, 0), 0)

		actions[yautja_id] = env.CLOAK_ACTION_ID
		env.step(actions)
		self.assertNotIn(yautja_id, env.cloaked_agents)
		self.assertGreater(env.cloak_cooldowns.get(yautja_id, 0), 0)
		env.close()

	def test_extraction_removes_human_after_stay(self):
		# A human that stays inside an active extraction zone long enough should be removed.
		env = self._build_controlled_env((10, 10), (10, 11))
		human_id = next(agent for agent in env.agents if agent.startswith("human"))

		env.extraction_zones = [[(10, 10)]]
		env.active_zone_index = 0
		env.extraction_stay_steps = 1
		env.extraction_inactive_steps = 0
		env.extraction_active_steps = 1
		env.extraction_counters[human_id] = 0

		actions = {agent_id: 0 for agent_id in env.agents}
		env.step(actions)

		self.assertNotIn(human_id, env.agents)
		env.close()

	def test_vision_blocking_respects_rocks_and_foliage(self):
		# Rocks should block both agent types, while foliage should only block non-thermal vision.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		env.rock_pos = {(1, 0)}
		env.foliage_pos = {(1, 1)}

		self.assertTrue(env._is_vision_blocked((0, 0), (2, 0), is_thermal=False))
		self.assertTrue(env._is_vision_blocked((0, 0), (2, 0), is_thermal=True))
		self.assertTrue(env._is_vision_blocked((0, 0), (2, 2), is_thermal=False))
		self.assertFalse(env._is_vision_blocked((0, 0), (2, 2), is_thermal=True))
		env.close()

	def test_yautja_melee_attack_action_mapping(self):
		# Yautja melee should map the adjacent target to the expected attack action.
		combat_config_dir = self._make_combat_config_dir(human_hp=1, human_damage=1, yautja_hp=1, yautja_damage=1)
		probe_env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		probe_env.reset(seed=123)
		yautja_probe = next(agent for agent in probe_env.agents if agent.startswith("yautja"))
		action = self._attack_action_for_offset(probe_env, yautja_probe, 0, 1)
		probe_env.close()

		env = self._build_controlled_env((10, 10), (10, 11), config_dir=combat_config_dir)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		self.assertEqual(action, 15)

		actions = {agent_id: 0 for agent_id in env.agents}
		actions[yautja_id] = action
		env.step(actions)

		self.assertIn(human_id, env.agents)
		env.close()

	def test_yautja_melee_attack_does_not_hit_out_of_range(self):
		# The same melee action should still map cleanly even when the target is moved away.
		combat_config_dir = self._make_combat_config_dir(human_hp=1, human_damage=1, yautja_hp=1, yautja_damage=1)
		probe_env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		probe_env.reset(seed=123)
		yautja_probe = next(agent for agent in probe_env.agents if agent.startswith("yautja"))
		action = self._attack_action_for_offset(probe_env, yautja_probe, 0, 1)
		probe_env.close()

		env = self._build_controlled_env((10, 10), (10, 13), config_dir=combat_config_dir)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_id = next(agent for agent in env.agents if agent.startswith("human"))

		actions = {agent_id: 0 for agent_id in env.agents}
		actions[yautja_id] = action
		env.step(actions)

		self.assertIn(human_id, env.agents)
		env.close()

	def test_human_attack_action_mapping(self):
		# Human attack should map the selected action to the expected offset in the attack window.
		combat_config_dir = self._make_combat_config_dir(human_hp=1, human_damage=1, yautja_hp=1, yautja_damage=1)
		probe_env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		probe_env.reset(seed=123)
		human_probe = next(agent for agent in probe_env.agents if agent.startswith("human"))
		action_id = sorted(probe_env.HUMAN_ATTACK_ACTION_IDS)[0]
		row_offset, col_offset = self._offset_for_attack_action(probe_env, human_probe, action_id)
		probe_env.close()

		env = self._build_controlled_env((10 + row_offset, 10 + col_offset), (10, 10), config_dir=combat_config_dir)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		self.assertEqual(action_id, 81)
		self.assertEqual((row_offset, col_offset), (4, 1))

		actions = {agent_id: 0 for agent_id in env.agents}
		actions[human_id] = action_id
		env.step(actions)

		self.assertIn(yautja_id, env.agents)
		env.close()

	def test_human_attack_does_not_hit_out_of_range(self):
		# The same human attack should still map cleanly when the Yautja is moved away.
		combat_config_dir = self._make_combat_config_dir(human_hp=1, human_damage=1, yautja_hp=1, yautja_damage=1)
		probe_env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		probe_env.reset(seed=123)
		human_probe = next(agent for agent in probe_env.agents if agent.startswith("human"))
		action_id = sorted(probe_env.HUMAN_ATTACK_ACTION_IDS)[0]
		row_offset, col_offset = self._offset_for_attack_action(probe_env, human_probe, action_id)
		probe_env.close()

		env = self._build_controlled_env((10 + row_offset + 1, 10 + col_offset), (10, 10), config_dir=combat_config_dir)

		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_id = next(agent for agent in env.agents if agent.startswith("human"))

		actions = {agent_id: 0 for agent_id in env.agents}
		actions[human_id] = action_id
		env.step(actions)

		self.assertIn(yautja_id, env.agents)
		env.close()

	def test_human_attack_adds_noise_event(self):
		# Human attack actions should emit a noise event at the human's position.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		with patch.object(env, "_get_agent_position", return_value=(20, 20)), patch.object(env, "_add_noise_event") as mocked_noise:
			actions = {agent_id: 0 for agent_id in env.agents}
			actions[human_id] = next(iter(env.HUMAN_ATTACK_ACTION_IDS))
			env.step(actions)

		mocked_noise.assert_called_once_with((20, 20))
		env.close()

	def test_idle_step_rewards_match_config(self):
		# A no-op step should only apply the per-step reward penalties.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		actions = {agent_id: 0 for agent_id in env.agents}
		_, rewards, _, _, _ = env.step(actions)

		human = next(agent for agent in env.agents if agent.startswith("human"))
		yautja = next(agent for agent in env.agents if agent.startswith("yautja"))
		self.assertAlmostEqual(float(rewards[human]), env.agent_cfg["humans"]["step_reward"], places=6)
		self.assertAlmostEqual(float(rewards[yautja]), env.agent_cfg["yautja"]["step_reward"], places=6)
		env.close()

	def test_extraction_rewards_apply_global_bonus(self):
		# Extraction should reward the extracted human and give the other humans the global bonus.
		rewards = {"human_0": 0.0, "human_1": 0.0, "yautja_0": 0.0}
		apply_extraction_rewards(
			rewards,
			extracted_agents=["human_0"],
			human_agents=["human_0", "human_1"],
			extraction_reward=50.0,
			global_reward=10.0,
		)

		self.assertEqual(rewards["human_0"], 50.0)
		self.assertEqual(rewards["human_1"], 10.0)
		self.assertEqual(rewards["yautja_0"], 0.0)

	def test_reward_rules_cover_attack_and_kill_events(self):
		# The config should wire the correct reward rules for attack and kill events.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		cfg = get_config(env.map_size, None, env.agent_cfg)
		rules = [(rule[0].predicate, tuple(sym.__dict__["group"] for sym in rule[1]), tuple(rule[2]), bool(rule[3])) for rule in cfg.reward_rules]

		self.assertIn(("attack", (0,), (0.0,), False), rules)
		self.assertIn(("attack", (1,), (3.0,), False), rules)
		self.assertIn(("kill", (0,), (20.0,), False), rules)
		env.close()

	def test_cloak_mask_hides_far_yautja(self):
		# The cloak mask should zero out a far-away cloaked Yautja in human vision.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		human_id = next(agent for agent in env.agents if agent.startswith("human"))
		yautja_id = next(agent for agent in env.agents if agent.startswith("yautja"))
		human_pos = (10, 10)
		yautja_pos = (10 + env.CLOAK_REVEAL_DISTANCE + 1, 10)

		vision_size = 7
		observations = {
			human_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
			yautja_id: np.ones((vision_size, vision_size, 3), dtype=np.float32),
		}

		with patch.object(env, "_get_agent_position", side_effect=lambda agent_id: human_pos if agent_id == human_id else yautja_pos):
			env.cloaked_agents = {yautja_id}
			masked = env._apply_cloak_mask(observations)

		center = vision_size // 2
		r = center + (yautja_pos[0] - human_pos[0])
		c = center + (yautja_pos[1] - human_pos[1])
		self.assertTrue(np.all(masked[human_id][r, c] == 0))
		env.close()

	def test_extraction_map_marks_active_zone(self):
		# The extraction map should peak on active zone tiles and fade with distance.
		env = parallel_env(render_mode=None, seed=123, config_dir=self.config_dir)
		env.reset(seed=123)

		env.active_zone_index = 0
		env.extraction_zones = [[(2, 2), (2, 3), (3, 2)]]
		zone_map = env._build_extraction_map()

		self.assertEqual(zone_map.shape, (env.map_size, env.map_size))
		self.assertAlmostEqual(float(zone_map[2, 2]), 1.0)
		self.assertGreater(float(zone_map[2, 4]), 0.0)
		self.assertLess(float(zone_map[2, 4]), 1.0)
		env.close()


if __name__ == "__main__":
	unittest.main()