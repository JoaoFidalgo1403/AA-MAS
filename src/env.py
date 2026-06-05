import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from gymnasium import spaces
from gymnasium.utils import EzPickle
import magent2
from magent2.environments.magent_env import magent_parallel_env

from .rewards import apply_extraction_rewards

import pygame

RENDER_COLORS = {
	"background":     ( 20,  20,  20),
	"foliage":        ( 34,  85,  34),
	"rock":           ( 90,  80,  70),
	"human":          ( 50, 130, 255),
	"yautja":         (220,  50,  50),
	"yautja_cloaked": ( 80,  80, 200),
	"extraction_off": ( 60,  60,  60),
	"extraction_on":  (255, 220,   0),
	"flash_shot":     (255, 230,  40),
	"flash_hit":      (255,  60,  60),
	"flash_melee":    (255, 140,   0),
	"plasma_aoe":     (255, 230,  40),
	"plasma_center":  (255, 140,   0),
}

RENDER_CELL_SIZE = 8
RENDER_FPS       = 30
RENDER_BANNER_H  = 30


DEFAULT_AGENT_CONFIG = {
	"humans": {
		"hp": 80,
		"speed": 1,
		"damage": 20,
		"view_range": 4,
		"attack_range": 3,
		"step_recover": 0.0,
		"step_reward": 0.0,
		"dead_penalty": -5.0,
		"attack_penalty": 0.0,
		"attack_reward": 0.2,
		"extraction_reward": 5.0,
		"kill_reward": 20.0,
	},
	"yautja": {
		"hp": 100,
		"speed": 2,
		"damage": 80,
		"view_range": 7,
		"attack_range": 1,
		"step_recover": 0.0,
		"step_reward": 0.0,
		"dead_penalty": -20.0,
		"attack_penalty": 0.0,
		"attack_reward": 0.2,
		"kill_reward": 5.0,
		"tracking_range": 50,
		"cloak": {"duration": 20, "cooldown": 40, "reveal_distance": 2},
		"plasma": {"range": 4, "damage": 40, "cooldown": 100, "breaks_cloak": True},
		"medicomp": {"stay_steps": 5, "heal_pct": 0.1},
	},
}

DEFAULT_ENV_CONFIG = {
	"map": {"size": 50, "max_cycles": 1000},
	"population": {"yautja": 1, "humans": 10},
	"obstacles": {"foliage_density": 0.05, "rock_density": 0.025},
	"extraction": {
		"zone_size": 3,
		"zone_count": 1,
		"stay_steps": 1,
		"inactive_steps": 0,
		"active_steps": 250,
		"global_reward": 0.0,
		"flare_radius": 20,
	},
	"noise": {"radius": 20, "decay_steps": 12},
	"channels": {"noise_map": True, "extraction_map": True},
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
	"""Recursively merge `updates` into `base` in place, descending into nested dicts."""
	for key, value in updates.items():
		if isinstance(value, dict) and isinstance(base.get(key), dict):
			base[key] = _deep_update(base[key], value)
		else:
			base[key] = value
	return base


def _load_yaml(path: Path) -> Dict[str, Any]:
	"""Load a YAML file and return its parsed contents, or {} if the file doesn't exist."""
	if not path.exists():
		return {}
	with path.open("r", encoding="utf-8") as handle:
		data = yaml.safe_load(handle) or {}
	return data


def _load_configs(config_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
	"""Load agent and env configs by deep-merging YAML files onto the hardcoded defaults."""
	if config_dir is None:
		config_dir = Path(__file__).resolve().parents[1] / "config"
	agent_cfg = _deep_update(copy.deepcopy(DEFAULT_AGENT_CONFIG), _load_yaml(config_dir / "agent_config.yaml"))
	env_cfg = _deep_update(copy.deepcopy(DEFAULT_ENV_CONFIG), _load_yaml(config_dir / "env_config.yaml"))
	return agent_cfg, env_cfg


def parallel_env(
	n_yautja: Optional[int] = None,
	n_humans: Optional[int] = None,
	map_size: Optional[int] = None,
	max_cycles: Optional[int] = None,
	render_mode: Optional[str] = None,
	seed: Optional[int] = None,
	config_dir: Optional[Path] = None,
	clean_rewards: bool = False,
):
	"""Return a parallel-API (PettingZoo) instance of the environment."""
	return _parallel_env(
		n_yautja=n_yautja,
		n_humans=n_humans,
		map_size=map_size,
		max_cycles=max_cycles,
		render_mode=render_mode,
		seed=seed,
		config_dir=config_dir,
		clean_rewards=clean_rewards,
	)

def get_config(map_size: int, seed: Optional[int], agent_cfg: Dict[str, Any]) -> magent2.gridworld.Config:
	"""Build the MAgent2 gridworld config for both agent types and their reward rules."""
	gw = magent2.gridworld
	cfg = gw.Config()
	cfg.set({"map_width": map_size, "map_height": map_size})
	if seed is not None:
		cfg.set({"seed": seed})

	yautja_cfg = agent_cfg["yautja"]
	human_cfg = agent_cfg["humans"]

	yautja_opts = {
		"hp": yautja_cfg["hp"],
		"speed": yautja_cfg["speed"],
		"damage": yautja_cfg["damage"],
		"step_recover": yautja_cfg["step_recover"],
		"view_range": gw.CircleRange(int(yautja_cfg["view_range"])),
		"attack_range": gw.CircleRange(int(yautja_cfg["attack_range"])),
		"step_reward": yautja_cfg["step_reward"],
		"dead_penalty": yautja_cfg["dead_penalty"],
		"attack_penalty": yautja_cfg["attack_penalty"],
	}

	human_opts = {
		"hp": human_cfg["hp"],
		"speed": human_cfg["speed"],
		"damage": human_cfg["damage"],
		"step_recover": human_cfg["step_recover"],
		"view_range": gw.CircleRange(int(human_cfg["view_range"])),
		"attack_range": gw.CircleRange(int(human_cfg["attack_range"])),
		"step_reward": human_cfg["step_reward"],
		"dead_penalty": human_cfg["dead_penalty"],
		"attack_penalty": human_cfg["attack_penalty"],
	}

	yautja_type = cfg.register_agent_type("yautja", yautja_opts)
	human_type = cfg.register_agent_type("human", human_opts)

	g_yautja = cfg.add_group(yautja_type)
	g_human = cfg.add_group(human_type)

	y_sym = gw.AgentSymbol(g_yautja, index="any")
	h_sym = gw.AgentSymbol(g_human, index="any")

	cfg.add_reward_rule(gw.Event(y_sym, "attack", h_sym), receiver=y_sym, value=yautja_cfg["attack_reward"])
	cfg.add_reward_rule(gw.Event(h_sym, "attack", y_sym), receiver=h_sym, value=human_cfg["attack_reward"])
	if yautja_cfg.get("kill_reward", 0.0):
		cfg.add_reward_rule(gw.Event(y_sym, "kill", h_sym), receiver=y_sym, value=yautja_cfg["kill_reward"])
	if human_cfg.get("kill_reward", 0.0):
		cfg.add_reward_rule(gw.Event(h_sym, "kill", y_sym), receiver=h_sym, value=human_cfg["kill_reward"])

	return cfg


class _parallel_env(magent_parallel_env, EzPickle):
	"""PettingZoo parallel environment implementing the Yautja vs Humans scenario."""

	def __init__(
		self,
		n_yautja: Optional[int],
		n_humans: Optional[int],
		map_size: Optional[int],
		max_cycles: Optional[int],
		render_mode: Optional[str],
		seed: Optional[int],
		config_dir: Optional[Path],
		clean_rewards: bool = False,
	):
		self.agent_cfg, self.env_cfg = _load_configs(config_dir)
		
		self.clean_rewards = bool(clean_rewards)
		if self.clean_rewards:
			for role in ("humans", "yautja"):
				self.agent_cfg[role]["attack_reward"] = 0.0
				self.agent_cfg[role]["step_reward"] = 0.0

		# Provide Gymnasium-style metadata for wrappers expecting it
		# AsyncPettingZooVecEnv looks for `env.metadata` or `env.unwrapped.metadata`.
		self.metadata = {"render_modes": ["human", None]}

		population = self.env_cfg["population"]
		map_cfg = self.env_cfg["map"]

		self.n_yautja = int(n_yautja if n_yautja is not None else population["yautja"])
		self.n_humans = int(n_humans if n_humans is not None else population["humans"])
		self.map_size = int(map_size if map_size is not None else map_cfg["size"])
		self.max_cycles = int(max_cycles if max_cycles is not None else map_cfg["max_cycles"])
		self.seed_value = seed
		
		self._render_surface = None
		self._render_clock   = None
		self._render_font    = None

		EzPickle.__init__(
			self,
			n_yautja,
			n_humans,
			map_size,
			max_cycles,
			render_mode,
			seed,
			config_dir,
			clean_rewards,
		)

		self.rng = np.random.default_rng(seed)

		# Some sanity check for config values that would break some assumptions and cause silent bugs/crashes in C++
		for role, cfg in [("humans", self.agent_cfg["humans"]),
		                  ("yautja", self.agent_cfg["yautja"])]:
			vr = int(cfg["view_range"])
			win = 2 * vr + 1
			if win > self.map_size:
				raise ValueError(
					f"{role} view_range={vr} → observation window {win}×{win} exceeds "
					f"map_size={self.map_size}. Reduce view_range to ≤{(self.map_size - 1) // 2} "
					f"or increase map_size to ≥{win}."
				)
		cell = self.map_size // 3
		max_human_slots = (cell - 1) ** 2  # spawn area: (1..cell-1)²
		if self.n_humans > max_human_slots:
			raise ValueError(
				f"n_humans={self.n_humans} exceeds available spawn slots={max_human_slots} "
				f"in the top-left cell (map_size={self.map_size}). "
				f"Reduce n_humans or increase map_size."
			)
		config = get_config(self.map_size, seed, self.agent_cfg)
		env = magent2.GridWorld(config)

		reward_vals = np.array([
			self.agent_cfg["humans"]["attack_reward"],
			self.agent_cfg["yautja"]["attack_reward"],
			self.agent_cfg["humans"]["extraction_reward"],
			self.agent_cfg["yautja"]["kill_reward"],
		])
		reward_range = [float(reward_vals[reward_vals < 0].sum()), float(reward_vals[reward_vals > 0].sum())]

		self.NOISE_RADIUS = int(self.env_cfg["noise"]["radius"])
		self.NOISE_DECAY = int(self.env_cfg["noise"].get("decay_steps", 1))
		self.NOISE_VECTOR_SLOTS = self.n_humans  # one (x,y) slot per potential human shooter
		self.include_noise_map = bool(self.env_cfg["channels"].get("noise_map", True))
		self.include_extraction_map = bool(self.env_cfg["channels"].get("extraction_map", True))

		yautja_cfg = self.agent_cfg["yautja"]
		self.CLOAK_DURATION = int(yautja_cfg["cloak"]["duration"])
		self.CLOAK_COOLDOWN_MAX = int(yautja_cfg["cloak"]["cooldown"])
		self.CLOAK_REVEAL_DISTANCE = int(yautja_cfg["cloak"]["reveal_distance"])
		self.PLASMA_RANGE = int(yautja_cfg["plasma"]["range"])
		self.PLASMA_DAMAGE = int(yautja_cfg["plasma"]["damage"])
		self.PLASMA_COOLDOWN_MAX = int(yautja_cfg["plasma"]["cooldown"])
		self.PLASMA_BREAKS_CLOAK = bool(yautja_cfg["plasma"]["breaks_cloak"])
		self.MEDICOMP_STEPS = int(yautja_cfg["medicomp"]["stay_steps"])
		self.MEDICOMP_HEAL_PCT = float(yautja_cfg["medicomp"]["heal_pct"])

		self.extraction_cfg = self.env_cfg["extraction"]
		self.zone_size = int(self.extraction_cfg["zone_size"])
		self.zone_count = int(self.extraction_cfg["zone_count"])
		self.extraction_stay_steps = int(self.extraction_cfg["stay_steps"])
		self.extraction_inactive_steps = int(self.extraction_cfg["inactive_steps"])
		self.extraction_active_steps = int(self.extraction_cfg["active_steps"])
		self.extraction_global_reward = float(self.extraction_cfg["global_reward"])

		self.foliage_pos: set[Tuple[int, int]] = set()
		self.rock_pos: set[Tuple[int, int]] = set()
		self.extraction_zones: List[List[Tuple[int, int]]] = []
		self.active_zone_index: Optional[int] = None
		# Agents killed by plasma that are still alive in C++ (remove_agents API absent).
		# Tracked persistently so the render and step logic can exclude them.
		self._zombie_agents: set = set()

		# Per-step position cache: positions are queried dozens of times per step
		# (vision, cloak, noise, extraction, reward shaping). Caching one bulk query
		# per handle turns those into dict lookups. Refreshed at reset, at the start
		# of step (pre-move), and right after the native step (post-move).
		self._pos_cache: Optional[Dict[str, Tuple[int, int]]] = None

		self.noise_events: List[Dict[str, Any]] = []
		self.cloaked_agents: set[str] = set()
		self.cloak_timers: Dict[str, int] = {}
		self.cloak_cooldowns: Dict[str, int] = {}
		self.plasma_cooldowns: Dict[str, int] = {}
		self.medicomp_stay: Dict[str, int] = {}
		self.extraction_counters: Dict[str, int] = {}
		self.last_extracted = []
		self.elapsed_steps = 0
		self._agent_flash_effects: Dict[str, Dict[str, Any]] = {}
		self._cell_flash_effects: List[Dict[str, Any]] = []

		names = ["yautja", "human"]
		super().__init__(
			env,
			env.get_handles(),
			names,
			self.map_size,
			self.max_cycles,
			reward_range,
			False,        # minimap_mode
			False,        # extra_features
			render_mode,
		)

		yautja_agent = next((agent for agent in self.agents if "yautja" in agent), None)
		human_agent = next((agent for agent in self.agents if "human" in agent), None)

		if yautja_agent is not None:
			base_space = self.action_spaces[yautja_agent]
			self.BASE_YAUTJA_ACTION_N = base_space.n
			self.PLASMA_ACTION_ID = self.BASE_YAUTJA_ACTION_N
			self.CLOAK_ACTION_ID = self.BASE_YAUTJA_ACTION_N + 1
			for agent in self.agents:
				if "yautja" in agent:
					self.action_spaces[agent] = spaces.Discrete(self.BASE_YAUTJA_ACTION_N + 2)

			# Melee attack action IDs (moves first, then attacks from MAgent2 convention)
			yautja_speed     = int(self.agent_cfg["yautja"]["speed"])
			yautja_atk_range = int(self.agent_cfg["yautja"]["attack_range"])
			n_move_actions = sum(
				1
				for dx in range(-yautja_speed, yautja_speed + 1)
				for dy in range(-yautja_speed, yautja_speed + 1)
				if dx * dx + dy * dy <= yautja_speed * yautja_speed
			)
			n_attack_actions = sum(
				1
				for dx in range(-yautja_atk_range, yautja_atk_range + 1)
				for dy in range(-yautja_atk_range, yautja_atk_range + 1)
				if dx * dx + dy * dy <= yautja_atk_range * yautja_atk_range
			) - 1  # Exclude the "attack self" action at (0, 0)
			self.YAUTJA_MELEE_ACTION_IDS = set(range(n_move_actions, n_move_actions + n_attack_actions))
		else:
			self.BASE_YAUTJA_ACTION_N = 0
			self.PLASMA_ACTION_ID = 0
			self.CLOAK_ACTION_ID = 0
			self.YAUTJA_MELEE_ACTION_IDS = set()

		if human_agent is not None:
			self.HUMAN_BASE_ACTION_N = self.action_spaces[human_agent].n
			human_speed     = int(self.agent_cfg["humans"]["speed"])
			human_atk_range = int(self.agent_cfg["humans"]["attack_range"])
			
			n_move_actions = sum(
				1
				for dx in range(-human_speed, human_speed + 1)
				for dy in range(-human_speed, human_speed + 1)
				if dx * dx + dy * dy <= human_speed * human_speed
			)
			n_attack_actions = sum(
				1
				for dx in range(-human_atk_range, human_atk_range + 1)
				for dy in range(-human_atk_range, human_atk_range + 1)
				if dx * dx + dy * dy <= human_atk_range * human_atk_range
			) - 1  # Exclude the "attack self" action at (0, 0)
			self.HUMAN_ATTACK_ACTION_IDS = set(range(n_move_actions, n_move_actions + n_attack_actions))
		else:
			self.HUMAN_BASE_ACTION_N = 0
			self.HUMAN_ATTACK_ACTION_IDS = set()

		# Yautja obs space: vision + optional noise vector + prey_target direction.
		# prey_target mirrors humans' extraction_target: without a goal-pointer the
		#  yautja is blind to its prey outside vision range and cannot learn to pursue.
		if yautja_agent is not None:
			self.YAUTJA_TRACKING_RANGE = float(self.agent_cfg["yautja"].get("tracking_range", self.map_size))
			for agent in self.agents:
				if "yautja" in agent:
					obs_d: Dict[str, spaces.Space] = {"vision": self.observation_spaces[agent]}
					if self.include_noise_map:
						obs_d["noise"] = spaces.Box(
							low=-1.0, high=1.0,
							shape=(self.NOISE_VECTOR_SLOTS * 2,), # (x,y) pairs for each potential human shooter
							dtype=np.float32,
						)
					obs_d["prey_target"] = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) # One (x,y) vector pointing towards the closest human within tracking range
					self.observation_spaces[agent] = spaces.Dict(obs_d)
		else:
			self.YAUTJA_TRACKING_RANGE = 0.0

		# Human extraction observation: relative direction to zone center
		if human_agent is not None and self.include_extraction_map:
			extraction_target_space = spaces.Box(
				low=-1.0,
				high=1.0,
				shape=(2,), # One (x,y) vector pointing towards the center of the extraction zone
				dtype=np.float32,
			)
			for agent in self.agents:
				if "human" in agent:
					self.observation_spaces[agent] = spaces.Dict({
						"vision": self.observation_spaces[agent],
						"extraction_target": extraction_target_space,
					})

	# Useless Optional stuff, it's just because the Gymnasium API requires it in the signature.
	def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
		"""Reset to a new episode, reinitialise all trackers, and return the first observations."""
		if seed is not None:
			self.rng = np.random.default_rng(seed)
			self.seed_value = seed

		# This is just defensive, because some MAgent2 version returned '(observations, infos)' and the current one returns 'observations' only.
		reset_result = super().reset(seed=seed, options=options)
		if isinstance(reset_result, tuple) and len(reset_result) == 2:
			observations, infos = reset_result
		else:
			observations = reset_result
			infos = {agent: {} for agent in self.agents}

		# The base class sets team_sizes BEFORE calling generate_map(), so it reads
		# zero agents and stores [0, 0].  Re-sync now that generate_map() has run.
		# Without this, the first set_action() call after every reset passes an empty
		# array to MAgent2's C++ layer, causing a buffer overread that silently
		# corrupts memory and produces a segfault hundreds of steps later.
		self.team_sizes = [self.env.get_num(handle) for handle in self.handles]

		# Cleanup
		self._refresh_pos_cache()
		self.cloaked_agents.clear()
		self.cloak_timers.clear()
		self.cloak_cooldowns.clear()
		self.plasma_cooldowns.clear()
		self.medicomp_stay.clear()
		self.extraction_counters = {agent: 0 for agent in self.agents if "human" in agent}
		self.last_extracted = []
		self.noise_events.clear()
		self.active_zone_index = None
		self.elapsed_steps = 0
		self._zombie_agents.clear()
		self._agent_flash_effects.clear()
		self._cell_flash_effects.clear()

		# Activate a zone now so the first observation of the episode carries the
		# real extraction_target. Otherwise active_zone_index stays None until the
		# first step() and the humans' first obs has a blanked [0,0] signal.
		self._update_extraction_activation()

		observations = self._apply_vision_rules(observations)
		observations = self._apply_cloak_mask(observations)
		observations = self._augment_observations(observations)

		# pygame window setup
		if self.render_mode == "human":
			if not pygame.get_init():
				pygame.init()
			size = self.map_size * RENDER_CELL_SIZE
			if self._render_surface is None:
				self._render_surface = pygame.display.set_mode((size, size + RENDER_BANNER_H))
				pygame.display.set_caption("Yautja vs Humans")
			if self._render_clock is None:
				self._render_clock = pygame.time.Clock()

		return observations, infos

	def render(self):
		"""Draw one frame of the current state to the pygame window."""
		if self.render_mode != "human":
			return

		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				self.close()
				return

		surface = self._render_surface
		if surface is None:
			return
		surface.fill(RENDER_COLORS["background"])

		pygame.draw.rect(surface, (0, 0, 0), (0, 0, self.map_size * RENDER_CELL_SIZE, RENDER_BANNER_H))

		if pygame.font.get_init():
			if self._render_font is None:
				self._render_font = pygame.font.SysFont("Arial", 18, bold=True)

			# Exclude zombies (extracted / plasma-killed agents still alive in C++).
			# The base class re-renders mid-step while zombies are temporarily back
			# in self.agents, so counting them would flicker the banner back to 10.
			y_count = len([a for a in self.agents if "yautja" in a and a not in self._zombie_agents])
			h_count = len([a for a in self.agents if "human" in a and a not in self._zombie_agents])
			status_text = f"Y: {y_count}  vs  H: {h_count} | Step: {self.elapsed_steps}"
			text_surf = self._render_font.render(status_text, True, (255, 255, 255))
			surface.blit(text_surf, (10, 5))

		offset = RENDER_BANNER_H

		for (x, y) in self.foliage_pos:
			pygame.draw.rect(surface, RENDER_COLORS["foliage"],
							(x * RENDER_CELL_SIZE, y * RENDER_CELL_SIZE + offset,
							RENDER_CELL_SIZE, RENDER_CELL_SIZE))
		
		for (x, y) in self.rock_pos:
			pygame.draw.rect(surface, RENDER_COLORS["rock"],
							(x * RENDER_CELL_SIZE, y * RENDER_CELL_SIZE + offset,
							RENDER_CELL_SIZE, RENDER_CELL_SIZE))

		for idx, zone in enumerate(self.extraction_zones):
			active = (idx == self.active_zone_index)
			color = RENDER_COLORS["extraction_on"] if active else RENDER_COLORS["extraction_off"]
			for (x, y) in zone:
				pygame.draw.rect(surface, color,
								(x * RENDER_CELL_SIZE, y * RENDER_CELL_SIZE + offset,
								RENDER_CELL_SIZE, RENDER_CELL_SIZE))

		for effect in self._cell_flash_effects:
			x, y = effect["pos"]
			pygame.draw.rect(
				surface,
				effect["color"],
				(x * RENDER_CELL_SIZE, y * RENDER_CELL_SIZE + offset, RENDER_CELL_SIZE, RENDER_CELL_SIZE),
			)

		circle_radius = max(2, RENDER_CELL_SIZE // 2 - 1)
		for agent_id in self.agents:
			if agent_id in self._zombie_agents:
				continue
			pos = self._get_agent_position(agent_id)
			if pos is None:
				continue
			x, y = pos  # MAgent2 get_pos returns (x, y) = (col, row)
			flash = self._agent_flash_effects.get(agent_id)
			if flash is not None:
				color = flash["color"]
			elif "yautja" in agent_id:
				color = (RENDER_COLORS["yautja_cloaked"]
						if agent_id in self.cloaked_agents
						else RENDER_COLORS["yautja"])
			else:
				color = RENDER_COLORS["human"]
				
			cx = x * RENDER_CELL_SIZE + RENDER_CELL_SIZE // 2
			cy = y * RENDER_CELL_SIZE + RENDER_CELL_SIZE // 2 + offset
			pygame.draw.circle(surface, color, (cx, cy), circle_radius)

		pygame.display.flip() # Update the full display surface to screen
		if self._render_clock is not None:
			self._render_clock.tick(RENDER_FPS)


	def close(self):
		"""Tear down the pygame window and release all resources."""
		if self._render_surface is not None:
			pygame.quit()
			self._render_surface = None
			self._render_clock   = None
			self._render_font    = None
		super().close()


	def step(self, actions: Dict[str, int]):
		"""Advance one timestep: intercept plasma/cloak actions, run the MAgent2 backend step,
		then apply custom post-step logic (zombie management, extraction, cooldowns, reward shaping)."""
		actions = actions.copy()           # don't mutate the caller's dict
		raw_actions = actions.copy()       # freeze pre-action state for medicomp "stayed" check
		self._tick_visual_effects()

		self._refresh_pos_cache()   # pre-move positions

		pre_human_hp = {agent_id: self._get_agent_hp(agent_id) for agent_id in self.agents if "human" in agent_id}
		pre_human_pos = {agent_id: self._get_agent_position(agent_id) for agent_id in self.agents if "human" in agent_id}

		self._update_extraction_activation() # Sort of useless since uptime is 100% and the first zone activates at step 0
											 # Kept here in case we change back the extraction zone logic
		self._tick_noise_events()

		for agent_id, action in actions.items():
			if "human" in agent_id and action in self.HUMAN_ATTACK_ACTION_IDS:
				pos = self._get_agent_position(agent_id)
				if pos is not None:
					self._add_noise_event(pos)
				# ttl=1 so the flash only shows on the (stationary) attack step and is
				# cleared before the human's next move — otherwise the lingering flash
				# rides along to the new cell and looks like a "moving yellow dot".
				self._add_agent_flash(agent_id, RENDER_COLORS["flash_shot"], ttl=1)
			elif "yautja" in agent_id and action in self.YAUTJA_MELEE_ACTION_IDS:
				# Orange blink on a melee attack (mirrors the humans' yellow flash).
				self._add_agent_flash(agent_id, RENDER_COLORS["flash_melee"], ttl=1)

		# 1. Intercept plasma/cloak actions and lock targets pre-step
		plasma_targets = {}  # Maps: shooter_id -> target_id
		for agent_id, action in list(actions.items()):
			if "yautja" not in agent_id:
				continue

			if action == self.PLASMA_ACTION_ID:
				if self.plasma_cooldowns.get(agent_id, 0) == 0:
					# Acquire target using current PRE-STEP positions
					pos = self._get_agent_position(agent_id)
					if pos is not None:
						best_target = None
						min_dist = self.PLASMA_RANGE + 1

						for target_id in self.agents:
							if "human" not in target_id:
								continue

							t_pos = self._get_agent_position(target_id)
							if t_pos is None:
								continue
							
							# Using Euclidean distance for consistency since MAgent2's CircleRange uses Euclidean distance too.
							dist = math.hypot(pos[0] - t_pos[0], pos[1] - t_pos[1]) # Hypotenuse = sqrt(dx^2 + dy^2)
							if dist <= self.PLASMA_RANGE and not self._is_vision_blocked(pos, t_pos, is_thermal=True):
								if dist < min_dist:
									min_dist = dist
									best_target = target_id

						if best_target is not None:
							plasma_targets[agent_id] = best_target

					self.plasma_cooldowns[agent_id] = self.PLASMA_COOLDOWN_MAX
					if self.PLASMA_BREAKS_CLOAK and agent_id in self.cloaked_agents:
						self.cloaked_agents.discard(agent_id)
						self.cloak_cooldowns[agent_id] = self.CLOAK_COOLDOWN_MAX
				actions[agent_id] = 6  # Keep Yautja idling safely during C++ step

			elif action == self.CLOAK_ACTION_ID:
				if agent_id not in self.cloaked_agents and self.cloak_cooldowns.get(agent_id, 0) == 0:
					self.cloaked_agents.add(agent_id)
					self.cloak_timers[agent_id] = self.CLOAK_DURATION
				actions[agent_id] = 6  # idle during C++ step — cloak is handled in Python only

		# 2. Zombie management
		# remove_agents / set_agent_hp don't exist in this MAgent2 build, so plasma
		# victims remain alive in C++ after being removed from self.agents.  Before
		# calling super().step() we must re-insert them with idle actions so that
		# set_action receives an array of the right length (prevents segfault).
		# Use a single get_agent_id call per handle to derive both cpp_alive and
		# team_sizes from the same snapshot — avoids any get_agent_id / get_num
		# divergence that could leave team_sizes inconsistent with self.agents length.
		ids_per_handle = [self.env.get_agent_id(handle) for handle in self.handles]
		cpp_alive = {self.possible_agents[gid]
		             for ids in ids_per_handle for gid in ids}
		# Drop zombies that already died naturally (no longer in C++)
		self._zombie_agents &= cpp_alive
		active_zombies = self._zombie_agents.copy()
		if active_zombies:
			for z in active_zombies:
				actions.setdefault(z, 0)    # idle is action 0 = move(0,0), no attack
			self.agents = sorted(
				self.agents + [z for z in active_zombies if z not in self.agents],
				key=lambda a: self.possible_agents.index(a),
			)

		# 3. Run the native environment step
		# Derive team_sizes from the same ids_per_handle snapshot used above so
		# len(self.agents) == sum(team_sizes) is guaranteed by construction.
		# Also give every agent in self.agents a valid action — any agent that
		# slipped through tracking would otherwise get action -1, which C++ treats
		# as 0xFFFFFFFF and reads far out of bounds, crashing in env_step.
		self.team_sizes = [len(ids) for ids in ids_per_handle]
		for agent in self.agents:
			actions.setdefault(agent, 0)
		observations, rewards, terminations, truncations, infos = super().step(actions)

		self._refresh_pos_cache()   # positions changed during the native step

		# Defensive team_sizes re-sync. When a whole team is wiped (e.g. humans kill
		# the yautja), MAgent2's env_step returns done=True and the base class SKIPS
		# updating team_sizes — leaving it stale, which makes the next set_action read
		# past the action array and segfault. Recompute from the live C++ counts.
		self.team_sizes = [self.env.get_num(handle) for handle in self.handles]

		# Strip zombies from every returned dict – callers must not see them
		if active_zombies:
			for z in active_zombies:
				observations.pop(z, None)
				z_reward = rewards.pop(z, 0.0)
				truncations.pop(z, None)
				if self.clean_rewards and z_reward:
					for a in self.agents:
						if "yautja" in a:
							rewards[a] = rewards.get(a, 0.0) + z_reward
							break

				if terminations.get(z, False):
					# Died naturally this step; base class removed it from self.agents
					self._zombie_agents.discard(z)
				elif z in self.agents:
					# Survived; remove again (base class kept it because not terminated)
					self.agents.remove(z)

		self.elapsed_steps += 1

		# Humans eliminated the predator - they win and "escape"
		# When a whole team is wiped, MAgent2 ends the game (done=True), marks every
		# agent terminated, and won't keep simulating a yautja-free world. We honor the
		# intent — killing the predator should pay off, not cap the humans' reward — by
		# granting each surviving human an escape reward (== an extraction) and ending
		# the episode cleanly. (Returning empty observations so callers stop stepping;
		# the team_sizes re-sync above already prevents the stale-array segfault.)
		if self.n_yautja > 0 and not any("yautja" in n for n in self._pos_cache):
			survivors = [h for h in pre_human_pos if h in self._pos_cache]
			if survivors:
				escape_reward = 0.0 if self.clean_rewards else float(self.agent_cfg["humans"]["extraction_reward"])
				for h in survivors:
					if escape_reward:
						rewards[h] = rewards.get(h, 0.0) + escape_reward
					terminations[h] = True
				self.agents.clear()
				self._zombie_agents.clear()
				self.team_sizes = [0] * len(self.handles)
				return {}, rewards, terminations, truncations, infos

		# 4. Resolve custom plasma damage and elimination post-step
		for shooter_id, target_id in plasma_targets.items():
			if target_id in self.agents:
				splash_r = 2 # This is the radius around the impact point, hits 13 cells total including the center.
				impact_pos = self._get_agent_position(target_id)
				if impact_pos is not None:
					self._add_plasma_flash(impact_pos, splash_radius=splash_r, ttl=3)
					# the ttl is purely for the graphical representation

				if impact_pos is not None:
					aoe_victims = []
					for agent_id in list(self.agents):
						if "human" not in agent_id:
							continue
						t_pos = self._get_agent_position(agent_id)
						if t_pos is not None and math.hypot(
							impact_pos[0] - t_pos[0], impact_pos[1] - t_pos[1]
						) <= splash_r:
							aoe_victims.append(agent_id)
				else:
					# Fallback if position failed: just kill the primary target
					aoe_victims = [target_id]

				for victim_id in aoe_victims:
					if victim_id in terminations:
						terminations[victim_id] = True
					if victim_id in self.agents:
						self.agents.remove(victim_id)
					self.extraction_counters.pop(victim_id, None)
					# MAgent2 has no remove_agents/set_agent_hp in this build, so the victim
					# stays alive in C++. Track as zombie so the block above handles it next step.
					self._zombie_agents.add(victim_id)
					kill_reward = self.agent_cfg["yautja"].get("kill_reward", 20.0)
					rewards[shooter_id] = rewards.get(shooter_id, 0.0) + kill_reward
					if self.clean_rewards:
						rewards[victim_id] = rewards.get(victim_id, 0.0) + float(self.agent_cfg["humans"]["dead_penalty"])

		for human_id, prev_hp in pre_human_hp.items():
			if prev_hp is None:
				continue
			current_hp = self._get_agent_hp(human_id)
			if current_hp is not None and current_hp < prev_hp:
				self._add_agent_flash(human_id, RENDER_COLORS["flash_hit"], ttl=2)
			elif terminations.get(human_id, False):
				last_pos = pre_human_pos.get(human_id)
				if last_pos is not None:
					self._add_cell_flash(last_pos, RENDER_COLORS["flash_hit"], ttl=2)

		# 5. Apply cooldowns, medicomp, and extraction
		for agent_id in self.agents:
			if "yautja" in agent_id:
				if agent_id in self.cloaked_agents:
					self.cloak_timers[agent_id] -= 1
					if self.cloak_timers[agent_id] <= 0:
						self.cloaked_agents.remove(agent_id)
						self.cloak_cooldowns[agent_id] = self.CLOAK_COOLDOWN_MAX
				elif self.cloak_cooldowns.get(agent_id, 0) > 0:
					self.cloak_cooldowns[agent_id] -= 1

				if self.plasma_cooldowns.get(agent_id, 0) > 0:
					self.plasma_cooldowns[agent_id] -= 1

				stayed = raw_actions.get(agent_id, 0) == 0
				if stayed:
					self.medicomp_stay[agent_id] = self.medicomp_stay.get(agent_id, 0) + 1
					if self.medicomp_stay[agent_id] >= self.MEDICOMP_STEPS:
						self._apply_medicomp_heal(agent_id)
						self.medicomp_stay[agent_id] = 0
				else:
					self.medicomp_stay[agent_id] = 0

		self.last_extracted = []
		extracted = self._apply_extraction(rewards)
		if extracted:
			self.last_extracted = list(extracted)
			apply_extraction_rewards(
				rewards,
				extracted_agents=extracted,
				human_agents=[a for a in self.agents if "human" in a],
				extraction_reward=self.agent_cfg["humans"]["extraction_reward"],
				global_reward=self.extraction_global_reward,
				yautja_agents=[a for a in self.agents if "yautja" in a],
				# Symmetric zero-sum: yautja loses what the human gains on extraction.
				yautja_penalty=self.agent_cfg["humans"]["extraction_reward"],
			)
			for agent_id in extracted:
				terminations[agent_id] = True
			self.agents = [agent for agent in self.agents if agent not in extracted]
			# Extracted agents are gone from Python state but still alive in C++.
			# Track them as zombies so set_action receives the correct array length.
			self._zombie_agents.update(extracted)

		observations = self._apply_vision_rules(observations)
		observations = self._apply_cloak_mask(observations)
		observations = self._augment_observations(observations)

		# End the episode as soon as every human is gone (dead or extracted): the
		# remaining yautja are truncated and the episode is over.
		if self.agents and not any("human" in a for a in self.agents):
			for a in list(self.agents):
				truncations[a] = True
			self.agents.clear()

		# Episode over (no agents left, by any path) -> return empty observations so
		# callers' `if not obs` loop-termination fires cleanly without an extra step().
		if not self.agents:
			observations = {}

		return observations, rewards, terminations, truncations, infos

	def generate_map(self):
		"""Spawn agents, place extraction zones, and scatter foliage/rock obstacles for a new episode."""
		env, map_size, handles = self.env, self.map_size, self.handles
		self.foliage_pos = set()
		self.rock_pos = set()
		self.extraction_zones = []

		# 1. Yautja spawns in the centre
		y_start_r = map_size // 2
		y_start_c = map_size // 2
		
		# Handle multiple yautjas by spawning them in a square pattern
		y_side = int(math.ceil(math.sqrt(self.n_yautja)))
		yautja_pos = []
		for i in range(self.n_yautja):
			row = y_start_r + (i % y_side)   # row  (y-axis)
			col = y_start_c + (i // y_side)  # col  (x-axis)
			yautja_pos.append((col, row))     # (x, y) = (col, row)
		env.add_agents(handles[0], method="custom", pos=yautja_pos)

		# 2. Humans spawn randomly inside the top-left 3x3 grid cell
		cell = map_size // 3
		border_margin = 1
		candidate_positions = [
			(x, y)
			for x in range(border_margin, cell)
			for y in range(border_margin, cell)
			if (x, y) not in set(yautja_pos) # Safety check that should never trigger
		]
		self.rng.shuffle(candidate_positions)
		human_pos = candidate_positions[: self.n_humans]
		env.add_agents(handles[1], method="custom", pos=human_pos)

		# 3. Generate extraction zones
		self._generate_extraction_zones()

		# 4. Build reservation set (agent spawn positions + extraction buffers)
		reserved_pos = set(yautja_pos) | set(human_pos)

		# Reserve extraction zones plus a 1-cell border around them
		for zone in self.extraction_zones:
			for (zx, zy) in zone:
				for dx in range(-1, 2):
					for dy in range(-1, 2):
						bx, by = zx + dx, zy + dy
						if 0 <= bx < map_size and 0 <= by < map_size:
							reserved_pos.add((bx, by))

		# 5. Scatter obstacles, skipping reserved positions
		for y in range(map_size):
			for x in range(map_size):
				if (x, y) in reserved_pos:
					continue
				roll = self.rng.random()
				if roll < self.env_cfg["obstacles"]["foliage_density"]:
					self.foliage_pos.add((x, y))
				elif roll < self.env_cfg["obstacles"]["foliage_density"] + self.env_cfg["obstacles"]["rock_density"]:
					self.rock_pos.add((x, y))

		all_walls = list(self.foliage_pos) + list(self.rock_pos)
		if all_walls:
			env.add_walls(method="custom", pos=all_walls)


	def _generate_extraction_zones(self):
		"""Place zone_count zones at a RANDOM location anywhere on the map (except
		the top-left human spawn cell). Full-map randomisation forces the humans to
		actually read the per-episode extraction_target signal instead of memorising
		a fixed corner — previously zones were confined to the bottom-right cell, so
		"run to the bottom-right" was a near-optimal policy that ignored the signal."""
		zones = []
		cell = self.map_size // 3                 # top-left human-spawn cell to avoid
		margin = max(1, self.zone_size)
		lo = margin
		hi = self.map_size - margin

		attempts = 0
		while len(zones) < self.zone_count and attempts < self.zone_count * 40:
			attempts += 1
			r = int(self.rng.integers(lo, hi))    # row  (y-axis)
			c = int(self.rng.integers(lo, hi))    # col  (x-axis)
			# Skip the human spawn corner so the task still requires travel.
			if c < cell and r < cell:
				continue
			zone = [
				(c + dc, r + dr)  # (x, y) = (col, row) — matches MAgent2 convention
				for dr in range(self.zone_size)
				for dc in range(self.zone_size)
			]
			if zone:
				zones.append(zone)

		self.extraction_zones = zones

	def _update_extraction_activation(self):
		"""Activate or deactivate the extraction zone according to the active/inactive step cycle."""
		total_cycle = self.extraction_inactive_steps + self.extraction_active_steps
		if total_cycle <= 0 or not self.extraction_zones:
			self.active_zone_index = None
			return

		phase = self.elapsed_steps % total_cycle
		if phase < self.extraction_inactive_steps:
			self.active_zone_index = None
		else:
			if self.active_zone_index is None or phase == self.extraction_inactive_steps:
				self.active_zone_index = int(self.rng.integers(len(self.extraction_zones)))

	def _apply_extraction(self, rewards: Dict[str, float]) -> List[str]:
		"""Increment dwell counters for humans inside the active zone; return IDs of those that have stayed long enough to extract."""
		extracted = []
		if self.active_zone_index is None:
			for agent_id in self.extraction_counters:
				self.extraction_counters[agent_id] = 0
			return extracted

		active_zone = set(self.extraction_zones[self.active_zone_index])
		# list() snapshot needed: the loop pops from extraction_counters on extraction
		for agent_id in list(self.extraction_counters.keys()):
			pos = self._get_agent_position(agent_id)
			if pos is None:
				continue
			if pos in active_zone:
				self.extraction_counters[agent_id] += 1
				self._add_noise_event(pos, radius_override=self.extraction_cfg["flare_radius"])
			else:
				self.extraction_counters[agent_id] = 0

			if self.extraction_counters[agent_id] >= self.extraction_stay_steps:
				extracted.append(agent_id)
				self._remove_agent(agent_id)
				self.extraction_counters.pop(agent_id, None)

		return extracted

	def _apply_vision_rules(self, observations: Dict[str, np.ndarray]):
		"""Zero out observation cells hidden behind obstacles (Bresenham LOS trace; thermal vision ignores foliage)."""
		# No obstacles -> line of sight can never be blocked; skip entirely.
		if not self.rock_pos and not self.foliage_pos:
			return observations

		for agent_id, obs in observations.items():
			pos = self._get_agent_position(agent_id)
			if pos is None:
				continue

			is_thermal = "yautja" in agent_id
			center = obs.shape[0] // 2

			# Only cells that actually contain something can be affected. zeroing an
			# already-empty cell is a no-op.
			for row, col in np.argwhere(np.any(obs != 0, axis=2)):
				gx = pos[0] + (int(col) - center)  # world x (col) of this obs cell
				gy = pos[1] + (int(row) - center)  # world y (row) of this obs cell
				if self._is_vision_blocked(pos, (gx, gy), is_thermal=is_thermal):
					obs[row, col, :] = 0
		return observations

	def _apply_cloak_mask(self, observations: Dict[str, np.ndarray]):
		"""Erase cloaked yautja from each human's observation unless the yautja is within reveal distance."""
		if not self.cloaked_agents:
			return observations

		for agent_id, obs in observations.items():
			if "human" not in agent_id:
				continue
			center = obs.shape[0] // 2
			human_pos = self._get_agent_position(agent_id)
			if human_pos is None:
				continue

			for cloaked_id in self.cloaked_agents:
				y_pos = self._get_agent_position(cloaked_id)
				if y_pos is None:
					continue
				dist = math.hypot(y_pos[0] - human_pos[0], y_pos[1] - human_pos[1]) # Euclidean distance
				if dist <= self.CLOAK_REVEAL_DISTANCE:
					continue

				col_off = center + (y_pos[0] - human_pos[0])  # x / col offset
				row_off = center + (y_pos[1] - human_pos[1])  # y / row offset
				if 0 <= row_off < obs.shape[0] and 0 <= col_off < obs.shape[1]:
					obs[row_off, col_off, :] = 0

		return observations

	def _augment_observations(self, observations: Dict[str, np.ndarray]):
		"""Wrap raw vision arrays into dicts and attach the auxiliary noise/extraction-target/prey-target channels."""
		updated: Dict[str, Any] = {}

		for agent_id, obs in observations.items():
			if "yautja" in agent_id:
				# Order must match the obs-space construction: vision, [noise], prey_target
				d: Dict[str, Any] = {"vision": obs}
				if self.include_noise_map:
					d["noise"] = self._build_noise_vector(agent_id)
				d["prey_target"] = self._build_prey_target(agent_id)
				updated[agent_id] = d
			elif "human" in agent_id and self.include_extraction_map:
				updated[agent_id] = {
					"vision": obs,
					"extraction_target": self._build_extraction_target(agent_id),
				}
			else:
				updated[agent_id] = obs

		return updated

	def _build_noise_vector(self, agent_id: str) -> np.ndarray:
		"""Return a flat vector of up to NOISE_VECTOR_SLOTS audible shot offsets.

		Each slot is (dx/NOISE_RADIUS, dy/NOISE_RADIUS) relative to the yautja,
		in [-1, 1]; unused slots are zero-padded. Events are ordered freshest-first
		so slot index encodes recency."""
		vec = np.zeros(self.NOISE_VECTOR_SLOTS * 2, dtype=np.float32)
		y_pos = self._get_agent_position(agent_id)
		if y_pos is None or not self.noise_events:
			return vec

		audible = []
		for event in self.noise_events:
			n_pos = event["pos"]
			radius = int(event.get("radius") or self.NOISE_RADIUS)
			dx = n_pos[0] - y_pos[0]
			dy = n_pos[1] - y_pos[1]
			if dx * dx + dy * dy <= radius * radius:
				audible.append((event["ttl"], dx, dy, radius))

		audible.sort(key=lambda t: t[0], reverse=True)
		for i, (_, dx, dy, radius) in enumerate(audible[: self.NOISE_VECTOR_SLOTS]):
			norm = float(max(1, radius))
			vec[i * 2]     = float(dx) / norm
			vec[i * 2 + 1] = float(dy) / norm

		return vec

	def _build_extraction_target(self, agent_id: str) -> np.ndarray:
		"""Return the normalised relative direction from this human to the active
		extraction zone centroid: [(cx - ax) / map_size, (cy - ay) / map_size].
		Returns [0, 0] when no zone is active or the agent has no position."""
		if self.active_zone_index is None or not self.extraction_zones:
			return np.zeros(2, dtype=np.float32)

		a_pos = self._get_agent_position(agent_id)
		if a_pos is None:
			return np.zeros(2, dtype=np.float32)

		zone = self.extraction_zones[self.active_zone_index]
		cx = float(np.mean([pos[0] for pos in zone]))
		cy = float(np.mean([pos[1] for pos in zone]))
		dx = np.clip((cx - a_pos[0]) / self.map_size, -1.0, 1.0)
		dy = np.clip((cy - a_pos[1]) / self.map_size, -1.0, 1.0)
		return np.array([dx, dy], dtype=np.float32)

	def _build_prey_target(self, agent_id: str) -> np.ndarray:
		"""Normalised relative direction from this yautja to the nearest (live,
		non-extracted) human, gated by YAUTJA_TRACKING_RANGE. Returns [0, 0] when no
		human is within range — the predator's 'tracking sense'. This is the yautja's
		analogue of the humans' extraction_target: without it the predator has no
		observation telling it where its prey is, so pursuit cannot be learned."""
		y_pos = self._get_agent_position(agent_id)
		if y_pos is None:
			return np.zeros(2, dtype=np.float32)

		nearest = None
		nearest_d = None
		for h in self.agents:
			if "human" not in h or h in self._zombie_agents:
				continue
			h_pos = self._get_agent_position(h)
			if h_pos is None:
				continue
			d = math.hypot(h_pos[0] - y_pos[0], h_pos[1] - y_pos[1]) # Euclidean distance
			if nearest_d is None or d < nearest_d:
				nearest_d = d
				nearest = h_pos

		if nearest is None or nearest_d > self.YAUTJA_TRACKING_RANGE:
			return np.zeros(2, dtype=np.float32)

		dx = (nearest[0] - y_pos[0]) / self.map_size
		dy = (nearest[1] - y_pos[1]) / self.map_size
		return np.array([np.clip(dx, -1.0, 1.0), np.clip(dy, -1.0, 1.0)], dtype=np.float32)

	def _add_noise_event(self, pos: Tuple[int, int], radius_override: Optional[int] = None):
		"""Append a gunshot noise event at `pos` with an optional radius override."""
		self.noise_events.append({
			"pos": pos,
			"ttl": self.NOISE_DECAY,
			"radius": radius_override,
		})

	def _tick_noise_events(self):
		"""Decrement TTLs on all active noise events and discard any that have expired."""
		for event in self.noise_events:
			event["ttl"] -= 1
		self.noise_events = [e for e in self.noise_events if e["ttl"] > 0]

	def _is_vision_blocked(self, start: Tuple[int, int], end: Tuple[int, int], is_thermal: bool) -> bool:
		"""Return True if any cell on the line from `start` to `end` is an opaque obstacle (rocks block all; foliage blocks non-thermal)."""
		x1, y1 = start  # (x, y) = (col, row)
		x2, y2 = end
		steps = max(abs(x2 - x1), abs(y2 - y1))
		if steps == 0:
			return False

		for i in range(1, steps):
			cx = int(x1 + (x2 - x1) * (i / steps))
			cy = int(y1 + (y2 - y1) * (i / steps))
			pos = (cx, cy)
			if pos in self.rock_pos:
				return True
			if not is_thermal and pos in self.foliage_pos:
				return True

		return False

	def _apply_medicomp_heal(self, agent_id: str):
		"""Heal the yautja by MEDICOMP_HEAL_PCT of max HP via the MAgent2 set_agent_hp API."""
		handle, local_idx = self._get_agent_handle_and_local_index(agent_id)
		if handle is None:
			return
		try:
			hp = self.env.get_agent_hp(handle)
			max_hp = self.agent_cfg["yautja"]["hp"]
			heal = int(max_hp * self.MEDICOMP_HEAL_PCT)
			new_hp = min(max_hp, int(hp[local_idx]) + heal)
			self.env.set_agent_hp(handle, np.array([local_idx], dtype=np.int32), np.array([new_hp], dtype=np.int32))
		except Exception:
			# set_agent_hp is a C extension that raises unpredictably on some MAgent2 builds
			return

	def _agent_global_id(self, agent_id: str) -> int:
		"""Return the global integer index of `agent_id` within possible_agents."""
		return self.possible_agents.index(agent_id)

	def _get_agent_handle_and_local_index(self, agent_id: str):
		"""Return the MAgent2 handle and within-group index for `agent_id`, or (None, None) if not found."""
		global_id = self._agent_global_id(agent_id)
		for handle in self.handles:
			ids = self.env.get_agent_id(handle)
			matches = np.where(ids == global_id)[0]
			if len(matches) > 0:
				return handle, int(matches[0])
		return None, None

	def _refresh_pos_cache(self):
		"""Bulk-load every C++-alive agent's position with one query per handle, so
		the many _get_agent_position calls per step become plain dict lookups instead
		of repeated C-bridge round-trips + np.where scans."""
		cache: Dict[str, Tuple[int, int]] = {}
		pa = self.possible_agents
		for handle in self.handles:
			ids = self.env.get_agent_id(handle)
			positions = self.env.get_pos(handle)
			for gid, pos in zip(ids, positions):
				cache[pa[gid]] = (int(pos[0]), int(pos[1]))
		self._pos_cache = cache

	def _get_agent_position(self, agent_id: str) -> Optional[Tuple[int, int]]:
		"""Return the (x, y) grid position of `agent_id` from the position cache, or None if not found."""
		cache = self._pos_cache
		if cache is not None:
			return cache.get(agent_id)
		# Fallback: direct query when the cache hasn't been built yet.
		try:
			global_id = self.possible_agents.index(agent_id)
		except ValueError:
			return None
		for handle in self.handles:
			ids = self.env.get_agent_id(handle)
			positions = self.env.get_pos(handle)
			matches = np.where(ids == global_id)[0]
			if len(matches) > 0:
				pos = positions[matches[0]]
				return (int(pos[0]), int(pos[1]))
		return None

	def _remove_agent(self, agent_id: str):
		"""Ask MAgent2 to remove `agent_id` from the C++ simulation; silently no-ops on failure."""
		handle, _ = self._get_agent_handle_and_local_index(agent_id)
		if handle is None:
			return
		try:
			global_id = self._agent_global_id(agent_id)
			self.env.remove_agents(handle, np.array([global_id], dtype=np.int32))
		except Exception:
			# remove_agents is absent or broken on some MAgent2 builds; zombie tracking handles it
			return

	def _tick_visual_effects(self):
		"""Decrement TTLs on all active flash effects and discard any that have expired."""
		for effect in self._agent_flash_effects.values():
			effect["ttl"] -= 1
		self._agent_flash_effects = {k: v for k, v in self._agent_flash_effects.items() if v["ttl"] > 0}

		for effect in self._cell_flash_effects:
			effect["ttl"] -= 1
		self._cell_flash_effects = [e for e in self._cell_flash_effects if e["ttl"] > 0]

	def _add_agent_flash(self, agent_id: str, color: Tuple[int, int, int], ttl: int = 2):
		"""Assign a flash color to `agent_id`, replacing an existing flash only if the new TTL is longer."""
		existing = self._agent_flash_effects.get(agent_id)
		if existing is None or ttl >= int(existing.get("ttl", 0)):
			self._agent_flash_effects[agent_id] = {"color": color, "ttl": int(ttl)}

	def _add_cell_flash(self, pos: Tuple[int, int], color: Tuple[int, int, int], ttl: int = 2):
		"""Append a cell-level flash effect at `pos`, skipping positions outside map bounds."""
		x, y = pos
		if 0 <= x < self.map_size and 0 <= y < self.map_size:
			self._cell_flash_effects.append({"pos": (x, y), "color": color, "ttl": int(ttl)})

	def _add_plasma_flash(self, center: Tuple[int, int], splash_radius: int = 2, ttl: int = 3):
		"""Stamp a circular plasma-blast flash (bright center + AoE ring) onto the cell-flash buffer."""
		cx, cy = center
		r2 = splash_radius * splash_radius
		for dx in range(-splash_radius, splash_radius + 1):
			for dy in range(-splash_radius, splash_radius + 1):
				if dx * dx + dy * dy > r2:
					continue
				cell = (cx + dx, cy + dy)
				if cell == center:
					self._add_cell_flash(cell, RENDER_COLORS["plasma_center"], ttl=ttl)
				else:
					self._add_cell_flash(cell, RENDER_COLORS["plasma_aoe"], ttl=ttl)

	def _get_agent_hp(self, agent_id: str) -> Optional[int]:
		"""Return the current HP of `agent_id` as an int, or None if the agent cannot be found."""
		handle, local_idx = self._get_agent_handle_and_local_index(agent_id)
		if handle is None or local_idx is None:
			return None
		try:
			hp = self.env.get_agent_hp(handle)
			return int(hp[local_idx])
		except Exception:
			# get_agent_hp is a C extension that raises on some MAgent2 builds
			return None

	def print_action_mappings(self):
		"""Prints the true MAgent2 backend action mappings for all groups."""
		print("\n" + "="*50)
		print("       MAGENT2 TRUE ACTION SPACE MAPPINGS")
		print("="*50)
		
		for handle, name in zip(self.handles, self.names):
			print(f"\n  Agent Type: {name.upper()}")
			print("-" * 30)
			base_action_num = self.env.get_action_space(handle)[0]
			for action_id in range(base_action_num):
				desc = self.env.get_action_desc(handle, action_id)
				print(f"  ID {action_id:2d} : {desc}")
			# Custom actions appended beyond the base MAgent2 space
			if name == "yautja":
				print(f"  ID {self.PLASMA_ACTION_ID:2d} : [CUSTOM] Plasma Caster (Fire specialized range attack)")
				print(f"  ID {self.CLOAK_ACTION_ID:2d} : [CUSTOM] Cloak Device (Toggle invisibility)")
		print("="*50 + "\n")