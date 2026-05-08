import math
import numpy as np
from gymnasium.utils import EzPickle
from gymnasium import spaces
from pettingzoo.utils.conversions import parallel_to_aec_wrapper

import magent2
from magent2.environments.magent_env import magent_parallel_env, make_env

# --- Default Hyperparameters ---
default_map_size = 80
max_cycles_default = 1000
KILL_REWARD = 20

# 1. Entry Point: Parallel API
def parallel_env(
    n_yautja=1,
    n_humans=10,
    map_size=default_map_size,
    max_cycles=max_cycles_default, 
    render_mode=None, 
    seed=None, 
    **reward_args
):

    return _parallel_env(
        n_yautja,
        n_humans,
        map_size,
        reward_args, 
        max_cycles, 
        render_mode, 
        seed
    )

# 2. Entry Point: AEC API
def raw_env(
    n_yautja=1,
    n_humans=10,
    map_size=default_map_size, 
    max_cycles=max_cycles_default, 
    seed=None, 
    **reward_args
):
    return parallel_to_aec_wrapper(
        parallel_env(
            n_yautja=n_yautja,
            n_humans=n_humans,
            map_size=map_size,
            reward_args=reward_args,
            max_cycles=max_cycles,
            render_mode=None,
            seed=seed,
            **reward_args
        )
    )

# 3. Environment Wrapper Utility
env = make_env(raw_env)

# 4. Configuration Logic (The Agent DNA)
def get_config(map_size, seed, step_reward, dead_penalty, attack_penalty, attack_opponent_reward):
    gw = magent2.gridworld
    cfg = gw.Config()
    cfg.set({"map_width": map_size, "map_height": map_size})
    if seed is not None:
        cfg.set({"seed": seed})

    # Predator Definition
    yautja_opts = {
        "hp": 500,
        "speed": 2, 
        "damage": 50, 
        "step_recover": 0.1,
        "view_range": gw.CircleRange(11), 
        "attack_range": gw.CircleRange(1),
        "step_reward": step_reward, 
        "dead_penalty": dead_penalty, 
        "attack_penalty": -0.5
    }

    yautja_type = cfg.register_agent_type("yautja", yautja_opts)

    # Human Definition
    human_opts = {
        "hp": 100, 
        "speed": 1, 
        "damage": 5, 
        "step_recover": 0.0,
        "view_range": gw.CircleRange(5), 
        "attack_range": gw.CircleRange(4),
        "step_reward": step_reward, "dead_penalty": dead_penalty, "attack_penalty": attack_penalty
    }
    human_type = cfg.register_agent_type("human", human_opts)

    # Groups
    g_predator = cfg.add_group(yautja_type)
    g_prey = cfg.add_group(human_type)

    # Reward Rules
    p_sym = gw.AgentSymbol(g_predator, index="any")
    h_sym = gw.AgentSymbol(g_prey, index="any")

    cfg.add_reward_rule(gw.Event(p_sym, "attack", h_sym), receiver=p_sym, value=attack_opponent_reward)
    cfg.add_reward_rule(gw.Event(h_sym, "attack", p_sym), receiver=h_sym, value=attack_opponent_reward)
    cfg.add_reward_rule(gw.Event(p_sym, "kill", h_sym), receiver=p_sym, value=KILL_REWARD)
    cfg.add_reward_rule(gw.Event(h_sym, "kill", p_sym), receiver=h_sym, value=KILL_REWARD * 5)

    return cfg


# 5. The Main Environment Class
class _parallel_env(magent_parallel_env, EzPickle):
    def __init__(self,n_yautja, n_humans, map_size, reward_args, max_cycles, render_mode=None, seed=None):
        EzPickle.__init__(self,
        n_yautja,
        n_humans,
        map_size, 
        reward_args, 
        max_cycles, 
        render_mode, 
        seed)
        
        self.n_yautja = n_yautja
        self.n_humans = n_humans
        self.cloaked_agents = set() # Store names of agents currently invisible
        self.cloak_timers = {}      # { "yautja_0": 20, "yautja_1": 15 }
        self.cloak_cooldowns = {}
        self.cannon_cooldowns = {}
        self.foliage_pos = set() 
        self.rock_pos = set()

        # Settings
        self.CLOAK_DURATION = 20
        self.CLOAK_COOLDOWN_MAX = 40
        self.CANNON_RANGE = 9
        self.CANNON_DAMAGE = 200
        self.CANNON_COOLDOWN_MAX = 15

        full_reward_args = {
            "step_reward": -0.005,
            "dead_penalty": -0.1, 
            "attack_penalty": -0.1, 
            "attack_opponent_reward": 0.2
        }
        full_reward_args.update(reward_args)

        config = get_config(map_size, seed, **full_reward_args)
        env = magent2.GridWorld(config)
        reward_vals = np.array([KILL_REWARD] + list(full_reward_args.values()))
        reward_range = [
            reward_vals[reward_vals < 0].sum(),
            reward_vals[reward_vals > 0].sum(),
        ]

        names = ["yautja", "human"]
        super().__init__(
            env, 
            env.get_handles(), 
            names, 
            map_size,
            max_cycles,
            reward_range, 
            False,
            False, 
            render_mode
        )

        # Tell the environment the Yautja has two extra discrete actions:
        # base_n     = plasma cannon
        # base_n + 1 = cloak
        orig_space = self.action_spaces[self.agents[0]]

        self.BASE_YAUTJA_ACTION_N = orig_space.n
        self.CANNON_ACTION_ID = self.BASE_YAUTJA_ACTION_N
        self.CLOAK_ACTION_ID = self.BASE_YAUTJA_ACTION_N + 1

        self.action_spaces.update({
            agent: spaces.Discrete(self.BASE_YAUTJA_ACTION_N + 2)
            for agent in self.agents if "yautja" in agent
        })


    def reset(self, seed=None, options=None):
        # 1. Reset the underlying MAgent2/PettingZoo env.
        # Depending on the MAgent2 version, this may return:
        #   - observations
        #   - or (observations, infos)
        reset_result = super().reset(seed=seed, options=options)

        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            observations, infos = reset_result
        else:
            observations = reset_result
            infos = {agent: {} for agent in self.agents}

        # 2. Clear all custom state trackers
        self.cloaked_agents = set()
        self.cloak_timers = {}
        self.cloak_cooldowns = {}
        self.cannon_cooldowns = {}

        # 3. Apply vision rules to the first frame
        observations = self._apply_vision_rules(observations)

        return observations, infos
        

    def step(self, actions):
        actions = actions.copy()

        cannon_action_id = self.CANNON_ACTION_ID
        cloak_action_id = self.CLOAK_ACTION_ID

        # 1. Process Special Abilities (Cannon/Cloak)
        for agent_id, action in actions.items():
            if "yautja" in agent_id:
                # --- PLASMA CANNON ---
                if action == cannon_action_id:
                    if self.cannon_cooldowns.get(agent_id, 0) == 0:
                        self._fire_plasma_cannon(agent_id)
                        self.cannon_cooldowns[agent_id] = self.CANNON_COOLDOWN_MAX

                    actions[agent_id] = 0

                # --- CLOAK ---
                elif action == cloak_action_id:
                    if agent_id not in self.cloaked_agents and self.cloak_cooldowns.get(agent_id, 0) == 0:
                        self.cloaked_agents.add(agent_id)
                        self.cloak_timers[agent_id] = self.CLOAK_DURATION

                    actions[agent_id] = 0

        # 2. Execute standard engine step
        observations, rewards, terminations, truncations, infos = super().step(actions)

        # 3. Update Timers & Cooldowns
        for agent_id in self.agents:
            if "yautja" in agent_id:
                # Handle Active Timers
                if agent_id in self.cloaked_agents:
                    self.cloak_timers[agent_id] -= 1
                    if self.cloak_timers[agent_id] <= 0:
                        self.cloaked_agents.remove(agent_id)
                        self.cloak_cooldowns[agent_id] = self.CLOAK_COOLDOWN_MAX
                
                # Handle Cooldowns
                elif self.cloak_cooldowns.get(agent_id, 0) > 0:
                    self.cloak_cooldowns[agent_id] -= 1

                if self.cannon_cooldowns.get(agent_id, 0) > 0:
                    self.cannon_cooldowns[agent_id] -= 1

        # --- Apply Vision Rules ---
        observations = self._apply_vision_rules(observations)

        # Apply the mask (passing the set of currently cloaked IDs)
        if self.cloaked_agents:
            observations = self._apply_cloak_mask(observations)

        return observations, rewards, terminations, truncations, infos


    def generate_map(self):
        """
        Generates the map with procedural foliage (thermal-transparent) 
        and rocks/trees (thermal-blocking).
        """
        env, map_size, handles = self.env, self.map_size, self.handles
        
        # We store these to differentiate them in our vision logic
        self.foliage_pos = set() # Soft cover
        self.rock_pos = set()    # Hard cover

        # --- Abstracted Yautja Spawn ---
        y_start_x = map_size // 2
        y_start_y = map_size // 2
        y_side = int(math.ceil(math.sqrt(self.n_yautja)))
        yautja_pos = []
        for i in range(self.n_yautja):
            x = y_start_x + (i % y_side)
            y = y_start_y + (i // y_side)
            yautja_pos.append((x, y))
        env.add_agents(handles[0], method="custom", pos=yautja_pos)

        # --- Abstracted Human Spawn ---
        #h_start_x = np.random.randint(5, 15)
        #h_start_y = np.random.randint(5, 15)

        # DEBUG: spawn humans close to the Yautja
        h_start_x = y_start_x + 2
        h_start_y = y_start_y

        h_side = int(math.ceil(math.sqrt(self.n_humans)))
        human_pos = []
        for i in range(self.n_humans):
            x = h_start_x + (i % h_side)
            y = h_start_y + (i // h_side)
            human_pos.append((x, y))
        env.add_agents(handles[1], method="custom", pos=human_pos)

        # Generate the "Jungle"
        # We iterate through the map and place blocks, similar to the battlefield code
        for x in range(0, map_size):
            for y in range(0, map_size):
                # Skip the spawn zones
                if x >= h_start_x and x < h_start_x + h_side and \
                y >= h_start_y and y < h_start_y + h_side:
                    continue

                if x >= y_start_x and x < y_start_x + y_side and \
                y >= y_start_y and y < y_start_y + y_side:
                    continue

                rand = np.random.rand()
                
                # FOLIAGE (Thermal Vision passes through)
                if rand < 0.15: # 15% density for jungle grass/leaves
                    self.foliage_pos.add((x, y))
                
                # ROCKS/TREES (Blocks everything)
                elif rand < 0.20: # Extra 5% for solid obstacles
                    self.rock_pos.add((x, y))

        # Finalize walls in the C++ engine
        # Both foliage and rocks are "walls" to the engine physics (collision)
        all_walls = list(self.foliage_pos) + list(self.rock_pos)
        env.add_walls(method="custom", pos=all_walls)


    def _apply_cloak_mask(self, observations):
        center = 5  # Center for human view_range 5, assuming 11x11 obs

        for agent_id, obs in observations.items():
            if "human" not in agent_id:
                continue

            human_pos = self._get_agent_position(agent_id)

            if human_pos is None:
                continue

            yautja_locations = np.argwhere(obs[:, :, 3] > 0)

            for r, c in yautja_locations:
                dist = abs(r - center) + abs(c - center)

                if dist > 2:
                    gx = human_pos[0] + (r - center)
                    gy = human_pos[1] + (c - center)

                    target_id = self._get_agent_at_position((gx, gy))

                    if target_id in self.cloaked_agents:
                        obs[r, c, 3] = 0
                        obs[r, c, 4] = 0

        return observations


    def _is_vision_blocked(self, start, end, is_thermal=False):
        """
        Ray-casts from agent to target tile. 
        Thermal (Yautja) ignores foliage; Standard (Human) does not.
        """
        x1, y1 = start
        x2, y2 = end
        steps = max(abs(x2 - x1), abs(y2 - y1))
        
        if steps == 0: return False

        for i in range(1, steps):
            # Calculate the intermediate point on the line
            curr_x = int(x1 + (x2 - x1) * (i / steps))
            curr_y = int(y1 + (y2 - y1) * (i / steps))
            pos = (curr_x, curr_y)

            # Rocks block everyone
            if pos in self.rock_pos:
                return True
            
            # Foliage ONLY blocks non-thermal (human) vision
            if not is_thermal and pos in self.foliage_pos:
                return True
                
        return False


    def _apply_vision_rules(self, observations):
        for agent_id, obs in observations.items():
            # 1. Get the agent's current global position
            pos = self._get_agent_position(agent_id)

            # Agent may already be dead/cleared
            if pos is None:
                continue

            is_thermal = "yautja" in agent_id

            # 2. Get the center of their observation grid
            view_size = obs.shape[0]
            center = view_size // 2

            # 3. Check every tile they are currently seeing
            for r in range(view_size):
                for c in range(view_size):
                    gx = pos[0] + (r - center)
                    gy = pos[1] + (c - center)

                    if self._is_vision_blocked(pos, (gx, gy), is_thermal=is_thermal):
                        obs[r, c, :] = 0
                        obs[r, c, 0] = 1

        return observations


    def _fire_plasma_cannon(self, attacker_id):
        pos = self._get_agent_position(attacker_id)

        if pos is None:
            return

        best_target = None
        min_dist = self.CANNON_RANGE + 1

        for target_id in self.agents:
            if "human" not in target_id:
                continue

            t_pos = self._get_agent_position(target_id)

            if t_pos is None:
                continue

            dist = math.sqrt((pos[0] - t_pos[0]) ** 2 + (pos[1] - t_pos[1]) ** 2)

            if dist <= self.CANNON_RANGE:
                if not self._is_vision_blocked(pos, t_pos, is_thermal=True):
                    if dist < min_dist:
                        min_dist = dist
                        best_target = target_id

        if best_target is not None:
            target_pos = self._get_agent_position(best_target)

            if target_pos is None:
                return

            # WARNING:
            # Your current MAgent2 GridWorld may also not support direct set_hp by agent name.
            # So for now, comment out damage until reset/step smoke test passes.
            print(f"{attacker_id} would fire plasma cannon at {best_target}")


    def _agent_global_id(self, agent_id):
        return self.possible_agents.index(agent_id)


    def _get_agent_position(self, agent_id):
        """
        Convert PettingZoo agent name, e.g. 'yautja_0' or 'human_3',
        into its current MAgent2 grid position.
        """
        global_id = self._agent_global_id(agent_id)

        for handle in self.handles:
            ids = self.env.get_agent_id(handle)
            positions = self.env.get_pos(handle)

            matches = np.where(ids == global_id)[0]
            if len(matches) > 0:
                return tuple(positions[matches[0]])

        return None


    def _get_agent_at_position(self, pos):
        """
        Return PettingZoo agent name at a global position, or None.
        """
        pos = tuple(pos)

        for handle in self.handles:
            ids = self.env.get_agent_id(handle)
            positions = self.env.get_pos(handle)

            for global_id, agent_pos in zip(ids, positions):
                if tuple(agent_pos) == pos:
                    return self.possible_agents[int(global_id)]

        return None

    def render(self):
        # First let the normal MAgent2 renderer draw everything
        result = super().render()

        # Only add custom colors in human render mode
        if self.render_mode != "human" or self._renderer is None:
            return result

        import pygame

        grid_size = 8

        renderer = self._renderer
        resolution = renderer.resolution

        # This matches MAgent2's internal camera/view calculation
        view_position = [
            self.map_size / 2 * grid_size - resolution[0] / 2,
            self.map_size / 2 * grid_size - resolution[1] / 2,
        ]

        # Colors
        foliage_color = (20, 120, 20)   # green
        rock_color = (80, 60, 45)       # dark gray

        def draw_tile(pos, color):
            x, y = pos

            screen_x = int(x * grid_size - view_position[0])
            screen_y = int(y * grid_size - view_position[1] + 7)  # +7 because renderer offsets map below banner

            if (
                screen_x + grid_size < 0
                or screen_y + grid_size < 0
                or screen_x >= resolution[0]
                or screen_y >= resolution[1]
            ):
                return

            pygame.draw.rect(
                renderer.display,
                color,
                pygame.Rect(screen_x, screen_y, grid_size, grid_size),
            )

        # Draw foliage first, then rocks on top
        for pos in self.foliage_pos:
            draw_tile(pos, foliage_color)

        for pos in self.rock_pos:
            draw_tile(pos, rock_color)


        # Draw cloaked Yautja as semi-transparent / ghosted
        cloak_overlay_color = (180, 220, 255, 130)  # light blue with alpha

        def draw_transparent_tile(pos, rgba_color):
            x, y = pos

            screen_x = int(x * grid_size - view_position[0])
            screen_y = int(y * grid_size - view_position[1] + 7)

            if (
                screen_x + grid_size < 0
                or screen_y + grid_size < 0
                or screen_x >= resolution[0]
                or screen_y >= resolution[1]
            ):
                return

            overlay = pygame.Surface((grid_size, grid_size), pygame.SRCALPHA)
            overlay.fill(rgba_color)
            renderer.display.blit(overlay, (screen_x, screen_y))


        for agent_id in self.cloaked_agents:
            pos = self._get_agent_position(agent_id)

            if pos is not None:
                draw_transparent_tile(pos, cloak_overlay_color)

        pygame.display.flip()

        return result