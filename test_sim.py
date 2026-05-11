import time
import types
import numpy as np
import pygame

from src.env import parallel_env


# Measured from your local action-id dump.
HUMAN_STAY = 0
YAUTJA_NORTH_2 = 4
YAUTJA_STAY = 1


HUMAN_START = (5, 5)
YAUTJA_START = (15, 5)
MAP_SIZE = 30

# These walls lock the human in place even if the mixed-env wrapper accidentally
# applies yautja action 4 to the human, because human action 4 is EAST.
# They do NOT block vertical vision southward from human -> yautja.
HUMAN_LOCK_WALLS = {
    (4, 5),  # blocks accidental human NORTH, useful on cloak fallback action 1
    (5, 6),  # blocks accidental human EAST, useful on yautja north action 4
}


def update_ui(env, title):
    if env.render_mode == "human":
        pygame.display.set_caption(f"TEST 1: {title}")


def fixed_generate_map(self):
    """Replace random spawn generation with deterministic 1v1 test geometry."""
    self.foliage_pos = set()
    self.rock_pos = set(HUMAN_LOCK_WALLS)
    self.extraction_zones = []
    self.active_zone_index = None

    self.env.add_agents(self.handles[0], method="custom", pos=[YAUTJA_START])
    self.env.add_agents(self.handles[1], method="custom", pos=[HUMAN_START])

    self.env.add_walls(method="custom", pos=list(self.rock_pos))


def make_env(render=True):
    env = parallel_env(
        render_mode="human" if render else None,
        n_yautja=1,
        n_humans=1,
        map_size=MAP_SIZE,
        max_cycles=100,
        seed=42,
    )

    # Important: magent_parallel_env.reset() calls env.generate_map().
    # We replace it before reset so the sim starts exactly where we need.
    env.generate_map = types.MethodType(fixed_generate_map, env)

    obs, infos = env.reset(seed=42)
    return env, obs


def get_vision(obs, human):
    hobs = obs[human]
    if isinstance(hobs, dict):
        return hobs["vision"]
    return hobs


def target_cell_vector(obs, env, human, yautja):
    vision = get_vision(obs, human)
    h_pos = env._get_agent_position(human)
    y_pos = env._get_agent_position(yautja)
    center = vision.shape[0] // 2

    r = center + (y_pos[0] - h_pos[0])
    c = center + (y_pos[1] - h_pos[1])

    if not (0 <= r < vision.shape[0] and 0 <= c < vision.shape[1]):
        return None

    return vision[r, c, :]


def human_sees_yautja(obs, env, human, yautja):
    vec = target_cell_vector(obs, env, human, yautja)
    if vec is None:
        return False
    return bool(np.any(vec != 0))


def print_checkpoint(label, obs, env, human, yautja):
    h_pos = env._get_agent_position(human)
    y_pos = env._get_agent_position(yautja)
    dist = abs(y_pos[0] - h_pos[0]) + abs(y_pos[1] - h_pos[1])
    vision = get_vision(obs, human)
    vec = target_cell_vector(obs, env, human, yautja)
    sees = human_sees_yautja(obs, env, human, yautja)

    print(f"\n--- {label} ---")
    print(f"human_pos={h_pos}")
    print(f"yautja_pos={y_pos}")
    print(f"manhattan_distance={dist}")
    print(f"yautja_cloaked={yautja in env.cloaked_agents}")
    print(f"human vision shape={vision.shape}")
    print(f"human sees yautja={sees}")
    if vec is None:
        print("target cell vector: OUTSIDE OBS WINDOW")
    else:
        print(f"target cell vector: {vec}")


def step_and_assert(env, obs, label, y_action, expected_yautja_pos, expected_visible, render=True):
    human = "human_0"
    yautja = "yautja_0"

    before_h = env._get_agent_position(human)
    before_y = env._get_agent_position(yautja)

    actions = {
        human: HUMAN_STAY,
        yautja: y_action,
    }

    print(f"\n>>> STEP: {label}")
    print(f"before human={before_h}, yautja={before_y}")
    print(f"actions={actions}")

    obs, rewards, terms, truncs, infos = env.step(actions)

    after_h = env._get_agent_position(human)
    after_y = env._get_agent_position(yautja)

    print(f"after  human={after_h}, yautja={after_y}")

    assert after_h == HUMAN_START, (
        f"Human moved during {label}: expected {HUMAN_START}, got {after_h}. "
        "The lock walls should prevent accidental movement; check HUMAN_LOCK_WALLS."
    )
    assert after_y == expected_yautja_pos, (
        f"Yautja position mismatch during {label}: expected {expected_yautja_pos}, got {after_y}"
    )

    print_checkpoint(label, obs, env, human, yautja)

    visible = human_sees_yautja(obs, env, human, yautja)
    assert visible == expected_visible, (
        f"Visibility mismatch during {label}: expected {expected_visible}, got {visible}"
    )

    if render:
        update_ui(env, label)
        env.render()
        time.sleep(1.0)

    return obs


def run_test_1_locked_trajectory(render=True):
    env, obs = make_env(render=render)
    human = "human_0"
    yautja = "yautja_0"

    try:
        print("\n--- TEST 1: locked human + forced yautja trajectory + observation assertions ---")
        print(f"CLOAK_ACTION_ID={env.CLOAK_ACTION_ID}")
        print(f"CLOAK_REVEAL_DISTANCE={env.CLOAK_REVEAL_DISTANCE}")
        print(f"human lock walls={sorted(HUMAN_LOCK_WALLS)}")

        assert env.CLOAK_ACTION_ID == 18, f"Expected cloak id 18 from your dump, got {env.CLOAK_ACTION_ID}"

        print_checkpoint("initial: outside human vision", obs, env, human, yautja)
        assert env._get_agent_position(human) == HUMAN_START
        assert env._get_agent_position(yautja) == YAUTJA_START
        assert human_sees_yautja(obs, env, human, yautja) is False

        if render:
            update_ui(env, "initial: outside human vision")
            env.render()
            time.sleep(1.0)

        # Human at (5,5). Yautja starts south at (15,5).
        # Human view window is 15x15, so distance 10 is outside.
        # Move north by 2 twice: (15,5)->(13,5)->(11,5), distance 6 = visible.
        obs = step_and_assert(
            env, obs,
            label="approach 1: still outside vision",
            y_action=YAUTJA_NORTH_2,
            expected_yautja_pos=(13, 5),
            expected_visible=False,
            render=render,
        )
        obs = step_and_assert(
            env, obs,
            label="approach 2: enters vision uncloaked",
            y_action=YAUTJA_NORTH_2,
            expected_yautja_pos=(11, 5),
            expected_visible=True,
            render=render,
        )

        # Cloak should not move after your env.py patch:
        # custom cloak action must be replaced with yautja no-op action 1 before super().step().
        obs = step_and_assert(
            env, obs,
            label="cloak on: inside vision but hidden",
            y_action=env.CLOAK_ACTION_ID,
            expected_yautja_pos=(11, 5),
            expected_visible=False,
            render=render,
        )
        assert yautja in env.cloaked_agents, "Yautja should be cloaked after CLOAK_ACTION_ID"

        # Continue moving north while cloaked. At distance 4 it should remain hidden.
        obs = step_and_assert(
            env, obs,
            label="cloaked approach: distance 4 hidden",
            y_action=YAUTJA_NORTH_2,
            expected_yautja_pos=(9, 5),
            expected_visible=False,
            render=render,
        )

        # At distance 2, cloak reveal rule should allow human to see yautja again.
        obs = step_and_assert(
            env, obs,
            label="cloaked approach: distance 2 revealed",
            y_action=YAUTJA_NORTH_2,
            expected_yautja_pos=(7, 5),
            expected_visible=True,
            render=render,
        )

        print("\nPASS: forced trajectory and observation assertions behaved as expected.")
        if render:
            time.sleep(2.0)

    finally:
        env.close()


if __name__ == "__main__":
    run_test_1_locked_trajectory(render=True)
