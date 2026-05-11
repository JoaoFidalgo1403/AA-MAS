import numpy as np

from src.env import parallel_env

env = parallel_env(render_mode="human", seed=123, map_size=80, n_humans=20, n_yautja=3)
obs, infos = env.reset(seed=123)

inner = env.unwrapped

HUMAN_WALK_ACTIONS = [
    a for a in range(inner.HUMAN_BASE_ACTION_N)
    if a not in inner.HUMAN_ATTACK_ACTION_IDS
]

print("Human walking/random pool:", HUMAN_WALK_ACTIONS)

for step in range(500):
    actions = {}

    for agent in env.agents:
        if "human" in agent:
            actions[agent] = int(np.random.choice(HUMAN_WALK_ACTIONS))
        elif "yautja" in agent:
            actions[agent] = int(env.action_space(agent).sample())

    obs, rewards, terminations, truncations, infos = env.step(actions)
    env.render()

    if not env.agents:
        break

env.close()