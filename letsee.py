from pathlib import Path
from src.env import parallel_env

CONFIG_DIR = Path(__file__).resolve().parent / "config"

env = parallel_env(
    render_mode="human",
    config_dir=CONFIG_DIR,
)

observations, _ = env.reset()

for step in range(500):
    actions = {agent: env.action_spaces[agent].sample() for agent in env.agents}
    env.step(actions)
    env.render()
    if not env.agents:
        break

env.close()