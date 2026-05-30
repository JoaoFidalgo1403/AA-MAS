"""
Evaluation tool for DQN / IPPO agents trained with train.py.
Mirrors train.py exactly: same obs flattening, same net config, same spaces.
"""

from __future__ import annotations

import argparse
import time
import os
from typing import List, Tuple

import numpy as np
import torch
from gymnasium import spaces

from src.env import parallel_env

# ── Patch AgileRL image normalization — obs is already float32, no scaling needed ──
import agilerl.utils.algo_utils

def _passthrough_normalization(observation, observation_space):
    if isinstance(observation, np.ndarray):
        return observation.astype(np.float32)
    return observation.float()

agilerl.utils.algo_utils.apply_image_normalization = _passthrough_normalization
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Helpers — must match train.py exactly
# ─────────────────────────────────────────────────────────────────────────────

def _flatten_obs(obs) -> np.ndarray:
    """Flatten a dict or array observation into a single 1-D float32 array."""
    if isinstance(obs, dict):
        return np.concatenate([np.asarray(v, dtype=np.float32).flatten() for v in obs.values()], axis=0)
    return np.asarray(obs, dtype=np.float32).flatten()


def _flat_obs_space(obs_space):
    """Return a flat Box observation space matching the flattened obs shape.
    Bounds are 0/1 so AgileRL does not trigger its image normalization path."""
    if isinstance(obs_space, spaces.Dict):
        flat_size = sum(int(np.prod(v.shape)) for v in obs_space.spaces.values())
    else:
        flat_size = int(np.prod(obs_space.shape))
    return spaces.Box(low=0.0, high=1.0, shape=(flat_size,), dtype=np.float32)


def _build_net_config():
    """Must match train.py exactly so checkpoint weights load correctly."""
    return {
        "encoder_config": {
            "hidden_size": [256, 128]
        }
    }


def _group_agent_ids(agent_ids: List[str]) -> Tuple[List[str], List[str]]:
    humans  = [a for a in agent_ids if a.startswith("human")]
    yautja  = [a for a in agent_ids if a.startswith("yautja")]
    return humans, yautja


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def _load_dqn(ckpt_path: str, obs_space, action_space, device: str):
    from agilerl.algorithms.dqn import DQN
    agent = DQN(
        observation_space=obs_space,
        action_space=action_space,
        net_config=_build_net_config(),
        device=device,
    )
    agent.load_checkpoint(ckpt_path)
    agent.set_training_mode(False)
    return agent


def _load_ippo(ckpt_path: str, obs_space, action_space, device: str):
    from agilerl.algorithms.ppo import PPO
    agent = PPO(
        observation_space=obs_space,
        action_space=action_space,
        net_config=_build_net_config(),
        share_encoders=False,
        device=device,
    )
    agent.load_checkpoint(ckpt_path)
    agent.set_training_mode(False)
    return agent


# ─────────────────────────────────────────────────────────────────────────────
# Eval loop
# ─────────────────────────────────────────────────────────────────────────────

def run_eval(args):
    env = parallel_env(
        render_mode="human",
        seed=args.seed,
        map_size=args.map_size,
        n_humans=args.n_humans,
        n_yautja=args.n_yautja,
    )
    obs, _ = env.reset(seed=args.seed)

    agent_ids           = list(env.possible_agents)
    human_ids, yautja_ids = _group_agent_ids(agent_ids)

    # Build flat obs spaces — same as train.py
    human_flat_space  = _flat_obs_space(env.observation_spaces[human_ids[0]])
    yautja_flat_space = _flat_obs_space(env.observation_spaces[yautja_ids[0]])

    # Load agents using the correct algo
    loader = _load_dqn if args.algo == "dqn" else _load_ippo

    print(f"  Loading human  checkpoint : {args.human_ckpt}")
    human_agent = loader(args.human_ckpt,  human_flat_space,  env.action_spaces[human_ids[0]],  args.device)

    print(f"  Loading yautja checkpoint : {args.yautja_ckpt}")
    yautja_agent = loader(args.yautja_ckpt, yautja_flat_space, env.action_spaces[yautja_ids[0]], args.device)

    frame_delay = 1.0 / args.fps
    all_human_rewards  = []
    all_yautja_rewards = []

    sep = "═" * 62
    print(f"\n{sep}")
    print(f"  EVAL — {args.algo.upper()} | {args.episodes} episodes")
    print(sep)

    for ep in range(args.episodes):
        obs, _ = env.reset()
        ep_rewards = {aid: 0.0 for aid in agent_ids}
        steps = 0

        while steps < env.max_cycles:
            env.render()
            time.sleep(frame_delay)

            actions = {}
            for aid in list(obs.keys()):
                agent     = human_agent if aid.startswith("human") else yautja_agent
                flat_obs  = _flatten_obs(obs[aid])

                if args.algo == "dqn":
                    act = agent.get_action(flat_obs, epsilon=0.0)
                else:
                    act, _, _, _ = agent.get_action(flat_obs)

                actions[aid] = int(np.asarray(act).reshape(-1)[0])

            next_obs, rewards, terminations, truncations, _ = env.step(actions)

            for aid in actions:
                ep_rewards[aid] += float(rewards.get(aid, 0.0))

            obs   = next_obs
            steps += 1

            if all(terminations.get(aid, False) or truncations.get(aid, False) for aid in agent_ids):
                break

        human_sum  = sum(ep_rewards[a] for a in human_ids)
        yautja_sum = sum(ep_rewards[a] for a in yautja_ids)
        all_human_rewards.append(human_sum)
        all_yautja_rewards.append(yautja_sum)

        print(f"  ep {ep+1:02d} | steps {steps:04d} | "
              f"human: {human_sum:8.2f} | yautja: {yautja_sum:8.2f}")

    env.close()

    print(f"\n{sep}")
    print("  RESULTS")
    print(sep)
    print(f"  Episodes          : {args.episodes}")
    print(f"  Human  mean ± std : {np.mean(all_human_rewards):.2f} ± {np.std(all_human_rewards):.2f}")
    print(f"  Yautja mean ± std : {np.mean(all_yautja_rewards):.2f} ± {np.std(all_yautja_rewards):.2f}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained DQN / IPPO agents")
    parser.add_argument("--algo",        choices=["dqn", "ippo"], default="ippo", help="Algorithm used during training")
    parser.add_argument("--human-ckpt",  type=str, required=True,  help="Path to human checkpoint .pt")
    parser.add_argument("--yautja-ckpt", type=str, required=True,  help="Path to yautja checkpoint .pt")
    parser.add_argument("--episodes",    type=int, default=10)
    parser.add_argument("--fps",         type=int, default=12)
    parser.add_argument("--seed",        type=int, default=None)
    parser.add_argument("--device",      type=str, default="cpu")
    parser.add_argument("--map-size",    type=int, default=50,   help="Must match the value used during training")
    parser.add_argument("--n-humans",    type=int, default=10,    help="Must match the value used during training")
    parser.add_argument("--n-yautja",    type=int, default=2,    help="Must match the value used during training")
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()