"""Evaluate cross-play between saved agent checkpoints (MADDPG, DQN, and PPO supported).

Usage examples:
  python eval.py --human-algo ppo --human-ckpt models/ppo/human_ippo.pt \
                 --yautja-algo dqn --yautja-ckpt models/baseline_q/yautja_dqn.pt \
                 --episodes 100
"""
from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np
import torch

from src.env import parallel_env


def _flatten_obs(obs) -> np.ndarray:
	"""Flatten a dict or array observation into a single 1-D float32 array."""
	if isinstance(obs, dict):
		return np.concatenate([np.asarray(v, dtype=np.float32).flatten() for v in obs.values()], axis=0)
	return np.asarray(obs, dtype=np.float32).flatten()


def _flat_obs_space(obs_space):
	"""Return a flat Box observation space matching the flattened obs shape."""
	from gymnasium import spaces
	if isinstance(obs_space, spaces.Dict):
		flat_size = sum(int(np.prod(v.shape)) for v in obs_space.spaces.values())
	else:
		flat_size = int(np.prod(obs_space.shape))
	return spaces.Box(low=-np.inf, high=np.inf, shape=(flat_size,), dtype=np.float32)


def _import_agilerl():
    try:
        from agilerl.algorithms.dqn import DQN
        from agilerl.algorithms.maddpg import MADDPG
        from agilerl.utils.utils import create_population
    except Exception as exc:  # pragma: no cover - import guard only
        raise SystemExit(f"AgileRL import failed: {exc}") from exc

    return DQN, MADDPG, create_population


def load_controller(algo: str, ckpt: str, env, agent_ids, net_config, device):
    DQN, MADDPG, create_population = _import_agilerl()

    if algo == "dqn":
        sample_agent = agent_ids[0]
        obs_space = env.observation_space(sample_agent)
        act_space = env.action_space(sample_agent)
        agent = DQN(observation_space=obs_space, action_space=act_space, net_config=net_config, device=device)
        if ckpt:
            agent.load_checkpoint(ckpt)
        agent.set_training_mode(False)
        return ("dqn", agent)

    elif algo == "maddpg":
        observation_spaces = [env.observation_space(agent) for agent in agent_ids]
        action_spaces = [env.action_space(agent) for agent in agent_ids]
        init_hp = {
            "POPULATION_SIZE": 1,
            "ALGO": "MADDPG",
            "AGENT_IDS": agent_ids,
            "BATCH_SIZE": 1,
        }
        agent = create_population(
            "MADDPG",
            net_config,
            init_hp,
            observation_space=observation_spaces,
            action_space=action_spaces,
            population_size=1,
            num_envs=1,
            device=device,
        )[0]
        if ckpt:
            agent.load_checkpoint(ckpt)
        agent.set_training_mode(False)
        return ("maddpg", agent)

    elif algo == "ppo":
        from agilerl.algorithms.ppo import PPO
        sample_agent = agent_ids[0]
        
        # PPO requires the flattened vector space definition
        obs_space = _flat_obs_space(env.observation_space(sample_agent))
        act_space = env.action_space(sample_agent)
        
        # PPO requires the exact flat MLP config used during your successful training run
        ppo_net_config = {
            "encoder_config": {
                "hidden_size": [256, 128]
            }
        }
        agent = PPO(
            observation_space=obs_space,
            action_space=act_space,
            net_config=ppo_net_config,
            share_encoders=False,
            device=device
        )
        if ckpt:
            agent.load_checkpoint(ckpt)
        agent.set_training_mode(False)
        return ("ppo", agent)

    else:
        raise NotImplementedError(f"Unsupported algo for eval: {algo}")


def load_pool(algo: str, ckpt_or_dir: str, env, agent_ids, net_config, device):
    controllers = []
    if ckpt_or_dir is None:
        return controllers

    if os.path.isdir(ckpt_or_dir):
        files = sorted([os.path.join(ckpt_or_dir, f) for f in os.listdir(ckpt_or_dir) if f.endswith('.pt') or f.endswith('.pth')])
        for f in files:
            controllers.append(load_controller(algo, f, env, agent_ids, net_config, device))
    else:
        controllers.append(load_controller(algo, ckpt_or_dir, env, agent_ids, net_config, device))

    return controllers


def evaluate_pair(human_pool, yautja_pool, episodes, seed, device, ensemble_mode: str = "sample"):
    env = parallel_env(render_mode=None, seed=seed)
    agent_ids = list(env.agents)
    human_ids = [a for a in agent_ids if a.startswith("human")]
    yautja_ids = [a for a in agent_ids if a.startswith("yautja")]

    if not human_pool or not yautja_pool:
        raise RuntimeError("Both human and yautja pools must be non-empty lists of controllers.")

    stats = {"human_wins": 0, "yautja_wins": 0, "human_rewards": [], "yautja_rewards": []}

    pairs = None
    if ensemble_mode == "round_robin":
        from itertools import product
        pairs = list(product(range(len(human_pool)), range(len(yautja_pool))))

    for ep in range(episodes):
        obs, _ = env.reset()
        ep_rewards = {aid: 0.0 for aid in obs.keys()}

        done = False
        steps = 0
        while not done and steps < env.max_cycles:
            actions: Dict[str, int] = {}

            if ensemble_mode == "round_robin":
                pair_idx = pairs[ep % len(pairs)]
                h_idx, y_idx = pair_idx
            else:
                import random
                h_idx = random.randrange(len(human_pool))
                y_idx = random.randrange(len(yautja_pool))

            human_ctrl = human_pool[h_idx]
            yautja_ctrl = yautja_pool[y_idx]

            # Handle MADDPG feature maps if active
            maddpg_actions = None
            maddpg_controller = None
            if human_ctrl[0] == "maddpg":
                maddpg_controller = human_ctrl[1]
            if yautja_ctrl[0] == "maddpg":
                if maddpg_controller is None:
                    maddpg_controller = yautja_ctrl[1]

            if maddpg_controller is not None:
                processed, raw = maddpg_controller.get_action(obs)
                maddpg_actions = processed

            if maddpg_actions is not None:
                for aid, a in maddpg_actions.items():
                    actions[aid] = int(np.asarray(a).reshape(-1)[0]) if hasattr(a, "shape") else int(a)

            # ─── HUMAN SELECTION ─────────────────────────────────────────────────
            if human_ctrl[0] == "dqn":
                agent = human_ctrl[1]
                for aid in human_ids:
                    if aid not in actions:
                        a = agent.get_action(obs[aid], 0.0)
                        actions[aid] = int(np.asarray(a).reshape(-1)[0])

            elif human_ctrl[0] == "ppo":
                agent = human_ctrl[1]
                for aid in human_ids:
                    if aid not in actions:
                        # PPO requires individual flattened vector parsing
                        flat_obs = _flatten_obs(obs[aid])
                        a, _, _, _ = agent.get_action(flat_obs)
                        actions[aid] = int(a[0]) if isinstance(a, np.ndarray) else int(a)

            # ─── YAUTJA SELECTION ───────────────────────────────────────────────
            if yautja_ctrl[0] == "dqn":
                agent = yautja_ctrl[1]
                for aid in yautja_ids:
                    if aid not in actions:
                        a = agent.get_action(obs[aid], 0.0)
                        actions[aid] = int(np.asarray(a).reshape(-1)[0])

            elif yautja_ctrl[0] == "ppo":
                agent = yautja_ctrl[1]
                for aid in yautja_ids:
                    if aid not in actions:
                        # PPO requires individual flattened vector parsing
                        flat_obs = _flatten_obs(obs[aid])
                        a, _, _, _ = agent.get_action(flat_obs)
                        actions[aid] = int(a[0]) if isinstance(a, np.ndarray) else int(a)

            next_obs, rewards, terminations, truncations, info = env.step(actions)

            for aid in ep_rewards.keys():
                ep_rewards[aid] += float(rewards.get(aid, 0.0))

            obs = next_obs
            steps += 1

            if all(terminations.get(aid, False) or truncations.get(aid, False) for aid in agent_ids):
                done = True

        human_sum = sum(ep_rewards[aid] for aid in human_ids)
        yautja_sum = sum(ep_rewards[aid] for aid in yautja_ids)
        stats["human_rewards"].append(human_sum)
        stats["yautja_rewards"].append(yautja_sum)
        if human_sum > yautja_sum:
            stats["human_wins"] += 1
        elif yautja_sum > human_sum:
            stats["yautja_wins"] += 1

    env.close()

    print(f"Evaluated {episodes} episodes. Human wins: {stats['human_wins']}, Yautja wins: {stats['yautja_wins']}")
    print(f"Human reward mean/std: {np.mean(stats['human_rewards']):.3f} ± {np.std(stats['human_rewards']):.3f}")
    print(f"Yautja reward mean/std: {np.mean(stats['yautja_rewards']):.3f} ± {np.std(stats['yautja_rewards']):.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate cross-play between saved agents")
    parser.add_argument("--human-algo", choices=["dqn", "maddpg", "ppo"], required=True)
    parser.add_argument("--human-ckpt", type=str, default=None, help="Path to checkpoint or directory of checkpoints for human pool")
    parser.add_argument("--yautja-algo", choices=["dqn", "maddpg", "ppo"], required=True)
    parser.add_argument("--yautja-ckpt", type=str, default=None, help="Path to checkpoint or directory of checkpoints for yautja pool")
    parser.add_argument("--ensemble-mode", choices=["sample", "round_robin"], default="sample")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    env = parallel_env(render_mode=None, seed=args.seed)
    agent_ids = list(env.agents)
    human_ids = [a for a in agent_ids if a.startswith("human")]
    yautja_ids = [a for a in agent_ids if a.startswith("yautja")]

    # Baseline network configuration for DQN/MADDPG (Image/Grid parsing)
    baseline_net_config = {
        "latent_dim": 128,
        "encoder_config": {"channel_size": [16, 32], "kernel_size": [2, 2], "stride_size": [1, 1]},
        "head_config": {"hidden_size": [128]},
    }

    human_pool = load_pool(args.human_algo, args.human_ckpt, env, human_ids, baseline_net_config, args.device)
    yautja_pool = load_pool(args.yautja_algo, args.yautja_ckpt, env, yautja_ids, baseline_net_config, args.device)

    evaluate_pair(human_pool, yautja_pool, args.episodes, args.seed, args.device, ensemble_mode=args.ensemble_mode)


if __name__ == "__main__":
    main()