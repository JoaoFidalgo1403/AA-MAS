from __future__ import annotations

import argparse
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pygame

from src.env import parallel_env


def _flatten_obs(obs) -> np.ndarray:
    if isinstance(obs, dict):
        return np.concatenate([np.asarray(v, dtype=np.float32).flatten() for v in obs.values()], axis=0)
    return np.asarray(obs, dtype=np.float32).flatten()


def _flat_obs_space(obs_space):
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
        from agilerl.algorithms.ppo import PPO
        from agilerl.utils.utils import create_population
    except Exception as exc:  # pragma: no cover - import guard only
        raise SystemExit(f"AgileRL import failed: {exc}") from exc

    return DQN, MADDPG, PPO, create_population


def _build_net_config() -> Dict[str, Any]:
    return {
        "encoder_config": {
            "hidden_size": [256, 128],
        }
    }


def _load_controller(algo: str, ckpt: str, env, agent_ids, net_config, device):
    DQN, MADDPG, PPO, create_population = _import_agilerl()

    if algo == "dqn":
        sample_agent = agent_ids[0]
        obs_space = _flat_obs_space(env.observation_space(sample_agent))
        act_space = env.action_space(sample_agent)
        agent = DQN(observation_space=obs_space, action_space=act_space, net_config=net_config, device=device)
        if ckpt:
            agent.load_checkpoint(ckpt)
        agent.set_training_mode(False)
        return ("dqn", agent)

    if algo == "maddpg":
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

    if algo == "ppo":
        sample_agent = agent_ids[0]
        obs_space = _flat_obs_space(env.observation_space(sample_agent))
        act_space = env.action_space(sample_agent)
        ppo_net_config = {"encoder_config": {"hidden_size": [256, 128]}}
        agent = PPO(
            observation_space=obs_space,
            action_space=act_space,
            net_config=ppo_net_config,
            share_encoders=False,
            device=device,
        )
        if ckpt:
            agent.load_checkpoint(ckpt)
        agent.set_training_mode(False)
        return ("ppo", agent)

    raise NotImplementedError(f"Unsupported algo: {algo}")


def _collect_actions(
    observations,
    human_ctrl,
    yautja_ctrl,
    human_ids,
    yautja_ids,
) -> Dict[str, int]:
    actions: Dict[str, int] = {}

    maddpg_controller = None
    if human_ctrl[0] == "maddpg":
        maddpg_controller = human_ctrl[1]
    if yautja_ctrl[0] == "maddpg" and maddpg_controller is None:
        maddpg_controller = yautja_ctrl[1]

    if maddpg_controller is not None:
        processed, _ = maddpg_controller.get_action(observations)
        for aid, action in processed.items():
            actions[aid] = int(np.asarray(action).reshape(-1)[0]) if hasattr(action, "shape") else int(action)

    if human_ctrl[0] == "dqn":
        agent = human_ctrl[1]
        for aid in human_ids:
            if aid not in actions:
                flat_obs = _flatten_obs(observations[aid])
                action = agent.get_action(flat_obs, 0.0)
                actions[aid] = int(np.asarray(action).reshape(-1)[0])
    elif human_ctrl[0] == "ppo":
        agent = human_ctrl[1]
        for aid in human_ids:
            if aid not in actions:
                flat_obs = _flatten_obs(observations[aid])
                action, _, _, _ = agent.get_action(flat_obs)
                actions[aid] = int(action[0]) if isinstance(action, np.ndarray) else int(action)

    if yautja_ctrl[0] == "dqn":
        agent = yautja_ctrl[1]
        for aid in yautja_ids:
            if aid not in actions:
                flat_obs = _flatten_obs(observations[aid])
                action = agent.get_action(flat_obs, 0.0)
                actions[aid] = int(np.asarray(action).reshape(-1)[0])
    elif yautja_ctrl[0] == "ppo":
        agent = yautja_ctrl[1]
        for aid in yautja_ids:
            if aid not in actions:
                flat_obs = _flatten_obs(observations[aid])
                action, _, _, _ = agent.get_action(flat_obs)
                actions[aid] = int(action[0]) if isinstance(action, np.ndarray) else int(action)

    return actions


def _episode_done(observations, terminations, truncations) -> bool:
    if not observations:
        return True
    if terminations and all(
        terminations.get(agent_id, False) or truncations.get(agent_id, False)
        for agent_id in terminations.keys()
    ):
        return True
    return False


def _print_controls() -> None:
    print("\nControls:")
    print("  Space: play/pause")
    print("  N or Right Arrow: step one tick")
    print("  R: reset episode")
    print("  +/-: speed up/down (while playing)")
    print("  Q or Esc: quit")


def _draw_hud(env, step_count: int, rewards: Dict[str, float]) -> None:
    surface = env.unwrapped._render_surface
    if surface is None:
        return

    human_reward = sum(value for agent_id, value in rewards.items() if agent_id.startswith("human"))
    yautja_reward = sum(value for agent_id, value in rewards.items() if agent_id.startswith("yautja"))

    font = pygame.font.Font(None, 22)
    lines = [
        f"Step: {step_count}",
        f"Human reward: {human_reward:.2f}",
        f"Yautja reward: {yautja_reward:.2f}",
    ]

    text_surfaces = [font.render(line, True, (245, 245, 245)) for line in lines]
    padding = 6
    width = max(text.get_width() for text in text_surfaces) + padding * 2
    height = sum(text.get_height() for text in text_surfaces) + padding * 2 + (len(text_surfaces) - 1) * 2

    hud_rect = pygame.Rect(10, 10, width, height)
    pygame.draw.rect(surface, (0, 0, 0), hud_rect, border_radius=6)
    pygame.draw.rect(surface, (255, 255, 255), hud_rect, width=1, border_radius=6)

    y = hud_rect.top + padding
    for text in text_surfaces:
        surface.blit(text, (hud_rect.left + padding, y))
        y += text.get_height() + 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize trained agents with step-by-step controls.")
    parser.add_argument("--human-algo", choices=["dqn", "maddpg", "ppo"], default="dqn")
    parser.add_argument("--human-ckpt", type=str, default="models/baseline_q/human_dqn.pt")
    parser.add_argument("--yautja-algo", choices=["dqn", "maddpg", "ppo"], default="dqn")
    parser.add_argument("--yautja-ckpt", type=str, default="models/baseline_q/yautja_dqn.pt")
    parser.add_argument("--map-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    env = parallel_env(
        render_mode="human",
        seed=args.seed,
        map_size=args.map_size,
        max_cycles=args.max_steps,
    )
    observations, infos = env.reset(seed=args.seed)

    agent_ids = list(env.agents)
    human_ids = [agent_id for agent_id in agent_ids if agent_id.startswith("human")]
    yautja_ids = [agent_id for agent_id in agent_ids if agent_id.startswith("yautja")]

    net_config = _build_net_config()
    human_ctrl = _load_controller(args.human_algo, args.human_ckpt, env, human_ids, net_config, args.device)
    yautja_ctrl = _load_controller(args.yautja_algo, args.yautja_ckpt, env, yautja_ids, net_config, args.device)

    paused = True
    step_once = False
    target_fps = max(1, args.fps)
    step_count = 0
    episode_rewards: Dict[str, float] = {agent_id: 0.0 for agent_id in observations.keys()}

    _print_controls()

    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                    break
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key in (pygame.K_n, pygame.K_RIGHT):
                    step_once = True
                if event.key == pygame.K_r:
                    observations, infos = env.reset(seed=args.seed)
                    step_count = 0
                    episode_rewards = {agent_id: 0.0 for agent_id in observations.keys()}
                    paused = True
                    step_once = False
                if event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    target_fps = min(60, target_fps + 1)
                    print(f"FPS: {target_fps}")
                if event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                    target_fps = max(1, target_fps - 1)
                    print(f"FPS: {target_fps}")

        if not running:
            break

        if paused and not step_once:
            env.render()
            _draw_hud(env, step_count, episode_rewards)
            clock.tick(30)
            continue

        if not observations:
            paused = True
            step_once = False
            env.render()
            _draw_hud(env, step_count, episode_rewards)
            clock.tick(30)
            continue

        actions = _collect_actions(observations, human_ctrl, yautja_ctrl, human_ids, yautja_ids)
        observations, rewards, terminations, truncations, infos = env.step(actions)
        step_count += 1
        for agent_id, reward in rewards.items():
            episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + float(reward)
        env.render()
        _draw_hud(env, step_count, episode_rewards)

        if _episode_done(observations, terminations, truncations):
            paused = True
            step_once = False

        if step_once:
            step_once = False
            clock.tick(30)
        else:
            clock.tick(target_fps)

    env.close()


if __name__ == "__main__":
    main()