"""
Checkpoint-sweep evaluation + plotting.

Runs trained agents headlessly across a series of training checkpoints
(models/<run>/step_<N>/...) and produces matplotlib figures:

  1. kills-vs-extractions : yautja kills and humans extracted per episode,
     as a function of training steps  (our "who is winning the arms race" view).
  2. reward-curve         : a simplified version of the autocurricula reward
     plot — mean team reward ± std band over training steps, humans vs yautja.

It also dumps the raw per-episode metrics to a CSV so the figures can be
regenerated / restyled without re-running the (slow) evaluation.

Examples
--------
  # sweep every checkpoint under models/dqn, 20 episodes each
  python plot_eval.py --models-dir models/dqn --episodes 20 --out report/figs

  # regenerate the plots from an existing CSV without re-evaluating
  python plot_eval.py --from-csv report/figs/checkpoint_metrics.csv --out report/figs
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse the exact loaders / obs handling from eval.py so checkpoints load the
# same way they do for the interactive/GIF evaluation.
from eval import (
    _build_net_config,      # noqa: F401  (kept for parity / future use)
    _flat_obs_space,
    _flatten_obs,
    _group_agent_ids,
    _load_dqn,
    _load_ippo,
)
from src.env import parallel_env


# Team colours chosen to echo the autocurricula figure (humans ~ blue "hiders",
# yautja ~ red "seekers").
HUMAN_COLOR = "#3b9ae1"
YAUTJA_COLOR = "#d6443c"

# Autocurriculum phases for the ippo_v3 run, mirroring the shaded bands of the
# hide-and-seek figure. Each entry is (x_start, x_end, label, colour) with x in
# millions of training steps. Edit these boundaries when analysing a new run;
# the bands are drawn by default (pass --no-phases to disable).
PHASES = [
    (0.30, 0.50, "Random", "#f4cccc"),
    (0.50, 1.50, "Predator\nexploits", "#fff2cc"),
    (1.50, 2.00, "Mobbing", "#d9ead3"),
    (2.00, 3.00, "Predator\nadapts", "#cfe2f3"),
    (3.00, 5.20, "Equilibrium", "#ead1dc"),
]


def _draw_phases(ax) -> None:
    """Shade the autocurriculum phases behind the curves and label them."""
    trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction
    for x0, x1, label, color in PHASES:
        ax.axvspan(x0, x1, color=color, alpha=0.55, lw=0, zorder=0)
        rot = 90 if (x1 - x0) < 0.35 else 0
        ax.text((x0 + x1) / 2, 0.97, label, transform=trans, ha="center",
                va="top", fontsize=7, color="0.25", rotation=rot, zorder=1)
    ax.set_xlim(PHASES[0][0], PHASES[-1][1])


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint discovery
# ─────────────────────────────────────────────────────────────────────────────

_STEP_RE = re.compile(r"step_(\d+)")


def _ckpt_pair(directory: Path, algo: str) -> Optional[Tuple[Path, Path]]:
    """Return (human_ckpt, yautja_ckpt) inside `directory` if both exist."""
    suffix = "dqn" if algo == "dqn" else "ippo"
    human = directory / f"human_{suffix}.pt"
    yautja = directory / f"yautja_{suffix}.pt"
    if human.exists() and yautja.exists():
        return human, yautja
    return None


def discover_checkpoints(models_dir: Path, algo: str,
                         include_final: bool = False) -> List[Tuple[int, Path, Path]]:
    """Find (step, human_ckpt, yautja_ckpt) triples under `models_dir`.

    Looks for `step_<N>/` subdirectories. If `include_final` is set and the
    run's root directory itself holds a checkpoint pair (the final saved model,
    with no step number of its own), it is appended as an extra point at
    max(step)+1 so it sorts last.
    """
    found: List[Tuple[int, Path, Path]] = []
    for sub in sorted(models_dir.iterdir()):
        if not sub.is_dir():
            continue
        m = _STEP_RE.fullmatch(sub.name)
        if not m:
            continue
        pair = _ckpt_pair(sub, algo)
        if pair:
            found.append((int(m.group(1)), pair[0], pair[1]))

    found.sort(key=lambda t: t[0])

    if include_final:
        root_pair = _ckpt_pair(models_dir, algo)
        if root_pair:
            final_step = (found[-1][0] + 1) if found else 0
            # Avoid duplicating a step dir that already points at the same file.
            already = {p[1].resolve() for p in found}
            if root_pair[0].resolve() not in already:
                found.append((final_step, root_pair[0], root_pair[1]))

    return found


# ─────────────────────────────────────────────────────────────────────────────
# Headless evaluation of a single checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_checkpoint(human_ckpt: Path, yautja_ckpt: Path, args) -> List[Dict[str, float]]:
    """Run `args.episodes` headless episodes and return per-episode metrics."""
    env = parallel_env(
        render_mode=None,
        seed=args.seed,
        map_size=args.map_size,
        n_humans=args.n_humans,
        n_yautja=args.n_yautja,
        clean_rewards=args.clean_rewards,
    )
    env.reset(seed=args.seed)

    agent_ids = list(env.possible_agents)
    human_ids, yautja_ids = _group_agent_ids(agent_ids)

    human_flat_space = _flat_obs_space(env.observation_spaces[human_ids[0]])
    yautja_flat_space = _flat_obs_space(env.observation_spaces[yautja_ids[0]])

    loader = _load_dqn if args.algo == "dqn" else _load_ippo
    human_agent = loader(str(human_ckpt), human_flat_space, env.action_spaces[human_ids[0]], args.device)
    yautja_agent = loader(str(yautja_ckpt), yautja_flat_space, env.action_spaces[yautja_ids[0]], args.device)

    episodes: List[Dict[str, float]] = []

    for ep in range(args.episodes):
        ep_seed = args.seed + ep if args.seed is not None else None
        obs, _ = env.reset(seed=ep_seed)
        ep_rewards = {aid: 0.0 for aid in agent_ids}
        # `accounted` holds every human whose fate is already decided this
        # episode. Extracted humans linger as "zombies" (still alive in the C++
        # core) and can briefly reappear in `obs`, so without this guard they'd
        # be recounted as kills when they vanish a second time.
        extracted: set[str] = set()
        killed: set[str] = set()
        predator_killed = False
        steps = 0
        n_humans = len(human_ids)

        while steps < env.max_cycles:
            if not obs:
                break

            humans_before = {a for a in obs if a.startswith("human")}

            actions = {}
            for aid in list(obs.keys()):
                agent = human_agent if aid.startswith("human") else yautja_agent
                flat_obs = _flatten_obs(obs[aid])
                if args.algo == "dqn":
                    act = agent.get_action(flat_obs, epsilon=0.0)
                else:
                    act, _, _, _ = agent.get_action(flat_obs)
                actions[aid] = int(np.asarray(act).reshape(-1)[0])

            next_obs, rewards, terminations, truncations, _ = env.step(actions)

            for aid in actions:
                ep_rewards[aid] += float(rewards.get(aid, 0.0))

            last_ex = getattr(env, "last_extracted", []) or []
            extracted.update(last_ex)

            # Humans that vanished this step and aren't already accounted for were
            # killed by the yautja — unless the episode ended because the humans
            # wiped out the predator (the "escape" path clears all agents), in
            # which case the survivors escaped rather than died.
            humans_after = {a for a in next_obs if a.startswith("human")}
            accounted = extracted | killed
            removed = humans_before - humans_after - accounted
            # The predator is dead iff it has no live position in the C++ core —
            # the same signal the env's "escape" path uses. Checking env.agents
            # is unreliable: the predator is also dropped from `agents` when the
            # last human dies (it is truncated, not killed).
            pos_cache = getattr(env, "_pos_cache", None) or {}
            predator_alive = any("yautja" in k for k in pos_cache)
            # Humans wiping out the predator clears all agents and empties the
            # obs dict: those survivors escaped, they were not killed.
            escaped_now = (not next_obs) and (not predator_alive)
            if removed and not escaped_now:
                killed.update(removed)
            if escaped_now:
                predator_killed = True

            obs = next_obs
            steps += 1

        # Humans win either by extracting or by killing the predator and
        # escaping; the rest are kills. Escapes aren't flagged per-agent, so we
        # back them out of the population balance.
        escaped = max(0, n_humans - len(extracted) - len(killed)) if predator_killed else 0

        episodes.append({
            "human_reward": sum(ep_rewards[a] for a in human_ids),
            "yautja_reward": sum(ep_rewards[a] for a in yautja_ids),
            "extraction_count": float(len(extracted)),
            "yautja_kills": float(len(killed)),
            "predator_killed": float(predator_killed),
            "escaped": float(escaped),
            "survival_steps": float(steps),
        })

    env.close()
    return episodes


# ─────────────────────────────────────────────────────────────────────────────
# CSV I/O
# ─────────────────────────────────────────────────────────────────────────────

_CSV_FIELDS = ["step", "episode", "human_reward", "yautja_reward",
               "extraction_count", "yautja_kills", "predator_killed",
               "escaped", "survival_steps"]


def write_csv(rows: List[Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv] wrote {len(rows)} rows → {path}")


def read_csv(path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: float(r[k]) for k in _CSV_FIELDS})
    return rows


def _aggregate(rows: List[Dict[str, float]], key: str
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (steps, mean, std) for metric `key`, grouped by training step."""
    by_step: Dict[float, List[float]] = {}
    for r in rows:
        by_step.setdefault(r["step"], []).append(r[key])
    steps = np.array(sorted(by_step))
    mean = np.array([np.mean(by_step[s]) for s in steps])
    std = np.array([np.std(by_step[s]) for s in steps])
    return steps, mean, std


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

ESCAPE_COLOR = "#3aa657"


def plot_kills_vs_extractions(rows: List[Dict[str, float]], out: Path,
                              phases: bool = False) -> None:
    """Fate of the ten humans per episode across training: killed by the
    predator, extracted, or escaped after the team killed the predator."""
    import matplotlib.pyplot as plt

    series = [
        ("yautja_kills", "Killed by Yautja", YAUTJA_COLOR),
        ("extraction_count", "Extracted", HUMAN_COLOR),
        ("escaped", "Escaped (predator killed)", ESCAPE_COLOR),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if phases:
        _draw_phases(ax)
    for key, label, color in series:
        steps, mean, std = _aggregate(rows, key)
        x = steps / 1e6
        ax.plot(x, mean, "-o", color=color, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13)

    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Humans per episode")
    ax.set_title("Episode outcomes across training")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              facecolor="white", edgecolor="none")
    fig.tight_layout()

    path = out / "kills_vs_extractions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [fig] {path}")


def plot_reward_curve(rows: List[Dict[str, float]], out: Path,
                      phases: bool = False) -> None:
    """Simplified autocurricula-style reward plot: mean ± std band per team."""
    import matplotlib.pyplot as plt

    h_steps, h_mean, h_std = _aggregate(rows, "human_reward")
    y_steps, y_mean, y_std = _aggregate(rows, "yautja_reward")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if phases:
        _draw_phases(ax)

    hx = h_steps / 1e6
    ax.plot(hx, h_mean, color=HUMAN_COLOR, lw=2, label="Humans")
    ax.fill_between(hx, h_mean - h_std, h_mean + h_std, color=HUMAN_COLOR, alpha=0.18)

    yx = y_steps / 1e6
    ax.plot(yx, y_mean, color=YAUTJA_COLOR, lw=2, label="Yautja")
    ax.fill_between(yx, y_mean - y_std, y_mean + y_std, color=YAUTJA_COLOR, alpha=0.18)

    ax.axhline(0, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Episode reward")
    ax.set_title("Team reward across training")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    path = out / "reward_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [fig] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Sweep checkpoints and plot evaluation metrics.")
    p.add_argument("--models-dir", type=str, help="Run directory containing step_<N>/ checkpoints.")
    p.add_argument("--from-csv", type=str, default=None,
                   help="Skip evaluation and plot from a previously written CSV.")
    p.add_argument("--out", type=str, default="report/figs", help="Output directory for figures/CSV.")
    p.add_argument("--algo", choices=["dqn", "ippo"], default="ippo")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--map-size", type=int, default=50)
    p.add_argument("--n-humans", type=int, default=10)
    p.add_argument("--n-yautja", type=int, default=1)
    p.add_argument("--include-final", action="store_true",
                   help="Also evaluate the run-root (final) checkpoint, plotted "
                        "one step past the last step_<N>/ snapshot.")
    p.add_argument("--phases", action=argparse.BooleanOptionalAction, default=True,
                   help="Overlay the labelled autocurriculum phase bands (see PHASES). "
                        "On by default; pass --no-phases to disable.")
    p.add_argument("--clean-rewards", action=argparse.BooleanOptionalAction, default=True,
                   help="Score on the zero-sum terminal core only (strip per-hit, "
                        "per-step, escape, and plasma-kill asymmetries). On by default.")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        rows = read_csv(Path(args.from_csv))
        print(f"Loaded {len(rows)} rows from {args.from_csv}")
    else:
        if not args.models_dir:
            p.error("--models-dir is required unless --from-csv is given")
        models_dir = Path(args.models_dir)
        ckpts = discover_checkpoints(models_dir, args.algo, include_final=args.include_final)
        if not ckpts:
            raise SystemExit(f"No '{args.algo}' checkpoints found under {models_dir}")

        print(f"Found {len(ckpts)} checkpoints: {[s for s, _, _ in ckpts]}")
        rows: List[Dict[str, float]] = []
        for step, human_ckpt, yautja_ckpt in ckpts:
            print(f"\n► step {step:>9} — {args.episodes} episodes")
            episodes = evaluate_checkpoint(human_ckpt, yautja_ckpt, args)
            for ep_idx, m in enumerate(episodes):
                row = {"step": float(step), "episode": float(ep_idx), **m}
                rows.append(row)
            km = np.mean([m["yautja_kills"] for m in episodes])
            em = np.mean([m["extraction_count"] for m in episodes])
            print(f"    mean kills {km:.2f} | mean extractions {em:.2f}")

        write_csv(rows, out / "checkpoint_metrics.csv")

    print("\nRendering figures…")
    plot_kills_vs_extractions(rows, out, phases=args.phases)
    plot_reward_curve(rows, out, phases=args.phases)
    print("\nDone.")


if __name__ == "__main__":
    main()
