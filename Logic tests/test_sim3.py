"""
Scenario test: Human navigates to and completes an extraction zone.

Phases
──────
1. Confirm extraction_target obs is correct (normalised centroid points to zone)
2. Human walks toward the zone step by step using obs signal (greedy)
3. Human enters the zone — extraction counter increments each stay step
4. Human completes extraction after stay_steps — terminated with reward
"""
from __future__ import annotations

import sys
import os
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env import parallel_env

# ── PLACEMENT ────────────────────────────────────────────────────────────────
MAP_SIZE   = 50
HUMAN_COL  = 5
HUMAN_ROW  = 25
ZONE_SIZE  = 3   # must match env config

PAUSE_STEPS = 30

# ── ACTION IDs ───────────────────────────────────────────────────────────────
HUMAN_UP    = 0
HUMAN_DOWN  = 4
HUMAN_STAY  = 2
HUMAN_RIGHT = 3
HUMAN_LEFT  = 1
YAUTJA_STAY = 6

SEP_THIN  = "─" * 62
SEP_THICK = "═" * 62


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_extraction_target(obs_dict, agent_id) -> np.ndarray:
    obs = obs_dict[agent_id]
    if isinstance(obs, dict) and "extraction_target" in obs:
        return obs["extraction_target"]
    return np.zeros(2, dtype=np.float32)


def _visual_pause(env, steps=PAUSE_STEPS):
    for _ in range(steps):
        if env.render_mode == "human":
            env.render()


def _print_phase_header(name: str):
    print(SEP_THICK)
    print(f"  {name}")
    print(SEP_THICK)


# ─────────────────────────────────────────────────────────────────────────────
# Custom map — zone placed randomly by the env, human at fixed start
# ─────────────────────────────────────────────────────────────────────────────

def _fixed_generate_map(env_instance):
    env_instance.foliage_pos      = set()
    env_instance.rock_pos         = set()
    env_instance.extraction_zones = []

    # CRITICAL FIX: Place Yautja (handles[0]) FIRST so internal IDs match registry order
    env_instance.env.add_agents(
        env_instance.handles[0],   # yautja handle
        method="custom",
        pos=[(1, 1)],
    )

    # Place Human (handles[1]) SECOND
    env_instance.env.add_agents(
        env_instance.handles[1],   # human handle
        method="custom",
        pos=[(HUMAN_COL, HUMAN_ROW)],
    )

    # Let the env generate the extraction zone normally (bottom-right area)
    env_instance._generate_extraction_zones()


# ─────────────────────────────────────────────────────────────────────────────
# Scenario
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario():
    print(SEP_THICK)
    print("  HUMAN EXTRACTION — NAVIGATION & EXTRACTION MECHANICS TEST")
    print(SEP_THICK)

    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=MAP_SIZE,
        max_cycles=500,
        render_mode="human",
        seed=123,
    )
    inner = env.unwrapped

    inner.generate_map = lambda: _fixed_generate_map(inner)
    obs, _ = env.reset(seed=123)

    # Force zone active AFTER reset (reset clears active_zone_index)
    inner.active_zone_index = 0

    # Extract agent IDs
    human_id  = next(a for a in env.agents if inner._get_agent_position(a) == (HUMAN_COL, HUMAN_ROW))
    yautja_id = next(a for a in env.agents if inner._get_agent_position(a) == (1, 1))

    # Rebuild obs so extraction_target reflects the now-active zone
    raw_human_obs = obs[human_id]["vision"] if isinstance(obs[human_id], dict) else obs[human_id]
    obs = inner._augment_observations({human_id: raw_human_obs})

    # Read zone dynamically from env — works for any seed
    zone_cells      = set(inner.extraction_zones[inner.active_zone_index])
    stay_steps      = inner.extraction_stay_steps

    # Compute actual centroid from zone cells for display
    zone_xs = [p[0] for p in zone_cells]
    zone_ys = [p[1] for p in zone_cells]
    zone_centroid_x = sum(zone_xs) / len(zone_xs)
    zone_centroid_y = sum(zone_ys) / len(zone_ys)

    print(f"  Agents after reset       : {env.agents}")
    print(f"  Active zone index        : {inner.active_zone_index}")
    print(f"  Extraction zone cells    : {sorted(zone_cells)}")
    print(f"  Zone centroid            : ({zone_centroid_x:.1f}, {zone_centroid_y:.1f})")
    print(f"\n  Human start pos          : ({HUMAN_COL}, {HUMAN_ROW})")
    print(f"  Stay steps required      : {stay_steps}\n")

    for a in env.agents:
        print(f"  {a} pos: {inner._get_agent_position(a)}")
    print()

    _visual_pause(env)

    # ── PHASE 1: Verify extraction_target observation ─────────────────────────
    _print_phase_header("PHASE 1 — EXTRACTION TARGET OBSERVATION CHECK")

    ext_target  = _get_extraction_target(obs, human_id)
    expected_cx = zone_centroid_x / MAP_SIZE
    expected_cy = zone_centroid_y / MAP_SIZE

    print(f"  extraction_target obs : {ext_target}")
    print(f"  Expected [cx, cy]     : [{expected_cx:.4f}, {expected_cy:.4f}]")
    print(f"  Match                 : {np.allclose(ext_target, [expected_cx, expected_cy], atol=1e-3)}")
    print()

    _visual_pause(env)

    # ── PHASE 2: Human navigates toward extraction zone using obs ─────────────
    _print_phase_header("PHASE 2 — HUMAN NAVIGATES TO EXTRACTION ZONE (obs-driven greedy)")

    step = 0
    while human_id in env.agents:
        h_pos      = inner._get_agent_position(human_id)
        ext_target = _get_extraction_target(obs, human_id)
        if isinstance(obs[human_id], dict):
            print(f"  extraction_target raw: {obs[human_id].get('extraction_target')}")
        else:
            print(f"  obs is not a dict — no extraction_target key")
        print(f"  active_zone_index: {inner.active_zone_index}")

        # Decode world coords from normalised obs
        target_col = round(ext_target[0] * MAP_SIZE)
        target_row = round(ext_target[1] * MAP_SIZE)

        in_zone = h_pos in zone_cells

        print(f"  step {step:3d} | human pos: {h_pos} | "
              f"obs target: ({target_col}, {target_row}) | in zone: {in_zone}")

        if in_zone:
            print(f"\n  ✓ Human reached extraction zone in {step} steps.")
            break

        # Greedy: follow the obs signal — close x first, then y
        if h_pos[0] < target_col:
            action = HUMAN_RIGHT
        elif h_pos[0] > target_col:
            action = HUMAN_LEFT
        elif h_pos[1] < target_row:
            action = HUMAN_DOWN
        elif h_pos[1] > target_row:
            action = HUMAN_UP
        else:
            action = HUMAN_STAY

        obs, _, _, _, _ = env.step({human_id: action, yautja_id: YAUTJA_STAY})
        step += 1
        _visual_pause(env, steps=2)

    print()
    _visual_pause(env)

    # ── PHASE 3: Human stays in zone — counter increments ─────────────────────
    _print_phase_header(f"PHASE 3 — HUMAN STAYS IN ZONE ({stay_steps} steps required)")

    for stay in range(stay_steps + 2):
        if human_id not in env.agents:
            break

        h_pos   = inner._get_agent_position(human_id)
        counter = inner.extraction_counters.get(human_id, "—")
        print(f"  stay {stay+1:2d} | human pos: {h_pos} | "
              f"extraction counter: {counter} / {stay_steps}")

        obs, rewards, terminations, _, _ = env.step({human_id: HUMAN_STAY, yautja_id: YAUTJA_STAY})
        _visual_pause(env, steps=5)

        if terminations.get(human_id, False) or human_id not in env.agents:
            print(f"\n  Human reward this step : {rewards.get(human_id, 0.0):.3f}")
            break

    # ── PHASE 4: Extraction outcome ───────────────────────────────────────────
    _print_phase_header("PHASE 4 — EXTRACTION OUTCOME")

    if human_id not in env.agents:
        print("  ✓ Human successfully extracted!")
    else:
        print("  ✗ Human still active — extraction did not complete.")
        print(f"    Counter : {inner.extraction_counters.get(human_id, 0)} / {stay_steps}")
        print("    Check active_zone_index, zone placement, and stay_steps config.")

    _visual_pause(env, steps=PAUSE_STEPS * 2)
    env.close()

    print(SEP_THICK)
    print("  Scenario Complete.")
    print(SEP_THICK)


if __name__ == "__main__":
    run_scenario()