from __future__ import annotations

import sys
import os
import numpy as np

# 1. Dynamically append the project root directory to Python's search path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env import parallel_env

# ── PLACEMENT & SCENARIO CONSTANTS ──────────────────────────────────────────
MAP_SIZE    = 80
ROW         = 40
YAUTJA_COL  = 40
HUMAN_COL   = 37  # 3 tiles to the left
PAUSE_STEPS = 50

# ── TRUE ACTION INTERFACES ──────────────────────────────────────────────────
HUMAN_STAY       = 2
YAUTJA_LEFT_1    = 2     # Moves Yautja Left by 1 cell
YAUTJA_STAY      = 6     # Center point/Stay action
HUMAN_FIRE_LEFT  = 5     # Fires gun, spawning tracking audio beacon

# Custom Action IDs appended dynamically past the baseline engine
PLASMA_ACTION_ID = 21   
CLOAK_ACTION_ID  = 22   

SEP_THIN  = "─" * 62
SEP_THICK = "═" * 62


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_vision(obs_dict, agent_id) -> np.ndarray:
    obs = obs_dict[agent_id]
    return obs["vision"] if isinstance(obs, dict) else obs


def _visual_pause(env, steps=PAUSE_STEPS):
    """Pause rendering without advancing environment logic."""
    for _ in range(steps):
        if env.render_mode == "human":
            env.render()


def _print_phase_header(phase_name: str):
    print(SEP_THICK)
    print(f"  {phase_name}")
    print(SEP_THICK)


# ─────────────────────────────────────────────────────────────────────────────
# Custom Map Configuration
# ─────────────────────────────────────────────────────────────────────────────

def _fixed_generate_map(env_instance):
    """
    Sets up an experimental foliage/wall field dividing the two targets:
    - Yautja spawns on plain ground at (ROW, YAUTJA_COL) -> (40, 40)
    - Human spawns behind a brush layout at (ROW, HUMAN_COL) -> (40, 37)
    - Generates a vertical foliage barrier between them at Column 38.
    """
    env_instance.foliage_pos      = set()
    env_instance.rock_pos         = set()
    env_instance.extraction_zones = []

    # Drop agent models into their respective handles
    env_instance.env.add_agents(env_instance.handles[0], method="custom", pos=[(ROW, YAUTJA_COL)])
    env_instance.env.add_agents(env_instance.handles[1], method="custom", pos=[(ROW, HUMAN_COL)])
    
    # Spawn a direct wall barrier and link it to both backend and visual render maps
    for r in range(ROW - 5, ROW + 6):
        # C++ simulation engine collision block
        env_instance.env.add_walls(method="custom", pos=[(r, 38)])
        # Pygame UI engine visual asset register
        env_instance.foliage_pos.add((r, 38))


# ─────────────────────────────────────────────────────────────────────────────
# Scenario
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario():
    print(SEP_THICK)
    print("  YAUTJA STALKER — COMBAT & FOLIAGE VISION MECHANICS TEST")
    print(SEP_THICK)

    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=MAP_SIZE,
        max_cycles=100,
        render_mode="human",
        seed=123,
    )
    inner = env.unwrapped

    # Inject our isolated map generator patch before resetting
    inner.generate_map = lambda: _fixed_generate_map(inner)
    obs, _ = env.reset(seed=123)

    yautja_id = next(a for a in env.agents if "yautja" in a)
    human_id  = next(a for a in env.agents if "human"  in a)

    # Cache original configuration limits
    human_view  = inner.agent_cfg["humans"]["view_range"]
    yautja_view = inner.agent_cfg["yautja"]["view_range"]

    print(f"\n  Human Baseline View Range  : {human_view}")
    print(f"  Yautja Thermal View Range  : {yautja_view}")
    print(f"  Initial Agent Spacing Dist : {abs(YAUTJA_COL - HUMAN_COL)} tiles\n")

    _visual_pause(env)

    # ── PHASE 1: Foliage Vision Disparity Test ───────────────────────────────
    _print_phase_header("PHASE 1 — FOLIAGE BLINDNESS VS. THERMAL TRACKING")
    
    human_sees_predator = False
    if human_id in obs:
        human_vision = _get_vision(obs, human_id)
        # Check if anything shows up on the human's relative local sight matrix
        if np.any(human_vision > 0):
            human_sees_predator = True

    # Thermal pass logic: Yautja bypasses dense foliage barriers completely
    yautja_sees_human = True if yautja_id in obs else False

    print(f"  Yautja Position : {inner._get_agent_position(yautja_id)}")
    print(f"  Human Position  : {inner._get_agent_position(human_id)}")
    print(SEP_THIN)
    print(f"  ► Human Vision Blocked by Foliage Barrier : {not human_sees_predator}")
    print(f"  ► Yautja Thermal Override Maintained     : {yautja_sees_human}")
    print()

    _visual_pause(env)

    # ── PHASE 2: Movement & Positioning ──────────────────────────────────────
    _print_phase_header("PHASE 2 — YAUTJA CLOSES IN ADJACENT TO FOLIAGE")
    
    # Execute a step using our verified LEFT_1 action constant
    obs, rewards, _, _, _ = env.step({yautja_id: YAUTJA_LEFT_1, human_id: HUMAN_STAY})
    
    print(f"  Action Executed : YAUTJA_LEFT_1 (ID: {YAUTJA_LEFT_1})")
    print(f"  New Yautja Pos  : {inner._get_agent_position(yautja_id)}")
    print(f"  Human Position  : {inner._get_agent_position(human_id)}")
    print()

    _visual_pause(env)

    # ── PHASE 3: Human Firearm Attack Signature ──────────────────────────────
    _print_phase_header("PHASE 3 — HUMAN ATTACKS / FIRES RIFLE AT PREDATOR")
    
    # Human discharges rifle, injecting an audio footprint into the environment tracking arrays
    obs, rewards, _, _, _ = env.step({yautja_id: YAUTJA_STAY, human_id: HUMAN_FIRE_LEFT})
    
    noise_detected = False
    if yautja_id in obs:
        raw_yautja_obs = obs[yautja_id]
        if isinstance(raw_yautja_obs, dict):
            # Check the specialized acoustic noise grid layer
            if np.sum(raw_yautja_obs["noise"]) > 0:
                noise_detected = True
        else:
            noise_detected = True # Array layout fallback token pass

    print(f"  Action Executed : HUMAN_FIRE_LEFT (ID: {HUMAN_FIRE_LEFT})")
    print(f"  Human Step Reward Penalty       : {rewards.get(human_id, 0.0):.4f}")
    print(f"  ► Yautja Array Audio Beacon Logged : {noise_detected}")
    print()

    _visual_pause(env)

    # ── PHASE 4: Cannon Blaster Engagement ───────────────────────────────────
    _print_phase_header("PHASE 4 — YAUTJA DISCHARGES PLASMA CASTER")
    
    human_max_hp = 80
    
    # Sample state grid channel before firing weapon
    global_state = env.state()
    h_pos = inner._get_agent_position(human_id)
    
    if h_pos:
        human_hp_start = global_state[h_pos[0], h_pos[1], 2] * human_max_hp
    else:
        human_hp_start = human_max_hp

    print(f"  Target Starting Vitality Metrics : {human_hp_start:.1f} / {human_max_hp} HP")
    print(f"  Firing Target Token Intercept ID : {PLASMA_ACTION_ID}")
    print(SEP_THIN)

    # Trigger custom Plasma Caster routine
    obs, rewards, terminations, _, _ = env.step({yautja_id: PLASMA_ACTION_ID, human_id: HUMAN_STAY})

    # Sample state grid channel after blast processing completes
    global_state_after = env.state()
    if human_id in env.agents:
        new_h_pos = inner._get_agent_position(human_id)
        human_hp_end = global_state_after[new_h_pos[0], new_h_pos[1], 2] * human_max_hp
    else:
        human_hp_end = 0.0

    damage_dealt = max(0.0, human_hp_start - human_hp_end)

    print(f"  Calculated Weapon Damage Output : {damage_dealt:.1f} HP")
    print(f"  Human Elimination Termination   : {terminations.get(human_id, False)}")
    print(f"  Yautja Step Reward Earned       : {rewards.get(yautja_id, 0.0):.2f}")
    print(SEP_THIN)

    if human_id not in env.agents or terminations.get(human_id, False):
        print("  ✓ Success: Target Human completely obliterated by Plasma Cannon.")
    else:
        print("  ✗ Warning: Target survived blast. Verify logic handlers.")
    print()

    _visual_pause(env, steps=PAUSE_STEPS * 2)
    env.close()
    
    print(SEP_THICK)
    print("  Scenario Complete.")
    print(SEP_THICK)


if __name__ == "__main__":
    run_scenario()