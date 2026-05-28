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
ROW         = 40          # shared y (row) for both agents
YAUTJA_COL  = 40          # x (col) of primary yautja
HUMAN_COL   = 37          # x (col) of human — 3 tiles to the left of yautja

YAUTJA_2_ROW = 42
YAUTJA_2_COL = 39

# Adjusting Dummy position to be well inside the Euclidean Splash Radius (e.g., radius=2) 
# Standing at (36, 40) makes it adjacent to the primary target at (37, 40)
DUMMIE_ROW  = 40          
DUMMIE_COL  = 36

WALL_COL    = 38          # x (col) of the vertical foliage barrier between them
PAUSE_STEPS = 50

# ── TRUE ACTION INTERFACES ──────────────────────────────────────────────────
HUMAN_STAY       = 2
YAUTJA_LEFT_1    = 5     # Moves Yautja Left by 1 cell
YAUTJA_STAY      = 6     # Center point/Stay action
HUMAN_FIRE_UP    = 13    # Fires gun, spawning tracking audio beacon

# Vertical movement deduced from standard spatial offsets relative to Stay=6
YAUTJA_UP_1      = 2     # Moves Yautja Up by 1 cell
YAUTJA_DOWN_1    = 10    # Moves Yautja Down by 1 cell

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


def _agent_visible_in_obs(obs_dict, observer_id, target_id, inner) -> bool:
    vision     = _get_vision(obs_dict, observer_id)
    view_range = (vision.shape[0] - 1) // 2
    obs_size   = 2 * view_range + 1
    center     = obs_size // 2

    obs_pos = inner._get_agent_position(observer_id)
    tgt_pos = inner._get_agent_position(target_id)
    if obs_pos is None or tgt_pos is None:
        return False

    col_off = center + (tgt_pos[0] - obs_pos[0])  # x (col) delta
    row_off = center + (tgt_pos[1] - obs_pos[1])  # y (row) delta

    if not (0 <= row_off < obs_size and 0 <= col_off < obs_size):
        return False  # target outside obs grid

    return bool(vision[row_off, col_off, :].any())


# ─────────────────────────────────────────────────────────────────────────────
# Custom Map Configuration
# ─────────────────────────────────────────────────────────────────────────────

def _fixed_generate_map(env_instance):
    env_instance.foliage_pos    = set()
    env_instance.rock_pos         = set()
    env_instance.extraction_zones = []

    # Place BOTH Yautjas simultaneously into the C++ mapping matrix
    env_instance.env.add_agents(
        env_instance.handles[0],   # yautja group
        method="custom",
        pos=[(YAUTJA_COL, ROW), (YAUTJA_2_COL, YAUTJA_2_ROW)],
    )
    
    # Place BOTH humans simultaneously inside the C++ backend mapping handle array
    env_instance.env.add_agents(
        env_instance.handles[1],   # human group
        method="custom",
        pos=[(HUMAN_COL, ROW), (DUMMIE_COL, DUMMIE_ROW)],
    )

    # Vertical foliage barrier at WALL_COL — pos tuples are (x, y)
    # Spans rows 35 to 45 inclusive
    wall_cells = [(WALL_COL, r) for r in range(ROW - 5, ROW + 6)]
    env_instance.env.add_walls(method="custom", pos=wall_cells)
    for cell in wall_cells:
        env_instance.foliage_pos.add(cell)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario():
    print(SEP_THICK)
    print("  YAUTJA STALKER — MULTI-PREDATOR COMBAT & NOISE MECHANICS TEST")
    print(SEP_THICK)

    # CRITICAL: 2 Yautjas and 2 Humans configured for tracking
    env = parallel_env(
        n_yautja=2,
        n_humans=2,
        map_size=MAP_SIZE,
        max_cycles=100,
        render_mode="human",
        seed=123,
    )
    inner = env.unwrapped

    inner.generate_map = lambda: _fixed_generate_map(inner)
    obs, _ = env.reset(seed=123)

    # Cleanly segment active registries
    yautja_ids = sorted([a for a in env.agents if "yautja" in a])
    yautja_0   = yautja_ids[0]  # Flanking predator
    yautja_1   = yautja_ids[1]  # Stationary observer predator

    human_ids = sorted([a for a in env.agents if "human" in a])
    primary_human = human_ids[0]  # human_0
    dummy_human   = human_ids[1]  # human_1

    human_view  = inner.agent_cfg["humans"]["view_range"]
    yautja_view = inner.agent_cfg["yautja"]["view_range"]

    print(f"\n  Human Baseline View Range  : {human_view}")
    print(f"  Yautja Thermal View Range  : {yautja_view}")
    print(f"  Initial Agent Spacing Dist : {abs(YAUTJA_COL - HUMAN_COL)} tiles")
    print(f"  Foliage wall at col {WALL_COL}, rows {ROW-5}–{ROW+5}\n")

    _visual_pause(env)

    # ── PHASE 1: Foliage Vision Disparity Test ───────────────────────────────
    _print_phase_header("PHASE 1 — FOLIAGE BLINDNESS VS. THERMAL TRACKING")

    human_sees_yautja = _agent_visible_in_obs(obs, primary_human, yautja_0, inner)
    yautja_sees_human = _agent_visible_in_obs(obs, yautja_0, primary_human, inner)

    print(f"  Yautja 0 Position : {inner._get_agent_position(yautja_0)}   (x, y)")
    print(f"  Yautja 1 Position : {inner._get_agent_position(yautja_1)}   (x, y)")
    print(f"  Human Position    : {inner._get_agent_position(primary_human)}   (x, y)")
    print(f"  Foliage wall      : col={WALL_COL}, between the agents")
    print(SEP_THIN)
    print(f"  ► Human sees Yautja 0 through foliage : {human_sees_yautja}  (expected: False)")
    print(f"  ► Yautja 0 sees Human through foliage : {yautja_sees_human}  (expected: True)")

    if not human_sees_yautja and yautja_sees_human:
        print("  ✓ Vision asymmetry confirmed — foliage blocks human, thermal ignores it.")
    elif human_sees_yautja:
        print("  ✗ Human should NOT see through foliage — check _apply_vision_rules.")
    else:
        print("  ✗ Yautja should see through foliage via thermal — check _apply_vision_rules.")
    print()

    _visual_pause(env)

    # ── PHASE 2: Movement & Positioning ──────────────────────────────────────
    _print_phase_header("PHASE 2 — YAUTJA 0 CLOSES IN ADJACENT TO FOLIAGE")

    obs, rewards, _, _, _ = env.step({
        yautja_0: YAUTJA_LEFT_1, 
        yautja_1: YAUTJA_STAY,
        primary_human: HUMAN_STAY,
        dummy_human: HUMAN_STAY
    })

    y_pos = inner._get_agent_position(yautja_0)
    h_pos = inner._get_agent_position(primary_human)
    print(f"  Action Executed : YAUTJA_LEFT_1 (ID: {YAUTJA_LEFT_1})")
    print(f"  New Yautja 0 Pos: {y_pos}   (x, y)")
    print(f"  Human Position  : {h_pos}   (x, y)")
    print(f"  Distance to wall: {y_pos[0] - WALL_COL} tile(s) right of wall")
    print()

    _visual_pause(env)

    # ── PHASE 2.5: Flanking Maneuver Around Wall ─────────────────────────────
    _print_phase_header("PHASE 2.5 — YAUTJA 0 FLANKS AROUND WALL TO TOP OF HUMAN")
    
    target_pos = (HUMAN_COL, ROW - 1) # Target is (37, 39)
    print(f"  Navigating from current position to target: {target_pos}")
    
    # Step 1: Move UP until yautja_0 clears the top edge of the wall (row 34)
    while True:
        curr_pos = inner._get_agent_position(yautja_0)
        if curr_pos[1] <= ROW - 6: 
            break
        obs, _, _, _, _ = env.step({yautja_0: YAUTJA_UP_1, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    # Step 2: Move LEFT until yautja_0 clears the wall's column (col 37)
    while True:
        curr_pos = inner._get_agent_position(yautja_0)
        if curr_pos[0] <= HUMAN_COL: 
            break
        obs, _, _, _, _ = env.step({yautja_0: YAUTJA_LEFT_1, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    # Step 3: Move DOWN until yautja_0 is resting directly above the human (row 39)
    while True:
        curr_pos = inner._get_agent_position(yautja_0)
        if curr_pos[1] >= ROW - 1: 
            break
        obs, _, _, _, _ = env.step({yautja_0: YAUTJA_DOWN_1, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    y_pos = inner._get_agent_position(yautja_0)
    print(f"  ✓ Maneuver Complete.")
    print(f"  Final Yautja 0 Pos : {y_pos}   (x, y) [Expected: (37, 39)]")
    print(f"  Stationary Yautja 1: {inner._get_agent_position(yautja_1)}   (x, y) [Expected: (39, 42)]")
    print(f"  Primary Human Pos  : {inner._get_agent_position(primary_human)}   (x, y) [Expected: (37, 40)]")
    print(f"  Dummy Human Pos    : {inner._get_agent_position(dummy_human)}   (x, y) [Expected: (36, 40)]")
    print()
    
    _visual_pause(env)

    # ── PHASE 3: Human Firearm Attack Signature ──────────────────────────────
    _print_phase_header("PHASE 3 — HUMAN ATTACKS / FIRES RIFLE")

    yautja_max_hp = inner.agent_cfg["yautja"]["hp"]

    global_state_before = env.state()
    y_pos_before = inner._get_agent_position(yautja_0)
    yautja_hp_before = global_state_before[y_pos_before[0], y_pos_before[1], 2] * yautja_max_hp

    # Human triggers the attack signature
    obs, rewards, _, _, _ = env.step({
        yautja_0: YAUTJA_STAY, 
        yautja_1: YAUTJA_STAY,
        primary_human: HUMAN_FIRE_UP,
        dummy_human: HUMAN_STAY
    })

    for yid in [yautja_0, yautja_1]:
        if yid in obs and isinstance(obs[yid], dict) and "noise" in obs[yid]:
            noise_map = obs[yid]["noise"]
            print(f"\n  Noise map for {yid} (non-zero cells):")
            nonzero = list(zip(*np.nonzero(noise_map)))
            if nonzero:
                for (r, c) in nonzero:
                    print(f"    [{r}, {c}] = {noise_map[r, c]:.2f}")
            else:
                print("    (empty — no noise detected)")

    print(f"  Noise events in env      : {inner.noise_events}")
    print(f"  Yautja 1 pos             : {inner._get_agent_position(yautja_1)}")
    print(f"  Noise radius             : {inner.NOISE_RADIUS}")
    if yautja_1 in obs and isinstance(obs[yautja_1], dict) and "noise" in obs[yautja_1]:
        print(f"  Yautja 1 noise map sum   : {obs[yautja_1]['noise'].sum()}")
        print(f"  Yautja 1 noise map max   : {obs[yautja_1]['noise'].max()}")

    global_state_after = env.state()
    y_pos_after = inner._get_agent_position(yautja_0)
    yautja_hp_after = global_state_after[y_pos_after[0], y_pos_after[1], 2] * yautja_max_hp

    damage_to_yautja = max(0.0, yautja_hp_before - yautja_hp_after)

    # Check tracking metrics for BOTH Yautja agents separately
    yautja_0_noise = False
    yautja_1_noise = False

    if yautja_0 in obs and isinstance(obs[yautja_0], dict) and "noise" in obs[yautja_0]:
        yautja_0_noise = bool(np.sum(obs[yautja_0]["noise"]) > 0)
        
    if yautja_1 in obs and isinstance(obs[yautja_1], dict) and "noise" in obs[yautja_1]:
        yautja_1_noise = bool(np.sum(obs[yautja_1]["noise"]) > 0)

    print(f"  Action Executed : HUMAN_FIRE_UP (ID: {HUMAN_FIRE_UP})")
    print(f"  Human Step Reward Penalty       : {rewards.get(primary_human, 0.0):.4f}")
    print(SEP_THIN)
    print(f"  Yautja 0 HP before : {yautja_hp_before:.1f} / {yautja_max_hp}")
    print(f"  Yautja 0 HP after  : {yautja_hp_after:.1f} / {yautja_max_hp}")
    print(f"  Damage dealt to Yautja 0 : {damage_to_yautja:.1f} HP")
    if damage_to_yautja > 0:
        print("  ✓ Human shot connected — Yautja 0 took damage.")
    else:
        print("  ✗ No damage dealt.")
    print(SEP_THIN)
    print(f"  ► Yautja 0 Noise Detected (Direct Cluster) : {yautja_0_noise}")
    print(f"  ► Yautja 1 Noise Detected (Stationary View): {yautja_1_noise}")
    
    if yautja_1_noise:
        print("  ✓ SUCCESS: Stationary Yautja 1 picked up the signature map signal flawlessly.")
    else:
        print("  ✗ FAILURE: Yautja 1 did not perceive the event.")
    if yautja_0_noise:
        print("  ✓ SUCCESS: Flanking Yautja 0 also picked up the signature map signal flawlessly.")
    else:
        print("  ✗ FAILURE: Yautja 0 did not perceive the event.")
    print()

    _visual_pause(env)

    # ── PHASE 4: Plasma Caster AoE Engagement ────────────────────────────────────
    _print_phase_header("PHASE 4 — YAUTJA DISCHARGES PLASMA CASTER (AOE CHECK)")

    human_max_hp = inner.agent_cfg["humans"]["hp"]

    # Track entry HP for both human entities using the global environment state matrix
    global_state = env.state()
    p_pos = inner._get_agent_position(primary_human)
    d_pos = inner._get_agent_position(dummy_human)
    
    p_hp_start = global_state[p_pos[0], p_pos[1], 4] * human_max_hp if p_pos else float(human_max_hp)
    d_hp_start = global_state[d_pos[0], d_pos[1], 4] * human_max_hp if d_pos else float(human_max_hp)

    print(f"  Primary Target HP Before Blast : {p_hp_start:.1f} / {human_max_hp}")
    print(f"  Dummy Target HP Before Blast   : {d_hp_start:.1f} / {human_max_hp}")
    print(f"  Plasma Action ID               : {inner.PLASMA_ACTION_ID}")
    print(SEP_THIN)

    # Synchronized steps leading into the final resolution click
    obs, rewards, terminations, _, _ = env.step({yautja_0: 0, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
    obs, rewards, terminations, _, _ = env.step({yautja_0: 0, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
    obs, rewards, terminations, _, _ = env.step({yautja_0: 0, yautja_1: YAUTJA_STAY, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})

    # yautja_0 discharges Plasma Caster
    obs, rewards, terminations, _, _ = env.step({
        yautja_0: inner.PLASMA_ACTION_ID, 
        yautja_1: YAUTJA_STAY,
        primary_human: HUMAN_STAY,
        dummy_human: HUMAN_STAY
    })

    print("  [SYSTEM STATE CHECK]")
    print(f"  Remaining Active Agents in System : {env.agents}")
    print(f"  Primary Human Terminated          : {terminations.get(primary_human, False)}")
    print(f"  Dummy Human Terminated            : {terminations.get(dummy_human, False)}")
    print(f"  Yautja 0 Cumulative Step Reward   : {rewards.get(yautja_0, 0.0):.2f}")
    print(SEP_THIN)

    primary_dead = primary_human not in env.agents
    dummy_dead = dummy_human not in env.agents

    if primary_dead and dummy_dead:
        print("  ✓ SUCCESS: Both targets eliminated cleanly via Plasma Splash Radius!")
    elif primary_dead and not dummy_dead:
        print("  ✗ PARTIAL FAILURE: Only primary target died.")
    else:
        print("  ✗ FAILURE: Target evaluation failed entirely.")
    print()

    _visual_pause(env, steps=PAUSE_STEPS * 2)
    env.close()

    print(SEP_THICK)
    print("  Scenario Complete.")
    print(SEP_THICK)


if __name__ == "__main__":
    run_scenario()