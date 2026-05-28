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
YAUTJA_COL  = 40          # x (col) of yautja
HUMAN_COL   = 37          # x (col) of human — 3 tiles to the left of yautja

DUMMIE_ROW  = 40          
DUMMIE_COL  = 35    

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

    # Agent placement — pos tuples are (x, y) = (col, row)
    env_instance.env.add_agents(
        env_instance.handles[0],   # yautja group
        method="custom",
        pos=[(YAUTJA_COL, ROW)],
    )
    
    # We now place BOTH humans simultaneously inside the C++ backend mapping handle array
    env_instance.env.add_agents(
        env_instance.handles[1],   # human group
        method="custom",
        pos=[(HUMAN_COL, ROW), (DUMMIE_COL, DUMMIE_ROW)],
    )

    # Vertical foliage barrier at WALL_COL
    wall_cells = [(WALL_COL, r) for r in range(ROW - 5, ROW + 6)]
    env_instance.env.add_walls(method="custom", pos=wall_cells)
    for cell in wall_cells:
        env_instance.foliage_pos.add(cell)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario():
    print(SEP_THICK)
    print("  YAUTJA STALKER — PLASMA CASTER AREA OF EFFECT (AOE) TEST")
    print(SEP_THICK)

    # CRITICAL: n_humans must be set to 2 so PettingZoo populates human_0 and human_1
    env = parallel_env(
        n_yautja=1,
        n_humans=2,
        map_size=MAP_SIZE,
        max_cycles=100,
        render_mode="human",
        seed=123,
    )
    inner = env.unwrapped

    inner.generate_map = lambda: _fixed_generate_map(inner)
    obs, _ = env.reset(seed=123)

    yautja_id = next(a for a in env.agents if "yautja" in a)
    
    # Identify both humans cleanly
    human_ids = sorted([a for a in env.agents if "human" in a])
    primary_human = human_ids[0]  # human_0
    dummy_human   = human_ids[1]  # human_1

    human_view  = inner.agent_cfg["humans"]["view_range"]
    yautja_view = inner.agent_cfg["yautja"]["view_range"]

    print(f"\n  Human Baseline View Range  : {human_view}")
    print(f"  Yautja Thermal View Range  : {yautja_view}")
    print(f"  Primary Target Position    : {inner._get_agent_position(primary_human)}")
    print(f"  Dummy Target Position      : {inner._get_agent_position(dummy_human)}")
    print()

    _visual_pause(env)

    # ── PHASE 1: Foliage Vision Disparity Test ───────────────────────────────
    _print_phase_header("PHASE 1 — FOLIAGE BLINDNESS VS. THERMAL TRACKING")

    human_sees_yautja = _agent_visible_in_obs(obs, primary_human, yautja_id, inner)
    yautja_sees_human = _agent_visible_in_obs(obs, yautja_id, primary_human, inner)

    print(f"  ► Primary human sees Yautja through foliage : {human_sees_yautja}")
    print(f"  ► Yautja sees Primary human through foliage : {yautja_sees_human}")
    print()

    _visual_pause(env)

    # ── PHASE 2: Movement & Positioning ──────────────────────────────────────
    _print_phase_header("PHASE 2 — YAUTJA CLOSES IN ADJACENT TO FOLIAGE")

    obs, rewards, _, _, _ = env.step({
        yautja_id: YAUTJA_LEFT_1, 
        primary_human: HUMAN_STAY,
        dummy_human: HUMAN_STAY
    })

    _visual_pause(env)

    # ── PHASE 2.5: Flanking Maneuver Around Wall ─────────────────────────────
    _print_phase_header("PHASE 2.5 — YAUTJA FLANKS AROUND WALL TO TOP OF HUMAN")
    
    # Step 1: Move UP until the Yautja clears the top edge of the wall (row 34)
    while True:
        curr_pos = inner._get_agent_position(yautja_id)
        if curr_pos[1] <= ROW - 6: 
            break
        obs, _, _, _, _ = env.step({yautja_id: YAUTJA_UP_1, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    # Step 2: Move LEFT until the Yautja clears the wall's column (col 37)
    while True:
        curr_pos = inner._get_agent_position(yautja_id)
        if curr_pos[0] <= HUMAN_COL: 
            break
        obs, _, _, _, _ = env.step({yautja_id: YAUTJA_LEFT_1, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    # Step 3: Move DOWN until the Yautja is resting directly above the human (row 39)
    while True:
        curr_pos = inner._get_agent_position(yautja_id)
        if curr_pos[1] >= ROW - 1: 
            break
        obs, _, _, _, _ = env.step({yautja_id: YAUTJA_DOWN_1, primary_human: HUMAN_STAY, dummy_human: HUMAN_STAY})
        _visual_pause(env, steps=2)

    print(f"  Final Yautja Pos   : {inner._get_agent_position(yautja_id)}")
    print(f"  Primary Human Pos  : {inner._get_agent_position(primary_human)}")
    print(f"  Dummy Human Pos    : {inner._get_agent_position(dummy_human)}")
    print()
    
    _visual_pause(env)

    # ── PHASE 3: Human Firearm Attack Signature ──────────────────────────────
    _print_phase_header("PHASE 3 — HUMAN ATTACKS / FIRES RIFLE")

    obs, rewards, _, _, _ = env.step({
        yautja_id: YAUTJA_STAY, 
        primary_human: HUMAN_FIRE_UP,
        dummy_human: HUMAN_STAY
    })

    _visual_pause(env)

    # ── PHASE 4: Plasma Caster AoE Engagement ────────────────────────────────────
    _print_phase_header("PHASE 4 — YAUTJA DISCHARGES PLASMA CASTER (AOE CHECK)")

    human_max_hp = inner.agent_cfg["humans"]["hp"]

    # Track entry HP for both human entities
    global_state = env.state()
    p_pos = inner._get_agent_position(primary_human)
    d_pos = inner._get_agent_position(dummy_human)
    
    p_hp_start = global_state[p_pos[0], p_pos[1], 4] * human_max_hp if p_pos else float(human_max_hp)
    d_hp_start = global_state[d_pos[0], d_pos[1], 4] * human_max_hp if d_pos else float(human_max_hp)

    print(f"  Primary Target HP Before Blast : {p_hp_start:.1f} / {human_max_hp}")
    print(f"  Dummy Target HP Before Blast   : {d_hp_start:.1f} / {human_max_hp}")
    print(f"  Executing Action ID            : {inner.PLASMA_ACTION_ID}")
    print(SEP_THIN)


    for _ in range(3):
        obs, rewards, terminations, _, _ = env.step({
            yautja_id: 0, 
            primary_human: HUMAN_STAY,
            dummy_human: HUMAN_STAY
        })


    # Fire the Plasma Caster targeting the cluster!
    obs, rewards, terminations, _, _ = env.step({
        yautja_id: inner.PLASMA_ACTION_ID, 
        primary_human: HUMAN_STAY,
        dummy_human: HUMAN_STAY
    })

    print("  [SYSTEM STATE CHECK]")
    print(f"  Remaining Active Agents : {env.agents}")
    print(f"  Primary Terminated      : {terminations.get(primary_human, False)}")
    print(f"  Dummy Terminated        : {terminations.get(dummy_human, False)}")
    print(f"  Yautja Cumulative Reward: {rewards.get(yautja_id, 0.0):.2f}")
    print(SEP_THIN)

    # Verify results
    primary_dead = primary_human not in env.agents
    dummy_dead = dummy_human not in env.agents

    if primary_dead and dummy_dead:
        print("  ✓ SUCCESS: Both targets eliminated cleanly via Plasma Splash Radius!")
    elif primary_dead and not dummy_dead:
        print("  ✗ PARTIAL FAILURE: Only the primary target died. Splash radius failed to catch the dummy.")
    else:
        print("  ✗ FAILURE: Target evaluation failed entirely.")
    print()

    # The rendering window will immediately reflect both circles vanishing simultaneously
    _visual_pause(env, steps=PAUSE_STEPS * 2)
    env.close()

    print(SEP_THICK)
    print("  Scenario Complete.")
    print(SEP_THICK)


if __name__ == "__main__":
    run_scenario()