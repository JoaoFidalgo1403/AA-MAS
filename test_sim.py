"""
Scenario test: Yautja stalks a stationary human along a single axis.

Phases
──────
1. Yautja is outside human view range  →  human obs shows nothing
2. Yautja enters human view range      →  human obs shows yautja
3. Yautja activates cloak              →  human obs blanks out (dist > 2)
4. Yautja closes to ≤2 tiles           →  human obs shows yautja again (close-range reveal)
5. Yautja attacks at melee range       →  human HP decreases
"""
from __future__ import annotations

import numpy as np

from src.env import parallel_env

# ── placement ─────────────────────────────────────────────────────────────────
MAP_SIZE     = 50
ROW          = 25
HUMAN_COL    = 5
INITIAL_DIST = 20          # yautja starts this many tiles to the right of human
YAUTJA_COL   = HUMAN_COL + INITIAL_DIST   # = 25
PAUSE_STEPS = 50

# ── action IDs ────────────────────────────────────────────────────────────────
HUMAN_STAY    = 2
YAUTJA_LEFT_1 = 2         # move left by exactly 1 tile
YAUTJA_STAY = 6

SEP_THIN  = "─" * 62
SEP_THICK = "═" * 62


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dist(inner, yautja_id, human_id) -> int:
    y = inner._get_agent_position(yautja_id)
    h = inner._get_agent_position(human_id)
    return abs(y[1] - h[1])   # same row → column difference only


def _get_vision(obs_dict, agent_id) -> np.ndarray:
    """
    Return the raw vision array regardless of whether the obs is a plain
    ndarray (include_extraction_map=False) or a dict (=True).
    """
    obs = obs_dict[agent_id]
    return obs["vision"] if isinstance(obs, dict) else obs


def _yautja_visible_in_obs(obs_dict, human_id, yautja_id, inner) -> bool:
    """
    Returns True if any channel at the yautja's relative grid cell
    is non-zero in the human's vision array.
    """
    vision     = _get_vision(obs_dict, human_id)
    view_range = inner.agent_cfg["humans"]["view_range"]
    obs_size   = 2 * view_range + 1
    center     = obs_size // 2

    h_pos = inner._get_agent_position(human_id)
    y_pos = inner._get_agent_position(yautja_id)
    if h_pos is None or y_pos is None:
        return False

    dr = y_pos[1] - h_pos[1]
    dc = y_pos[0] - h_pos[0]
    r  = center + dr
    c  = center + dc

    if not (0 <= r < obs_size and 0 <= c < obs_size):
        return False           # outside grid → definitively not visible

    return bool(vision[r, c, :].any())


def _print_phase(tag: str, obs_dict, human_id, yautja_id, inner):
    """Print a compact, readable snapshot of the current state."""
    view_range = inner.agent_cfg["humans"]["view_range"]
    obs_size   = 2 * view_range + 1
    center     = obs_size // 2

    h_pos   = inner._get_agent_position(human_id)
    y_pos   = inner._get_agent_position(yautja_id)
    dist    = abs(y_pos[1] - h_pos[1])
    cloaked = yautja_id in inner.cloaked_agents
    visible = _yautja_visible_in_obs(obs_dict, human_id, yautja_id, inner)

    print(SEP_THIN)
    print(f"  {tag}")
    print(SEP_THIN)
    print(f"  Yautja pos      : {y_pos}     Human pos : {h_pos}")
    print(f"  Distance        : {dist} tile(s)")
    print(f"  Yautja cloaked  : {cloaked}")
    print(f"  Human view range: {view_range}   |   Reveal dist: {inner.CLOAK_REVEAL_DISTANCE}")
    print(f"  ► Yautja visible in human obs : {visible}")

    # Show the vision row that contains (or would contain) the yautja
    vision = _get_vision(obs_dict, human_id)
    dr = y_pos[0] - h_pos[0]
    dc = y_pos[1] - h_pos[1]
    r  = center + dr
    c  = center + dc

    if 0 <= r < obs_size:
        row_sums = vision[r, :, :].sum(axis=-1).round(3)
        print(f"\n  Human obs – vision row {r} (sum over channels):")
        print(f"    {row_sums}")
        if 0 <= c < obs_size:
            cell = vision[r, c, :]
            print(f"  Cell at yautja offset ({dr:+d},{dc:+d}) col={c}: {cell}")
        else:
            print(f"  Yautja offset ({dr:+d},{dc:+d}) → col={c} is outside the {obs_size}-wide grid")
    else:
        print(f"\n  Yautja offset ({dr:+d},{dc:+d}) → row={r} is outside the {obs_size}-wide grid")
    print()

def _visual_pause(env, steps=PAUSE_STEPS):
    """
    Pause rendering without advancing environment logic.
    """
    for _ in range(steps):
        if env.render_mode == "human":
            env.render()


# ─────────────────────────────────────────────────────────────────────────────
# Custom map placement
# ─────────────────────────────────────────────────────────────────────────────

def _fixed_generate_map(env_instance):
    """
    Replace generate_map so agents are placed on the same row with no obstacles.
    Human at (ROW, HUMAN_COL), yautja at (ROW, YAUTJA_COL).
    """
    env_instance.foliage_pos      = set()
    env_instance.rock_pos         = set()
    env_instance.extraction_zones = []

    env_instance.env.add_agents(
        env_instance.handles[0],          # yautja handle
        method="custom",
        pos=[(ROW, YAUTJA_COL)],
    )
    env_instance.env.add_agents(
        env_instance.handles[1],          # human handle
        method="custom",
        pos=[(ROW, HUMAN_COL)],
    )
    env_instance._generate_extraction_zones()


# ─────────────────────────────────────────────────────────────────────────────
# Scenario
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario():
    print(SEP_THICK)
    print("  YAUTJA STALKER — VISIBILITY MECHANICS SCENARIO TEST")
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

    # Patch placement before reset so super().reset() picks it up
    inner.generate_map = lambda: _fixed_generate_map(inner)
    obs, _ = env.reset(seed=123)

    yautja_id = next(a for a in env.agents if "yautja" in a)
    human_id  = next(a for a in env.agents if "human"  in a)

    # Derive attack-left action at runtime so it works even if config changes
    # magent2 attack directions: up / down / left / right → last 4 of BASE_N
    YAUTJA_ATK_LEFT = inner.BASE_YAUTJA_ACTION_N - 4  # third-to-last = left

    view_range   = inner.agent_cfg["humans"]["view_range"]     # 7
    attack_range = inner.agent_cfg["yautja"]["attack_range"]   # 1
    reveal_dist  = inner.CLOAK_REVEAL_DISTANCE                 # 2

    print(f"\n  Human view range    : {view_range}")
    print(f"  Yautja attack range : {attack_range}")
    print(f"  Cloak reveal dist   : {reveal_dist}")
    print(f"\n  Yautja starts at col {YAUTJA_COL}  "
          f"(dist {INITIAL_DIST} from human at col {HUMAN_COL})")
    print(f"  Moving left 1 tile / step until melee range.\n")

    # ── PHASE 1: outside human view range ────────────────────────────────────
    print(SEP_THICK)
    print("  PHASE 1 — YAUTJA OUTSIDE HUMAN VIEW RANGE")
    print(SEP_THICK)

    phase1_shown = False
    for step in range(100):
        d = _dist(inner, yautja_id, human_id)
        if d > view_range:
            if not phase1_shown:
                _print_phase(f"step {step} | dist={d} > view_range={view_range}", 
                             obs, human_id, yautja_id, inner)
                _visual_pause(env)
                phase1_shown = True

            obs, _, _, _, _ = env.step({yautja_id: YAUTJA_LEFT_1, human_id: HUMAN_STAY})
        else:
            break

    # ── PHASE 2: yautja enters human view range ───────────────────────────────
    print(SEP_THICK)
    print("  PHASE 2 — YAUTJA ENTERS HUMAN VIEW RANGE")
    print(SEP_THICK)

    d = _dist(inner, yautja_id, human_id)
    _print_phase(f"step {step} | dist={d} ≤ view_range={view_range}",
                 obs, human_id, yautja_id, inner)
    _visual_pause(env)

    # One more step so yautja is clearly inside (dist-1) before cloaking
    obs, _, _, _, _ = env.step({yautja_id: YAUTJA_LEFT_1, human_id: HUMAN_STAY})
    step += 1

    # ── PHASE 3: yautja activates cloak ──────────────────────────────────────
    print(SEP_THICK)
    print("  PHASE 3 — YAUTJA ACTIVATES CLOAK  (dist > reveal threshold)")
    print(SEP_THICK)

    # CLOAK_ACTION_ID is intercepted by step() → yautja stays in place this tick
    obs, _, _, _, _ = env.step({yautja_id: inner.CLOAK_ACTION_ID, human_id: HUMAN_STAY})
    step += 1

    d = _dist(inner, yautja_id, human_id)
    _print_phase(f"step {step} | dist={d} | cloaked, dist > reveal_dist={reveal_dist}",
                 obs, human_id, yautja_id, inner)
    _visual_pause(env)
    # ── PHASE 4: close in while cloaked → trigger close-range reveal ─────────
    print(SEP_THICK)
    print(f"  PHASE 4 — YAUTJA CLOSES TO ≤{reveal_dist} TILES  (close-range reveal)")
    print(SEP_THICK)

    reveal_shown = False
    for _ in range(50):
        d = _dist(inner, yautja_id, human_id)

        # Print the moment we enter reveal distance
        if d <= reveal_dist and not reveal_shown:
            _print_phase(f"step {step} | dist={d} ≤ reveal_dist={reveal_dist} → visible again",
                         obs, human_id, yautja_id, inner)
            _visual_pause(env)
            reveal_shown = True

        # Stop when we are within melee range
        if d <= attack_range:
            break

        obs, _, _, _, _ = env.step({yautja_id: YAUTJA_LEFT_1, human_id: HUMAN_STAY})
        step += 1

   # ── PHASE 5: yautja attacks ───────────────────────────────────────────────
    print(SEP_THICK)
    print("  PHASE 5 — YAUTJA ATTACKS (melee)")
    print(SEP_THICK)

    d = _dist(inner, yautja_id, human_id)
    print(f"  Yautja pos  : {inner._get_agent_position(yautja_id)}")
    print(f"  Human  pos  : {inner._get_agent_position(human_id)}")
    print(f"  Distance    : {d}  (attack_range={attack_range})")
    print(f"  Yautja damage config : {inner.agent_cfg['yautja']['damage']}")
    print(f"  Human HP config      : {inner.agent_cfg['humans']['hp']}")
    print(f"  Attack action used   : {YAUTJA_ATK_LEFT}  (left direction)\n")

    attack_count = 0
    last_rewards = {}
    last_terminations = {}

    while human_id in env.agents and attack_count < 10:
        attack_count += 1

        obs, rewards, terminations, truncations, infos = env.step({
            yautja_id: YAUTJA_ATK_LEFT,
            human_id: HUMAN_STAY,
        })

        last_rewards = rewards
        last_terminations = terminations

        print(f"  Attack {attack_count}:")
        print(f"    Human still active : {human_id in env.agents}")
        print(f"    Human terminated   : {terminations.get(human_id, False)}")
        print(f"    Yautja reward      : {rewards.get(yautja_id, 0.0):.3f}")
        print(f"    Human reward       : {rewards.get(human_id, 0.0):.3f}")

        if terminations.get(human_id, False) or human_id not in env.agents:
            break

    if human_id not in env.agents or last_terminations.get(human_id, False):
        print(f"\n  ✓ Human killed after {attack_count} attack(s)")
    else:
        print(f"\n  ✗ Human survived after {attack_count} attack(s)")
        print("    Check attack direction, distance, or MAgent attack action mapping.")

    print(f"\n  Rewards this step:")
    print(f"    Yautja : {rewards.get(yautja_id, 0.0):.3f}")
    print(f"    Human  : {rewards.get(human_id,  0.0):.3f}")

    
    _visual_pause(env, steps=PAUSE_STEPS * 2)
    env.close()
    print(f"\n{SEP_THICK}")
    print("  Scenario complete.")
    print(SEP_THICK)


if __name__ == "__main__":
    run_scenario()