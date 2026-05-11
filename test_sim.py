import time
import pygame
import numpy as np
from src.env import parallel_env

def update_ui(env, test_name):
    """Updates the window title to show the 'X vs Y' and current test."""
    y_count = len([a for a in env.agents if "yautja" in a])
    h_count = len([a for a in env.agents if "human" in a])
    caption = f"TEST: {test_name} | Yautja: {y_count} vs Humans: {h_count}"
    pygame.display.set_caption(caption)

def get_attack_action(env, agent_id, target_offset):
    """Calculates the specific action ID to hit a target at (dr, dc)."""
    handle, _ = env._get_agent_handle_and_local_index(agent_id)
    attack_base, view2attack = env.env.get_view2attack(handle)
    center = view2attack.shape[0] // 2
    r, c = target_offset
    return int(attack_base + view2attack[center + r, center + c])

def run_test_1_cloak_distance():
    print("\n--- TEST 1: Cloak & Distance Masking ---")
    env = parallel_env(render_mode="human", n_yautja=1, n_humans=1, map_size=20)
    env.reset(seed=42)
    
    yautja, human = "yautja_0", "human_0"
    update_ui(env, "Far Cloak (Should be invisible)")
    
    # 1. Cloak
    env.step({yautja: env.CLOAK_ACTION_ID, human: 0})
    env.render()
    time.sleep(2)
    
    # 2. Check if Human sees Yautja (Distance is usually > 2 here)
    y_pos, h_pos = env._get_agent_position(yautja), env._get_agent_position(human)
    dist = np.abs(np.array(y_pos) - np.array(h_pos)).sum()
    print(f"Distance: {dist}. Yautja is cloaked.")
    
    # 3. Move human closer until reveal
    update_ui(env, "Approaching (Reveal at Dist <= 2)")
    for _ in range(5):
        # We manually move the human 1 tile closer to Yautja for the demo
        dr = 1 if y_pos[0] > h_pos[0] else -1
        # Action 1-4 are usually move actions in Magent
        env.step({yautja: 0, human: 1 if dr > 0 else 3}) 
        env.render()
        time.sleep(0.5)
    
    env.close()

def run_test_2_plasma_break():
    print("\n--- TEST 2: Plasma Attack Breaks Cloak ---")
    env = parallel_env(render_mode="human", n_yautja=1, n_humans=1, map_size=20)
    env.reset()
    yautja = "yautja_0"
    
    update_ui(env, "Cloaking...")
    env.step({yautja: env.CLOAK_ACTION_ID, "human_0": 0})
    env.render()
    time.sleep(1)
    
    update_ui(env, "Firing Plasma (Breaks Cloak!)")
    env.step({yautja: env.PLASMA_ACTION_ID, "human_0": 0})
    env.render()
    time.sleep(2)
    env.close()

def run_test_3_the_kill():
    print("\n--- TEST 3: Melee Kill & Disappear ---")
    # Small map so they find each other fast
    env = parallel_env(render_mode="human", n_yautja=1, n_humans=1, map_size=20)
    env.reset()
    yautja, human = "yautja_0", "human_0"
    
    update_ui(env, "The Hunt (Watch Human Disappear)")
    
    for i in range(50):
        if human not in env.agents:
            update_ui(env, "HUMAN KILLED - TARGET REMOVED")
            print("Target neutralized. Human disappeared from sim.")
            env.render()
            time.sleep(2)
            break
            
        y_pos, h_pos = env._get_agent_position(yautja), env._get_agent_position(human)
        dr, dc = h_pos[0] - y_pos[0], h_pos[1] - y_pos[1]
        
        actions = {human: 0}
        if abs(dr) <= 1 and abs(dc) <= 1:
            actions[yautja] = get_attack_action(env, yautja, (dr, dc))
        else:
            # Simple chase logic
            move = 1 if dr > 0 else 3 if dr < 0 else 2 if dc > 0 else 4
            actions[yautja] = move
            
        env.step(actions)
        env.render()
        time.sleep(0.1)
    
    env.close()

if __name__ == "__main__":
    # Run them one by one
    run_test_1_cloak_distance()
    run_test_2_plasma_break()
    run_test_3_the_kill()