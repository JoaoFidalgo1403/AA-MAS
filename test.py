import numpy as np
from predator import parallel_env

def run_test():
    # 1. Initialize with your custom abstraction numbers
    env = parallel_env(
        n_yautja=2, 
        n_humans=15, 
        map_size=80, 
        render_mode="human" # Use "human" if you want to see the magent2 window
    )
    
    observations, infos = env.reset()
    print("Environment Reset Successful!")

    for step in range(200):
        # 2. Generate random actions for all active agents
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        
        # 3. Step the environment
        obs, rewards, terminations, truncations, infos = env.step(actions)
        
        # 4. Monitor Special Mechanics
        # Access the internal class to check our custom dictionaries
        inner_env = env.unwrapped
        cloaked = inner_env.cloaked_agents
        
        if step % 20 == 0:
            print(f"Step {step} | Active Agents: {len(env.agents)} | Cloaked: {len(cloaked)}")

        # 5. Check if the game ended
        if any(terminations.values()) or any(truncations.values()):
            print("Episode Finished.")
            break

    env.close()
    print("Test Complete.")

if __name__ == "__main__":
    run_test()