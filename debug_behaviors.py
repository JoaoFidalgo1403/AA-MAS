from predator import parallel_env

def all_noop(env):
    return {agent: 0 for agent in env.agents}

# ---- Test Cloak ----
def test_cloak():
    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=40,
        render_mode="human"
    )

    obs, infos = env.reset()
    inner = env.unwrapped

    print("Reset successful.")
    print("Yautja action space:", env.action_space("yautja_0"))
    print("Cannon action:", inner.CANNON_ACTION_ID)
    print("Cloak action:", inner.CLOAK_ACTION_ID)

    # Force cloak
    actions = all_noop(env)
    actions["yautja_0"] = inner.CLOAK_ACTION_ID

    obs, rewards, terminations, truncations, infos = env.step(actions)

    print("After cloak action:")
    print("Cloaked agents:", inner.cloaked_agents)
    print("Cloak timers:", inner.cloak_timers)
    print("Cloak cooldowns:", inner.cloak_cooldowns)

    assert "yautja_0" in inner.cloaked_agents, "Cloak did not activate!"

    # Watch cloak timer count down
    for step in range(500):
        actions = all_noop(env)
        obs, rewards, terminations, truncations, infos = env.step(actions)
       
        if step % 20 == 0:
            print(
                f"Step {step} | "
                f"Cloaked: {inner.cloaked_agents} | "
                f"Timers: {inner.cloak_timers} | "
                f"Cooldowns: {inner.cloak_cooldowns}"
            )

    env.close()

# ---- Test Plasma Cannon ----
def test_cannon():
    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=40,
        render_mode="human"
    )

    obs, infos = env.reset()
    inner = env.unwrapped

    print("Reset successful.")
    print("Cannon action:", inner.CANNON_ACTION_ID)

    # Force plasma cannon
    actions = all_noop(env)
    actions["yautja_0"] = inner.CANNON_ACTION_ID

    obs, rewards, terminations, truncations, infos = env.step(actions)

    print("After cannon action:")
    print("Rewards:", rewards)
    print("Cannon cooldowns:", inner.cannon_cooldowns)

    for step in range(30):
        actions = all_noop(env)
        obs, rewards, terminations, truncations, infos = env.step(actions)

        print(
            f"Step {step} | "
            f"Rewards: {rewards} | "
            f"Cannon cooldowns: {inner.cannon_cooldowns}"
        )

    env.close()

# ---- Test Yautja Kill ----
def test_yautja_kill():
    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=40,
        render_mode="human"
    )

    obs, infos = env.reset()
    inner = env.unwrapped

    print("Yautja position:", inner._get_agent_position("yautja_0"))
    print("Human position:", inner._get_agent_position("human_0"))

    ATTACK_ACTION = 14  # Try 13, 14, 15, or 16 depending on direction

    for step in range(1000):
        actions = all_noop(env)
        actions["yautja_0"] = ATTACK_ACTION

        obs, rewards, terminations, truncations, infos = env.step(actions)

        print(
            f"Step {step} | "
            f"Rewards: {rewards} | "
            f"Terminations: {terminations}"
        )

        if terminations.get("human_0", False):
            print("Human was killed.")

    env.close()

# ---- Utility function to wait for cooldowns ----
def wait_steps(env, n):
    inner = env.unwrapped

    for i in range(n):
        actions = all_noop(env)
        obs, rewards, terminations, truncations, infos = env.step(actions)

        print(
            f"Cooldown wait {i + 1}/{n} | "
            f"Rewards: {rewards} | "
            f"Cannon cooldowns: {inner.cannon_cooldowns} | "
            f"Active agents: {env.agents}"
        )

        if "human_0" not in env.agents:
            print("Human is gone.")
            break

# ---- Test Cannon Kill ----
def test_cannon_kill():
    env = parallel_env(
        n_yautja=1,
        n_humans=1,
        map_size=40,
        render_mode="human"
    )

    obs, infos = env.reset()
    inner = env.unwrapped

    print("Reset successful.")
    print("Yautja position:", inner._get_agent_position("yautja_0"))
    print("Human position:", inner._get_agent_position("human_0"))
    print("Cannon action ID:", inner.CANNON_ACTION_ID)
    print("Cannon damage:", inner.CANNON_DAMAGE)
    print("Cannon range:", inner.CANNON_RANGE)

    # First cannon shot
    print("\n--- First cannon shot ---")
    actions = all_noop(env)
    actions["yautja_0"] = inner.CANNON_ACTION_ID

    obs, rewards, terminations, truncations, infos = env.step(actions)

    print("Rewards:", rewards)
    print("Terminations:", terminations)
    print("Active agents:", env.agents)
    print("Cannon cooldowns:", inner.cannon_cooldowns)

    if "human_0" not in env.agents or terminations.get("human_0", False):
        print("SUCCESS: Human died from first cannon shot.")
        env.close()
        return

    # Wait for cooldown
    print("\n--- Waiting for cannon cooldown ---")
    wait_steps(env, inner.CANNON_COOLDOWN_MAX)

    if "human_0" not in env.agents:
        print("SUCCESS: Human died during cooldown period.")
        env.close()
        return

    # Second cannon shot
    print("\n--- Second cannon shot ---")
    actions = all_noop(env)
    actions["yautja_0"] = inner.CANNON_ACTION_ID

    obs, rewards, terminations, truncations, infos = env.step(actions)

    print("Rewards:", rewards)
    print("Terminations:", terminations)
    print("Active agents:", env.agents)
    print("Cannon cooldowns:", inner.cannon_cooldowns)

    if "human_0" not in env.agents or terminations.get("human_0", False):
        print("SUCCESS: Human was killed by cannon.")
    else:
        print("FAILED: Human survived or cannon did not apply damage.")

    env.close()

if __name__ == "__main__":
    #test_cloak()
    #test_cannon()
    #test_yautja_kill()
    test_cannon_kill()