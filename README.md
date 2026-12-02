# Autonomous Agents and Multi-Agent Systems: Emergent Behaviours in Predator–Prey

Project for the **Autonomous Agents and Multi-Agent Systems (AASMA)** course at Instituto Superior Técnico, 2025/2026.

A multi-agent reinforcement learning study in a custom **predator–prey** world inspired by the *Predator* films. A single powerful predator, the **Yautja**, hunts a squad of **ten humans** who must reach an extraction zone or work together to kill it. Both sides learn at the same time, with no hand-designed curriculum, and we study which strategies **emerge from the competition alone**.

Built in **Python** on [MAgent2](https://github.com/Farama-Foundation/MAgent2) and [AgileRL](https://github.com/AgileRL/AgileRL), with the PettingZoo parallel API.

<p align="center">
  <img src="docs/gridworld.png" alt="The 50x50 gridworld" width="380">
</p>
<p align="center"><em>The 50×50 world: humans (blue), the Yautja (red) firing its plasma caster, foliage and rock, and the extraction zone (yellow).</em></p>

## Course Objectives

- Master the concepts, views and applications of agent systems, and their properties and architectures
- Judge when a problem is well suited to an agent-based solution, and map real-world problems onto agent systems
- Design reactive, deliberative, affective, hybrid and adaptive (learning) agents, and societies of agents
- Understand the role of communication, negotiation and coalitions between agents
- Build complex systems with an agent-oriented methodology

## The Environment

A partially observable, zero-sum game on a 50×50 grid, deliberately **asymmetric**:

| | Yautja (predator) | Humans (prey) |
|---|---|---|
| Number | 1 | 10, sharing one policy |
| Health / speed | 130 HP, speed 2 | 80 HP, speed 1 |
| Attack | Melee, 60 damage | Ranged (3 cells), 15 damage |
| Vision | Thermal, range 7, sees through foliage | Range 4, blocked by foliage |
| Abilities | Cloak, area-of-effect plasma caster, self-healing | None, but gunshots make noise the predator can hear |
| Wins by | Killing humans | Reaching the extraction zone, or killing the predator together |

Foliage blocks the humans' sight but not the predator's thermal vision, while rock blocks both, so the terrain itself gives the predator its stealth advantage.

## Approach

- **Algorithms:** both roles are trained at the same time with independent learners: **IPPO** (Independent Proximal Policy Optimization, our main method) and **DQN** as a baseline. We first tried **MADDPG**, but its centralised critic was too expensive with eleven agents.
- **Rewards:** a zero-sum core (extractions, kills and the predator's death transfer reward between the sides), plus training-only **potential-based shaping** to get both sides moving early on. All shaping is removed when evaluating, so the results show the true competitive outcome.
- **Evaluation:** policies are saved at fixed points during 5 million training steps, then each checkpoint plays 20 episodes.

## Results: An Emergent Arms Race

With IPPO, the two sides drove each other through distinct strategic phases, each one a response to the other's latest move:

1. **Predator exploits (0.5–1.5M steps):** the humans focus only on reaching the extraction zone and ignore the predator, which learns to pick them off, using its cloak, plasma and thermal vision. It kills up to 7 of the 10 humans per episode.
2. **Cooperative mobbing (around 2M steps):** the humans discover a strategy the reward only hinted at: **grouping up and focusing fire to kill the predator**. The predator's death rate jumps from 0% to 95%, and the advantage flips sharply to the humans.
3. **Predator adapts (3–5M steps):** the predator turns cautious, picking off isolated humans and avoiding groups. It never regains the lead, but claws back much of its loss, and the game settles into a prey-favoured balance.

<p align="center">
  <img src="docs/team-reward.png" alt="Team reward across training" width="430">
  <img src="docs/episode-outcomes.png" alt="Episode outcomes across training" width="430">
</p>
<p align="center"><em>Left: each side's reward across training (mirror images, since the game is zero-sum). Right: humans killed, extracted, or escaping after killing the predator.</em></p>

With DQN, the humans learned to extract quickly but the predator never learned to hunt properly, so no further phases emerged. The full analysis is in the report.

## Running

Requires Python 3.11. Setup, training, evaluation, plotting and configuration are documented in [`Code/README.md`](Code/README.md). In short:

```bash
cd Code
pip install -r requirements.txt
python train.py --algo ippo --max-steps 5000000 --save-dir models/ippo/seed_1
python eval.py --algo ippo --human-ckpt models/ippo/seed_1/human_ippo.pt --yautja-ckpt models/ippo/seed_1/yautja_ippo.pt
```

Agent abilities, rewards and map settings live in `Code/config/` and can be changed without touching the code.

## Repository Structure

```
Code/
├── train.py            # IPPO and DQN training
├── eval.py             # Evaluation with rendering (can save a GIF)
├── plot_eval.py        # Evaluates every checkpoint and plots the results
├── src/env.py          # The environment (PettingZoo on MAgent2)
├── src/rewards.py      # Reward shaping helpers
├── config/             # Agent and environment settings
├── Logic tests/        # Scenario tests for the core mechanics
└── README.md           # Detailed usage
AASMA-G49-Report.pdf
AASMA-G49-Final_Presentation.pdf
```

## Authors

Group 49
- João Fidalgo
- Luís Rosa
