# AA-MAS — Yautja vs Humans

Multi-agent reinforcement learning in a 50×50 gridworld where a Predator (Yautja) hunts a squad of humans trying to reach an extraction zone. Built on [MAgent2](https://github.com/Farama-Foundation/MAgent2) and [AgileRL](https://github.com/AgileRL/AgileRL) with a PettingZoo parallel API.

---

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Training

Checkpoints are saved as `human_{algo}.pt` and `yautja_{algo}.pt` in `--save-dir` (defaults to `models/ippo` or `models/baseline_q`). Intermediate snapshots at specific step counts can be requested with `--checkpoint-steps`.
**Warning**: training is compute-intensive, and takes several hours. Adjust `--max-steps` or `--episodes` for a shorter run.

### Independent PPO (recommended)

```bash
python train.py --algo ippo \
    --max-steps 5000000 \
    --seed 1 \
    --save-dir models/ippo/seed_1 \
    --checkpoint-steps 500000,750000,1000000, 2000000,3000000,4000000
```

Resume a previous run (step counter restarts; `--max-steps` is additional steps):

```bash
python train.py --algo ippo \
    --max-steps 500000 \
    --resume models/ippo/seed_1 \
    --save-dir models/ippo/seed_1_ext
```

### DQN

```bash
python train.py --algo dqn \
    --episodes 10000 \
    --seed 1 \
    --save-dir models/dqn/seed_1 \
    --checkpoint-steps 250000,500000,1000000 \
    --move-bias 0.7 \
    --memory-size 100000
    --eps-decay 200000
```

### Key training flags

| Flag | Default | Description |
|------|---------|-------------|
| `--algo` | `ippo` | Algorithm: `dqn` or `ippo` |
| `--max-steps` | 500000 | Total environment steps (IPPO) |
| `--episodes` | 1000 | Training episodes (DQN) |
| `--memory-size` | 50000 | Replay buffer capacity (DQN) |
| `--eps-decay` | 20000 | epsilon Decay (DQN) |
| `--shape-coef` | 12.0 | Potential-based shaping strength |
| `--kill-bonus` | 5.0 | Training-only yautja bonus per kill |
| `--whiff-penalty` | −0.2 | Training-only human penalty for out-of-range attacks |
| `--map-size` | 50 | Grid side length |
| `--n-humans` | 10 | Human agents |
| `--n-yautja` | 1 | Yautja agents |
| `--resume` | — | Checkpoint dir to load weights from |
| `--save-dir` | — | Where to write checkpoints |
| `--checkpoint-steps` | — | Comma-separated step milestones to snapshot |
|`--move-bias` | 0.7 | increases the probability of selecting a move action during epsilon-greedy exploration. Useful for DQN because humans have many more attack actions than move actions, so uniform random exploration is heavily biased toward attacking |

---

## Evaluation

Renders the environment in a window and prints per-episode scores. Map size and agent counts must match the values used during training. Example:

```bash
python eval.py --algo ippo \
    --human-ckpt  models/ippo/seed_1/human_ippo.pt \
    --yautja-ckpt models/ippo/seed_1/yautja_ippo.pt \
```

### Key eval flags

| Flag | Default | Description |
|------|---------|-------------|
| `--algo` | `ippo` | Must match the training algorithm |
| `--human-ckpt` | required | Path to human `.pt` checkpoint |
| `--yautja-ckpt` | required | Path to yautja `.pt` checkpoint |
| `--episodes` | 10 | Episodes to run |
| `--fps` | 12 | Rendering framerate |
| `--map-size` | 50 | Must match training |
| `--n-humans` | 10 | Must match training |
| `--n-yautja` | 1 | Must match training |
---

## Plotting
```bash
python plot_eval.py --models-dir models/ippo --episodes 20 --out report/figs
```

## Configuration

Agent stats and environment layout are in the `config/` directory:

- `config/agent_config.yaml` — HP, speed, damage, view/attack ranges, cloak and plasma parameters, per-team rewards, etc
- `config/env_config.yaml` — map size, population, obstacle densities, extraction zone parameters, noise map settings, etc

Changes to these files take effect immediately without modifying any Python code.

---

## Project structure

```
train.py              — DQN / IPPO training loop
eval.py               — evaluation and rendering
plot_eval.py          — evaluation and plotting
src/
  env.py              — PettingZoo parallel environment (MAgent2 backend)
  rewards.py          — reward helpers
config/
  agent_config.yaml
  env_config.yaml
models/               — saved checkpoints (not included in zip, models are too large for the project submission)
```
