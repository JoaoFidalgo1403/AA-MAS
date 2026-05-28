# AA-MAS Predator-Prey

### Setup (linux)
1. Get Python 3.11
2. Create a virtual environment and activate it
```bash
python3 -m venv venv
source venv/bin/activate
```
3. Install dependencies
```bash
pip install -r requirements.txt
```

### Run pre-trained models (both DQN and MADDPG when available)
- example: `python run.py --episodes 5 --max-steps 500`

### Train with periodic snapshots
- DQN snapshots (every 25 episodes):
`python train.py --algo dqn --episodes 200 --max-steps 10000 --seed 1 --checkpoint-interval 25 --save-dir models/baseline_q/seed_1`
- MADDPG snapshots (every 25k steps):
`python train.py --algo maddpg --max-steps 200000 --num-envs 4 --seed 1 --checkpoint-interval 25000 --save-dir models/maddpg/seed_1`

### Evaluate mixed and ensemble matchups
- DQN vs DQN:
`python evaluate_matchups.py --human-controller dqn --yautja-controller dqn --human-dqn models/baseline_q/seed_1/human_dqn.pt --yautja-dqn models/baseline_q/seed_1/yautja_dqn.pt --episodes 20 --max-steps 1000`
- MADDPG ensemble (humans) vs MADDPG single-policy (yautja):
`python evaluate_matchups.py --human-controller maddpg --yautja-controller maddpg --human-maddpg models/maddpg/seed_1/maddpg_agent.pt --human-maddpg models/maddpg/seed_2/maddpg_agent.pt --yautja-maddpg models/maddpg/seed_1/maddpg_agent.pt --episodes 20 --max-steps 1000`

### Full seeded pipeline (train + evaluate)
- example:
`python experiments.py --seeds 1,2,3 --output-dir experiment_outputs --device cpu`
