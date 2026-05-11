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