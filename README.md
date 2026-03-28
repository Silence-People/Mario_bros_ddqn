# 🍄 Mario Double DQN — Teaching an AI to Play Super Mario Bros

A Deep Reinforcement Learning agent trained to play **Super Mario Bros 1-1** using Double DQN with experience replay, reward shaping, and convolutional feature extraction — trained on GPU via Google Colab.

This project follows my progression through deep learning: **ANN → CNN → RNN → Flappy Bird DQN → Mario Double DQN**.

---

## Demo

The agent learns to navigate obstacles, avoid enemies, and push toward the flagpole — purely from pixel observations and a reward signal.

---

## Architecture

### Neural Network (DQN)
- **Input**: 4 stacked grayscale frames (84×84) — gives the agent a sense of motion
- **Conv layers**: 3 convolutional layers (32→64→64 filters) to extract spatial features
- **Fully connected**: 3136 → 512 → 4 actions

```
Input (4×84×84)
    → Conv2d(4, 32, 8×8, stride=4) + ReLU
    → Conv2d(32, 64, 4×4, stride=2) + ReLU
    → Conv2d(64, 64, 3×3, stride=1) + ReLU
    → Flatten → Linear(3136, 512) → Linear(512, 4)
```

### Double DQN
Uses a **policy network** and a **target network** to stabilise training:
- Policy network selects the best action
- Target network evaluates it
- Target network syncs every 1000 steps

This breaks the feedback loop that causes standard DQN to diverge.

---

## Action Space

Only 4 actions (instead of the full NES controller):

| Action | Description |
|--------|-------------|
| `right` | Move forward |
| `right + A` | Move forward + jump |
| `right + B` | Move forward + run |
| `right + A + B` | Move forward + run + jump |

Mario only needs to go right, so this simplification helps learning significantly.

---

## Reward Shaping

Raw game rewards are sparse, so custom shaping guides the agent:

| Condition | Reward |
|-----------|--------|
| Moving forward (x_delta > 0) | `+x_delta × 0.1` |
| Standing still | `-0.5` |
| Moving backward | `-2.0` |
| Stuck for 150+ steps | `-10`, episode ends |
| Death | `-30` |
| Reaching the flag | `+150` |

---

## Environment Wrappers

| Wrapper | Purpose |
|---------|---------|
| `SkipFrame(4)` | Repeat each action for 4 frames — speeds up training |
| `GrayScaleObservation` | Converts RGB to grayscale — reduces input complexity |
| `ResizeObservation(84)` | Resizes to 84×84 — standard DQN input size |
| `FrameStack(4)` | Stacks 4 consecutive frames — gives the agent motion information |

---

## Training Setup

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.00025 |
| Discount factor (γ) | 0.99 |
| Replay buffer | 50,000 transitions |
| Mini-batch size | 32 |
| Epsilon start | 1.0 |
| Epsilon min | 0.05 |
| Epsilon decay | 0.9995 |
| Network sync rate | every 1,000 steps |
| Burn-in | 2,000 steps before learning |
| Learn every | 3 steps |

Training was done on **Google Colab T4 GPU** with model checkpoints saved to Google Drive.

---

## Training Progress

The agent showed clear learning progression:

```
Episode 1    →  x_pos ~700
Episode 50   →  x_pos ~1100
Episode 200  →  x_pos ~1800
Episode 300  →  x_pos ~2400
Episode 600+ →  x_pos ~1900 consistently (approaching flag at ~3180)
```

The best single run reached **x_pos 3161** — just steps from the flagpole.

---

## Project Structure

```
Mario_Double_DQN/
├── mario.py              # Main training/inference loop
├── dqn.py                # Neural network architecture
├── wrapper.py            # Environment preprocessing wrappers
├── experience_replay.py  # Replay memory buffer
├── parameters.yaml       # Hyperparameter configuration
└── runs/
    ├── supermariobros.pt     # Saved model weights
    └── supermariobros.log    # Training log
```

---

## Running the Project

### Install dependencies
```bash
pip install gym==0.25.2 gym-super-mario-bros nes-py torch torchvision numpy==1.26.4
```

### Train
```bash
python mario.py supermariobros --train
```

### Watch the agent play
```bash
python mario.py supermariobros
```

### Train on Google Colab (recommended)
1. Change runtime to T4 GPU
2. Upload all project files
3. Mount Google Drive for persistent model saving
4. Run `!python mario.py supermariobros --train`

---

## Key Learnings

- **Reward shaping is critical** — sparse rewards alone don't work for Mario. Forward progress bonuses and stuck penalties make training dramatically faster.
- **Double DQN matters** — standard DQN overestimates Q-values and diverges. The target network stabilises training significantly.
- **Epsilon scheduling is tricky** — too slow and the agent explores forever; too fast and it exploits a poor policy before learning enough.
- **Frame stacking gives motion** — a single frame has no velocity information. Stacking 4 frames lets the agent infer speed and direction of enemies and Mario himself.
- **GPU training is essential** — the M4 MacBook Air throttles under sustained training. Colab T4 is ~5× faster and doesn't overheat.

---

## My Deep Learning Journey

This project is part of my ongoing learning path through deep learning:

| Project | Concepts |
|---------|----------|
| ANN projects | Fundamentals, backpropagation, activations |
| CNN projects | Convolutional layers, image classification |
| RNN projects | Sequential data, LSTM, time series |
| Flappy Bird DQN | Reinforcement learning fundamentals, Q-learning |
| **Mario Double DQN** | **Double DQN, reward shaping, frame stacking, GPU training** |
