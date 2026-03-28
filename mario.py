import itertools
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim
from experience_replay import ReplayMemory
from wrapper import apply_wrappers
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from dqn import MARIO_DQN
import yaml
import os
import numpy as np


os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

CUSTOM_MOVEMENT = [
        ['right'],      # always move forward
        ['right', 'A'], # move forward + jump
        ['right', 'B'],
        ['right', 'A', 'B'],
]


RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Mario:
    
    def __init__(self, param_set):
        self.param_set = param_set
        
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]
    
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_decay = params["epsilon_decay"]
        self.epsilon_min = params["epsilon_min"]
        
        self.replay_memory_size = params["replay_memory_size"]
        
        self.mini_batch_size = params["mini_batch_size"]
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
        
        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = None  
        
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")
    
    def run(self, is_training=False, render=False):
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
        env = JoypadSpace(env, CUSTOM_MOVEMENT)
        
        env = apply_wrappers(env)
        
        resume_from = os.path.join(RUNS_DIR, f"{self.param_set}.pt")
        num_actions = env.action_space.n
        
        policy_dqn = MARIO_DQN(num_actions).to(device)
        
        if is_training and os.path.exists(resume_from):
            checkpoint = torch.load(resume_from, map_location=device)
            policy_dqn.load_state_dict(checkpoint)
            print("Resumed from saved model")
        
        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            
            target_dqn = MARIO_DQN(num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
        
            steps = 0
            
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            
            best_reward = float("-inf")
            
            if os.path.exists(self.LOG_FILE):
                with open(self.LOG_FILE, "r") as f:
                    lines = f.readlines()
                for line in reversed(lines):
                    import re
                    match = re.search(r"New best=([\d.]+)", line)
                    if match:
                        best_reward = float(match.group(1))
                        print(f"Resuming with best reward={best_reward:.2f}")
                        break
            
            burnin = 2000
            learn_every = 3
        else:
            
            checkpoint = torch.load(self.MODEL_FILE, weights_only=True, map_location=device)
            policy_dqn.load_state_dict(checkpoint)
            policy_dqn.eval()
            
            INFERENCE_LOG = os.path.join(RUNS_DIR, f"{self.param_set}_inference.log")
            episode = 0
            best_x = 0
            x_pos_history = []
            episode_count=0
        
        for episode in itertools.count():
            raw_state= env.reset()
            
            if isinstance(raw_state, tuple):
                raw_state = raw_state[0]
            state = torch.tensor(raw_state.__array__(), dtype=torch.float32).to(device=device)
            
            episode_reward = 0
            done = False
            stuck_steps = 0
            prev_x = 0
            
            
            while not done :
                if render:
                    env.render()
                    time.sleep(0.05)
                    
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.long, device = device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(0)).squeeze().argmax()
                        
                
                step_result = env.step(action.item())

                if len(step_result) == 5:
                    next_state, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    next_state, reward, done, info = step_result
                
                if isinstance(next_state, tuple):
                    next_state = next_state[0]
                next_state = torch.tensor(next_state.__array__(), dtype=torch.float32).to(device)
                
                # ---- REWARD SHAPING ----
                x_pos = info.get("x_pos", 0)
                x_delta = x_pos - prev_x

                # Single clean forward progress reward
                if x_delta > 2:
                    reward += x_delta * 0.1
                    stuck_steps = 0
                elif x_delta <= 2:
                    reward -= 0.5
                    stuck_steps += 1
                    if x_delta < 0:
                        reward -= 2.0
                    else:
                        reward -= 0.5
                    
                    
                if stuck_steps >= 150:
                    reward = -15
                    done = True

                # Death/win
                if info.get("flag_get", False):
                    reward += 200
                    done=True
                elif done and not info.get("flag_get", False):
                    reward -= 50

                prev_x = x_pos
                episode_reward += reward
                reward = torch.tensor(reward, dtype=torch.float, device = device)
                    
                if is_training:
                    
                    
                    memory.append(state.cpu(), action.cpu(), next_state.cpu(), reward.cpu(), done)
                    steps+=1
                        
                    if steps > burnin and steps % learn_every == 0 :    
                        if len(memory) > self.mini_batch_size:
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)
                    
                    # FIX 2: sync target network using modulo on total steps
                    if steps % self.network_sync_rate == 0:
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                # Checking if the player is still alive
                state = next_state
                
            if is_training:
                
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                
                print(f"Episode={episode+1} | Reward={episode_reward:.2f} | Epsilon={epsilon:.4f} | Steps={steps} | x_pos={prev_x}")
            
            
                if episode_reward > best_reward:
                    best_reward = episode_reward
                    best_x = info.get("x_pos", 0)  # track this too
                    log_msg = f"New best={episode_reward:.2f} at episode={episode+1} | x_pos={best_x}"
                    print(log_msg)
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
            else:
                episode_count += 1
                x_pos_history.append(prev_x)

                if prev_x > best_x:
                    best_x = prev_x

                avg_x = sum(x_pos_history[-10:]) / min(len(x_pos_history), 10)
                flag = info.get("flag_get", False)

                log_msg = (
                    f"Episode={episode_count} | "
                    f"Reward={episode_reward:.2f} | "
                    f"x_pos={prev_x} | "
                    f"Best_x={best_x} | "
                    f"Avg_x(10)={avg_x:.0f} | "
                    f"Flag={'YES' if flag else 'no'}"
                )
                print(log_msg)
                    
                    
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states,rewards, dones = zip(*mini_batch)
        
        states = torch.stack(states).to(device)
        actions = torch.stack(actions).to(device)
        next_states = torch.stack(next_states).to(device)
        rewards = torch.stack(rewards).to(device)
        dones = torch.tensor(dones).float().to(device=device)
        
        # calculate Q-value - if done is True => Zero
        
        with torch.no_grad():
            best_actions = policy_dqn(next_states).argmax(dim=1)
            target_q = rewards + (1-dones) * self.gamma * target_dqn(next_states).gather(1, best_actions.unsqueeze(1)).squeeze()
            
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        
        loss = self.loss_fn(current_q, target_q)
            
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparameters", help="parameter set name")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    
    mario = Mario(param_set=args.hyperparameters)
    
    if args.train:
        mario.run(is_training=True)
    else:
        mario.run(is_training=False, render=True)           