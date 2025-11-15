import os
import time
import csv
import numpy as np
from collections import deque

import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.optim as optim

import gymnasium as gym

from envs.datacenter_env import DataCenterEnv

# Hyperparameters
ENV_ID = None
N_RACKS = 3
EPISODE_LEN = 288

SEED = 0
TOTAL_UPDATES = 2000  # number of PPO updates
STEPS_PER_UPDATE = 2048  # timesteps collected per update
NUM_EPOCHS = 10  # epochs per update
MINI_BATCH_SIZE = 64
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
ENT_COEF = 0.0
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
LR = 3e-4
WEIGHT_DECAY = 0.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "checkpoints/ppo_checkpoints"
LOG_CSV = "logs/ppo_train_log.csv"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)


# -----------------------
# Utilities
# -----------------------
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------
# Network (Actor-Critic)
# -----------------------
class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=(256, 256), activation=nn.Tanh):
        super().__init__()
        # shared body
        layers = []
        last = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(activation())
            last = h
        self.body = nn.Sequential(*layers)

        # actor head: output mean of Gaussian (action space continuous [0,1]^2)
        self.mu_head = nn.Linear(last, act_dim)
        # log std as parameter (one per action)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        # critic head: scalar value
        self.v_head = nn.Linear(last, 1)

        # init small weights for stability
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, obs):
        x = self.body(obs)
        mu = self.mu_head(x)
        v = self.v_head(x).squeeze(-1)
        std = torch.exp(self.log_std)
        return mu, std, v

    def get_action_and_value(self, obs, action=None):
        mu, std, v = self.forward(obs)
        dist = Normal(mu, std)
        if action is None:
            action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, logp, entropy, v


# -----------------------
# Rollout Buffer
# -----------------------
class RolloutBuffer:
    def __init__(self, obs_dim, act_dim, buffer_size, device):
        self.device = device
        self.obs_buf = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((buffer_size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(buffer_size, dtype=np.float32)
        self.val_buf = np.zeros(buffer_size, dtype=np.float32)
        self.logp_buf = np.zeros(buffer_size, dtype=np.float32)
        self.adv_buf = np.zeros(buffer_size, dtype=np.float32)
        self.ret_buf = np.zeros(buffer_size, dtype=np.float32)
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = buffer_size

    def store(self, obs, act, rew, val, logp):
        assert self.ptr < self.max_size, "Buffer overflow"
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.ptr += 1

    def finish_path(self, last_val=0, gamma=0.99, lam=0.95):
        """
        Compute GAE-Lambda advantages and rewards-to-go (returns)
        for the trajectory that just ended.
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        # GAE-Lambda advantage
        # td-error= reward_t + gamma * value_t+1 - value_t
        deltas = rews[:-1] + gamma * vals[1:] - vals[:-1]

        advs = discount_cumsum(deltas, gamma * lam)
        self.adv_buf[path_slice] = advs

        # returns (reward-to-go)= reward_t + discount * reward_t+1 + discount ^2 * reward_t+2 + ...

        rets = discount_cumsum(rews, gamma)[:-1]
        self.ret_buf[path_slice] = rets

        self.path_start_idx = self.ptr

    def get(self):
        assert self.ptr == self.max_size, "Buffer not full"
        self.ptr = 0
        self.path_start_idx = 0

        # normalize advantages
        adv_mean = np.mean(self.adv_buf)
        adv_std = np.std(self.adv_buf) + 1e-8
        self.adv_buf = (self.adv_buf - adv_mean) / adv_std

        # convert to torch tensors
        data = dict(
            obs=torch.as_tensor(self.obs_buf, dtype=torch.float32, device=self.device),
            act=torch.as_tensor(self.act_buf, dtype=torch.float32, device=self.device),
            ret=torch.as_tensor(self.ret_buf, dtype=torch.float32, device=self.device),
            adv=torch.as_tensor(self.adv_buf, dtype=torch.float32, device=self.device),
            logp=torch.as_tensor(
                self.logp_buf, dtype=torch.float32, device=self.device
            ),
        )
        return data


# compute advantage= td-error_t + discount * td-error_t+1 + (discount)^2 * td-error_t+2 + ....
def discount_cumsum(x, discount):
    """
    compute discounted cumulative sums of vectors
    input: [x0, x1, x2] output: [x0 + discount*x1 + discount^2*x2, x1 + discount*x2, x2]
    """
    out = np.zeros_like(x, dtype=np.float32)
    running = 0.0
    for i in reversed(range(len(x))):
        running = x[i] + discount * running
        out[i] = running
    return out


# -----------------------
# PPO Train Loop
# -----------------------
def train():
    set_seed(SEED)

    # Create environment
    env = DataCenterEnv(n_racks=N_RACKS, episode_len=EPISODE_LEN)
    obs, _ = env.reset()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Build agent
    agent = MLPActorCritic(obs_dim, act_dim).to(DEVICE)
    optimizer = optim.Adam(agent.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Buffer
    buffer = RolloutBuffer(obs_dim, act_dim, STEPS_PER_UPDATE, DEVICE)

    # Logging
    best_reward = -1e9
    reward_deque = deque(maxlen=100)
    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "timestep", "avg_return_100", "last_return"])

    global_step = 0

    for update in range(1, TOTAL_UPDATES + 1):
        # Collect rollouts
        obs, _ = env.reset()
        ep_returns = []
        ep_len = 0
        ep_ret = 0.0

        for step in range(STEPS_PER_UPDATE):
            obs_tensor = torch.as_tensor(
                obs, dtype=torch.float32, device=DEVICE
            ).unsqueeze(0)
            with torch.no_grad():
                mu, std, val = agent.forward(obs_tensor)
                dist = Normal(mu, std)
                action = dist.sample().cpu().numpy().squeeze(0)
                logp = (
                    dist.log_prob(
                        torch.as_tensor(action, dtype=torch.float32, device=DEVICE)
                    )
                    .sum(-1)
                    .item()
                )

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            buffer.store(obs, action, reward, val.item(), logp)
            ep_ret += reward
            ep_len += 1
            global_step += 1

            obs = next_obs

            if done:
                # when episode ends, bootstrap value is 0 (since terminal)
                buffer.finish_path(last_val=0, gamma=GAMMA, lam=GAE_LAMBDA)
                reward_deque.append(ep_ret)
                ep_returns.append(ep_ret)
                obs, _ = env.reset()
                ep_ret = 0.0
                ep_len = 0

        # If trajectory didn't end exactly at buffer boundary: bootstrap with last value estimate
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(
            0
        )
        with torch.no_grad():
            _, _, _, last_val = agent.get_action_and_value(obs_tensor)
            last_val = last_val.item()
        buffer.finish_path(last_val=last_val, gamma=GAMMA, lam=GAE_LAMBDA)

        # Get data from buffer
        data = buffer.get()
        # PPO update
        for epoch in range(NUM_EPOCHS):
            # create minibatches
            idxs = np.arange(STEPS_PER_UPDATE)
            np.random.shuffle(idxs)
            for start in range(0, STEPS_PER_UPDATE, MINI_BATCH_SIZE):
                mb_idx = idxs[start : start + MINI_BATCH_SIZE]
                mb = {k: v[mb_idx] for k, v in data.items()}

                # Evaluate current policy on minibatch actions
                mu, std, values = agent.forward(mb["obs"])
                dist = Normal(mu, std)
                logp = dist.log_prob(mb["act"]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                # Policy loss
                ratio = torch.exp(logp - mb["logp"])
                surr1 = ratio * mb["adv"]
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * mb["adv"]
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (MSE)
                value_loss = ((values - mb["ret"]) ** 2).mean()

                loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # Logging + checkpoint
        avg_return_100 = np.mean(reward_deque) if reward_deque else 0.0
        last_return = ep_returns[-1] if ep_returns else 0.0

        print(
            f"Update {update}/{TOTAL_UPDATES}  Global step {global_step}  AvgReturn100 {avg_return_100:.3f}  LastReturn {last_return:.3f}"
        )

        with open(LOG_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([update, global_step, avg_return_100, last_return])

        # Save checkpoint periodically
        if update % 50 == 0:
            ckpt_path = os.path.join(MODEL_DIR, f"ppo_update_{update}.pth")
            torch.save(agent.state_dict(), ckpt_path)

        # small early stopping based on performance (optional)
        if avg_return_100 > 10000:  # adjust as meaningful for your env
            print("Reached high performance threshold; stopping early.")
            break

    # final save
    torch.save(agent.state_dict(), os.path.join(MODEL_DIR, "ppo_final.pth"))
    env.close()
    print("Training complete.")


if __name__ == "__main__":
    train()
