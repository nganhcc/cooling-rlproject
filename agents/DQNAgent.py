"""
DQN agent adapted to your DataCenterEnv (continuous 2-D actions) by discretizing actions.

Features:
- Discretize each action dimension into `n_bins` -> total actions = n_bins**action_dim
- Standard DQN with target network, replay buffer, decayed epsilon-greedy
- Handles gymnasium reset() and step()
- Simple multi Layrrer perceptron Q-network
"""

import os
import random
from collections import deque, namedtuple
from itertools import product
from typing import List, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# tao data structure moi
Transition = namedtuple(
    "Transition", ("state", "action", "reward", "next_state", "done")
)


# replay buffer chua cac samples
class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        random.seed(seed)
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states = torch.tensor(np.array([b.state for b in batch]), dtype=torch.float32)
        actions = torch.tensor([b.action for b in batch], dtype=torch.int64).unsqueeze(
            1
        )
        rewards = torch.tensor(
            [b.reward for b in batch], dtype=torch.float32
        ).unsqueeze(1)
        next_states = torch.tensor(
            np.array([b.next_state for b in batch]), dtype=torch.float32
        )
        dones = torch.tensor([b.done for b in batch], dtype=torch.float32).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):  # inherit tu nn.Modle
    # input(# features of state): state(s)      output(# discretized actions):Q(s,a)   -> moi dau ra tuong uong voi 1 Q(s,a) voi cac action a khac nhau
    def __init__(self, input_dim: int, output_dim: int, hidden_dims=(256, 256)):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# chuyen action_space tu cotinuous sang dicrete de chay duoc Q net
class DiscreteActionMapper:
    """
    Map discrete action indices <-> continuous action vectors by forming a grid.
    For action_space Box(low=0, high=1, shape=(k,)) we create n_bins per axis.
    """

    def __init__(self, action_space: gym.spaces.Box, n_bins: int = 11):
        # dam bao action space trong 1 khoang lien tuc
        assert isinstance(action_space, gym.spaces.Box)
        assert np.all(np.isfinite(action_space.low)) and np.all(
            np.isfinite(action_space.high)
        )

        self.low = action_space.low
        self.high = action_space.high
        self.shape = action_space.shape  # e.g., (2,)
        self.dim = int(np.prod(self.shape))
        self.n_bins = n_bins

        grids = [
            np.linspace(self.low[i], self.high[i], n_bins) for i in range(self.dim)
        ]

        self.actions = np.array(
            list(product(*grids)), dtype=np.float32
        )  # shape (n_actions, dim)
        self.n_actions = len(self.actions)

    def index_to_action(self, idx: int) -> np.ndarray:
        return self.actions[int(idx)]

    def action_to_index(self, action: np.ndarray) -> int:
        action = np.asarray(action).reshape(-1)
        d = np.linalg.norm(self.actions - action, axis=1)
        return int(np.argmin(d))


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        device: torch.device = None,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        gamma: float = 0.99,  # he so triet khau phan thuong trong tuong lai
        lr: float = 1e-3,
        target_update_freq_steps: int = 1000,  # update target_q_net sau 1 so lan update q_net
        tau: float = 1.0,  # he so trong viec update target_q_net
        hidden_dims=(256, 256),  # 2 lop 256 neurons
        seed: int = 0,
    ):
        # Force GPU usage if available
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = torch.device("cpu")
                print("CUDA not available, using CPU")
        else:
            self.device = device

        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.target_update_freq_steps = target_update_freq_steps

        # tao ngau nhien
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        # load vao ram 2 mang Qnet va Target_q_net
        self.q_net = QNetwork(obs_dim, n_actions, hidden_dims).to(self.device)
        self.target_q_net = QNetwork(obs_dim, n_actions, hidden_dims).to(self.device)
        # load weights, params tu q_net sang target_q_net
        # dam bao 2 q_net va target_q_net ban dau co cung weights, params
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        # set optimizer cho Q_net
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_size, seed=seed)
        self.learn_steps = 0
        self.total_steps = 0

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        # exploration
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        # explooitation -> chon a de duocc Q(s,a) max  given s
        with torch.no_grad():
            q = self.q_net(state_t)
            action = int(q.argmax(dim=1).item())
        return action

    def push_transition(self, state, action_idx, reward, next_state, done):
        self.replay.push(state, int(action_idx), float(reward), next_state, float(done))

    def soft_update_target(self):
        # hard update -> copy y nguyen tu q_net sang target_q_net
        if self.tau >= 1.0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        else:
            # soft update -> tau * (params cua q_net) + (1-tau) * (params cua target_q_net)
            for param, target_param in zip(
                self.q_net.parameters(), self.target_q_net.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

    def optimize(self):
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(
            self.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q_values = self.q_net(states).gather(1, actions)  # (B,1)

        with torch.no_grad():
            # lay max Q(s,a) tu target_q_net
            next_q = self.target_q_net(next_states).max(1)[0].unsqueeze(1)
            # neu done thi target=reward boi khong con phan thuong tuong lai
            target = rewards + (1.0 - dones) * (self.gamma * next_q)

        # chay backward tren Q_net
        loss = nn.functional.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10)
        self.optimizer.step()

        self.learn_steps += 1

        # Ta can giu mot mang Target_q_net khong cap nhap lien tuc nhu Q_net vi ta muon giu duoc su on dinh khi tinh toan Target
        # khong chi di theo mot huong phan ki neu chi dung mot mang Q_net de tinh target va cap nhat lien tuc

        # update Target_q_net co chu ki
        if self.total_steps % self.target_update_freq_steps == 0:
            self.soft_update_target()

        return loss.item()

    # luu model vao checkpoint
    def save(
        self,
        path: str,
        episode: int = None,
        rewards_history: list = None,
        losses: list = None,
    ):
        checkpoint_data = {
            "q_net": self.q_net.state_dict(),
            "target_q_net": self.target_q_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "learn_steps": self.learn_steps,
            "total_steps": self.total_steps,
        }

        # Add training metadata if provided
        if episode is not None:
            checkpoint_data["episode"] = episode
        if rewards_history is not None:
            checkpoint_data["rewards_history"] = rewards_history
        if losses is not None:
            checkpoint_data["losses"] = losses

        torch.save(checkpoint_data, path)

    # ta luu model theo chu ki de tranh bi mat toan bo du lieuj neu qua trinh train bi loi
    # sau moi lan luu can load lai model, metadata vao RAM
    def load(self, path: str):
        """Load agent state and training metadata from checkpoint file."""
        data = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(data["q_net"])
        self.target_q_net.load_state_dict(data.get("target_q_net", data["q_net"]))
        if "optimizer" in data:
            self.optimizer.load_state_dict(data["optimizer"])
        if "learn_steps" in data:
            self.learn_steps = data["learn_steps"]
        if "total_steps" in data:
            self.total_steps = data["total_steps"]
        return data

    # ham danh gia model
    def evaluate(self, env, mapper, num_episodes: int = 10, render: bool = False):
        """Evaluate the agent's performance over multiple episodes."""
        self.q_net.eval()  # Set to evaluation mode

        eval_rewards = []
        eval_lengths = []
        eval_q_values = []

        for ep in range(num_episodes):
            reset_res = env.reset()
            if isinstance(reset_res, tuple) and len(reset_res) == 2:
                state, _ = reset_res
            else:
                state = reset_res

            ep_reward = 0.0
            ep_length = 0
            ep_q_vals = []

            while True:
                # Select action greedily (no exploration) boi dang danh gia chinh sach PI nen chi chon action co Q(s,a) max
                state_tensor = (
                    torch.tensor(state, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(self.device)
                )
                with torch.no_grad():
                    q_vals = self.q_net(state_tensor)
                    action_idx = int(q_vals.argmax().item())
                    ep_q_vals.append(q_vals.max().item())

                action_continuous = mapper.index_to_action(action_idx)
                next_state, reward, done, info = safe_env_step(env, action_continuous)

                if render:
                    env.render()  # If environment supports rendering

                state = next_state
                ep_reward += reward
                ep_length += 1

                if done:
                    break

            eval_rewards.append(ep_reward)
            eval_lengths.append(ep_length)
            eval_q_values.append(np.mean(ep_q_vals))

            if render:
                print(
                    f"Episode {ep+1}: Reward={ep_reward:.2f}, Length={ep_length}, Avg Q={np.mean(ep_q_vals):.3f}"
                )

        self.q_net.train()  # Set back to training mode

        return {
            "rewards": eval_rewards,
            "lengths": eval_lengths,
            "q_values": eval_q_values,
            "mean_reward": np.mean(eval_rewards),
            "std_reward": np.std(eval_rewards),
            "mean_length": np.mean(eval_lengths),
            "mean_q_value": np.mean(eval_q_values),
        }


# xu li cho dung dau vao cho ca hai phien ban  gym va gymnasium
def safe_env_step(env, action):
    """
    Handle both gym (obs, reward, done, info) and gymnasium (obs, reward, terminated, truncated, info)
    Returns: next_obs, reward, done(bool), info(dict)
    """
    step_result = env.step(action)
    if len(step_result) == 4:
        # legacy gym: (obs, reward, done, info)
        next_obs, reward, done, info = step_result
    elif len(step_result) == 5:
        # gymnasium: (obs, reward, terminated, truncated, info)
        next_obs, reward, terminated, truncated, info = step_result
        done = bool(terminated or truncated)
    else:
        raise RuntimeError("Unexpected env.step() return signature")
    return next_obs, reward, done, info


def train(
    env,
    n_bins: int = 9,
    num_episodes: int = 500,
    max_steps_per_episode: int = 288,
    buffer_size: int = 100_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    lr: float = 1e-3,
    start_epsilon: float = 1.0,
    end_epsilon: float = 0.02,
    epsilon_decay_episodes: int = 300,
    target_update_freq_steps: int = 1000,
    tau: float = 1.0,
    seed: int = 0,
    checkpoint_dir: str = "checkpoints",
    save_freq: int = 50,
    resume_from: str = None,
):
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # create action mapper
    mapper = DiscreteActionMapper(env.action_space, n_bins=n_bins)
    print(
        f"Discretized actions: {mapper.n_actions} (n_bins={n_bins}, action_dim={mapper.dim})"
    )

    # observation dim
    obs_sample, _ = env.reset(seed=seed)
    obs_dim = int(np.array(obs_sample).reshape(-1).shape[0])

    agent = DQNAgent(
        obs_dim=obs_dim,
        n_actions=mapper.n_actions,
        buffer_size=buffer_size,
        batch_size=batch_size,
        gamma=gamma,
        lr=lr,
        target_update_freq_steps=target_update_freq_steps,
        tau=tau,
        hidden_dims=(256, 256),
        seed=seed,
    )

    # Load lai model va metadata
    start_episode = 1
    rewards_history = []
    losses = []

    if resume_from and os.path.exists(resume_from):
        print(f"Resuming training from {resume_from}")
        checkpoint_data = agent.load(resume_from)
        if "rewards_history" in checkpoint_data:
            rewards_history = checkpoint_data["rewards_history"]
        if "losses" in checkpoint_data:
            losses = checkpoint_data["losses"]
        if "episode" in checkpoint_data:
            start_episode = checkpoint_data["episode"] + 1
        print(f"Resumed from episode {start_episode}, total steps: {agent.total_steps}")

    def epsilon_for(ep):
        return max(
            end_epsilon,
            start_epsilon
            - (start_epsilon - end_epsilon) * (ep / epsilon_decay_episodes),
        )

    # Training metrics tracking
    episode_rewards = []
    episode_lengths = []
    q_values_history = []
    loss_history = []
    epsilon_history = []

    # Best model tracking
    best_avg_reward = float("-inf")
    best_episode = 0

    for ep in range(start_episode, num_episodes + 1):
        reset_res = env.reset(seed=seed + ep)
        if isinstance(reset_res, tuple) and len(reset_res) == 2:
            state, _ = reset_res
        else:
            state = reset_res

        ep_reward = 0.0
        ep_length = 0
        ep_q_values = []
        ep_losses = []

        for t in range(max_steps_per_episode):
            epsilon = epsilon_for(ep)
            a_idx = agent.select_action(state, epsilon)
            a_cont = mapper.index_to_action(a_idx)
            next_state, reward, done, info = safe_env_step(env, a_cont)

            agent.push_transition(state, a_idx, reward, next_state, done)
            agent.total_steps += 1
            loss = agent.optimize()

            # Track Q-values for monitoring
            with torch.no_grad():
                state_tensor = (
                    torch.tensor(state, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(agent.device)
                )
                q_vals = agent.q_net(state_tensor)
                ep_q_values.append(q_vals.max().item())

            if loss is not None:
                losses.append(loss)
                ep_losses.append(loss)

            state = next_state
            ep_reward += reward
            ep_length += 1

            if done:
                break

        # Track episode metrics
        rewards_history.append(ep_reward)
        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_length)
        q_values_history.append(np.mean(ep_q_values) if ep_q_values else 0)
        epsilon_history.append(epsilon)

        if ep_losses:
            loss_history.append(np.mean(ep_losses))

        # Enhanced monitoring output
        if ep % 10 == 0:
            avg10 = float(np.mean(rewards_history[-10:]))
            avg_q = float(np.mean(q_values_history[-10:])) if q_values_history else 0
            avg_loss = float(np.mean(loss_history[-10:])) if loss_history else 0
            print(
                f"Episode {ep}\tReward={ep_reward:.2f}\tAvg10={avg10:.2f}\tQ={avg_q:.3f}\tLoss={avg_loss:.4f}\tEps={epsilon:.3f}\tLen={ep_length}\tBuffer={len(agent.replay)}"
            )

        # Track best model
        if len(rewards_history) >= 10:
            recent_avg = float(np.mean(rewards_history[-10:]))
            if recent_avg > best_avg_reward:
                best_avg_reward = recent_avg
                best_episode = ep
                # Save best model
                best_path = os.path.join(checkpoint_dir, "best_model.pth")
                agent.save(
                    best_path,
                    episode=ep,
                    rewards_history=rewards_history,
                    losses=losses,
                )

        # Luu model dinh ki, dam bao trong truong hop bi loi khi chay, ta van luu duoc model truoc do
        if ep % save_freq == 0:
            checkpoint_path = os.path.join(
                checkpoint_dir, f"checkpoint_episode_{ep}.pth"
            )
            agent.save(
                checkpoint_path,
                episode=ep,
                rewards_history=rewards_history,
                losses=losses,
            )
            print(f"Checkpoint saved: {checkpoint_path}")

    # Save final checkpoint
    final_checkpoint_path = os.path.join(checkpoint_dir, "final_checkpoint.pth")
    agent.save(
        final_checkpoint_path,
        episode=num_episodes,
        rewards_history=rewards_history,
        losses=losses,
    )
    print(f"Final checkpoint saved: {final_checkpoint_path}")

    # Print training summary
    print(f"\n=== Training Summary ===")
    print(f"Device used: {agent.device}")
    if torch.cuda.is_available():
        print(f"GPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU memory cached: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
    print(f"Best average reward: {best_avg_reward:.2f} (episode {best_episode})")
    print(f"Final average reward: {np.mean(rewards_history[-10:]):.2f}")
    print(f"Total episodes: {len(rewards_history)}")
    print(f"Total steps: {agent.total_steps}")
    print(f"Final epsilon: {epsilon_history[-1]:.3f}")

    return (
        agent,
        mapper,
        rewards_history,
        losses,
        {
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "q_values_history": q_values_history,
            "loss_history": loss_history,
            "epsilon_history": epsilon_history,
            "best_episode": best_episode,
            "best_avg_reward": best_avg_reward,
        },
    )


if __name__ == "__main__":
    # Example run assuming your DataCenterEnv is discoverable by import or in same folder.
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env", default="DataCenterEnv-v0", help="Your env id or path (if registered)."
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=7,
        help="Bins per action dim (7 -> 7^2=49 actions).",
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints.",
    )
    parser.add_argument(
        "--save_freq", type=int, default=50, help="Save checkpoint every N episodes."
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint file to resume from.",
    )
    args = parser.parse_args()

    # If not registered, you can import and instantiate directly:
    # from your_env_module import DataCenterEnv
    # env = DataCenterEnv(n_racks=3, episode_len=288)
    # For a generic run, attempt gym.make, otherwise fallback to direct instantiation:
    try:
        env = gym.make(args.env)
    except Exception:
        # fallback: try to import local DataCenterEnv class if file present
        try:
            import sys
            from pathlib import Path

            sys.path.append(str(Path(__file__).parent.parent))
            from envs.datacenter_env import DataCenterEnv

            env = DataCenterEnv()
        except Exception as e:
            raise RuntimeError(
                "Could not create env; please instantiate DataCenterEnv manually."
            ) from e

    agent, mapper, rewards, losses, metrics = train(
        env,
        n_bins=args.n_bins,
        num_episodes=args.episodes,
        checkpoint_dir=args.checkpoint_dir,
        save_freq=args.save_freq,
        resume_from=args.resume_from,
    )
    print(
        "Training finished. Example discrete->continuous action:",
        mapper.index_to_action(0),
    )

    # Save training metrics
    metrics_path = os.path.join(args.checkpoint_dir, "training_metrics.npz")
    np.savez(metrics_path, **metrics)
    print(f"Training metrics saved to: {metrics_path}")
