import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.optim import Adam

# Import necessary components from the other files
from envs.datacenter_env import DataCenterEnv
from config import parameters as P

# --- PPO Hyperparameters ---
# Training parameters
GAMMA = 0.99  # Discount factor
LAMBDA = 0.95  # GAE-Lambda factor
CLIP_RATIO = 0.2  # PPO clipping parameter
ENTROPY_COEFF = 0.01  # Entropy regularization coefficient
VF_COEFF = 0.5  # Value function loss coefficient
PPO_EPOCHS = 10  # Number of PPO epochs (K)
ACTOR_LR = 3e-4  # Learning rate for the Actor network
CRITIC_LR = 1e-3  # Learning rate for the Critic network
HIDDEN_SIZES = [64, 64]  # Hidden layer sizes for MLPs

# Training specific constants
PPO_STEPS = 4096  # Number of steps to collect before a PPO update
TOTAL_TIMESTEPS = 1_000_000


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    """Simple Multi-Layer Perceptron (MLP) creator."""
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Actor network for continuous action space (Gaussian policy)."""

    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__()
        # Mean network
        self.mu_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], nn.Tanh)

        # Log standard deviation parameter (initialized to a small negative value for stability)
        log_std = -0.5 * torch.ones(act_dim, dtype=torch.float32)
        self.log_std = nn.Parameter(log_std)

    def _distribution(self, obs):
        """Creates a Normal distribution object based on observation."""
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std)
        return Normal(mu, std)

    def _log_prob(self, dist, act):
        """Calculates the log probability of an action."""
        # Sum over action dimensions
        return dist.log_prob(act).sum(axis=-1)

    def forward(self, obs, act=None):
        """
        Calculates the policy distribution, an action (if not provided),
        and the log-probability of that action.
        """
        dist = self._distribution(obs)
        if act is None:
            # Sample an action from the base distribution
            action_in_dist_space = dist.rsample()
            # Apply tanh to squish to [-1, 1], then scale to [0, 1] for environment
            action = (torch.tanh(action_in_dist_space) + 1) / 2

            # Calculate log_prob of the sampled action in the transformed space
            # This accounts for the change in density due to tanh transformation (SAC-style log_prob)
            log_prob = self._log_prob(dist, action_in_dist_space) - torch.log(
                1 - action * action + 1e-6
            ).sum(axis=-1)

            return action, log_prob

        # If action is provided (during PPO update)
        # Transform action from env space [0, 1] back to tanh space [-1, 1]
        action_in_tanh_space = act * 2 - 1
        # Transform action from tanh space [-1, 1] back to distribution space (-inf, inf)
        action_in_dist_space = torch.atanh(action_in_tanh_space)

        # Calculate log_prob, applying the correction term for tanh transformation
        log_prob = self._log_prob(dist, action_in_dist_space) - torch.log(
            1 - action_in_tanh_space.pow(2) + 1e-6
        ).sum(axis=-1)
        return log_prob


class Critic(nn.Module):
    """Critic network to estimate the Value function V(s)."""

    def __init__(self, obs_dim, hidden_sizes):
        super().__init__()
        self.v_net = mlp([obs_dim] + list(hidden_sizes) + [1])

    def forward(self, obs):
        # Squeeze the output to make it (batch_size,) instead of (batch_size, 1)
        return self.v_net(obs).squeeze(-1)


class PPOBuffer:
    """A buffer for storing trajectories and computing advantages and returns."""

    def __init__(self, size, obs_dim, act_dim, gamma=0.99, lam=0.95):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)

        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)

        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size

    def store(self, obs, act, rew, val, logp):
        """Stores one step of transition."""
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.ptr += 1

    def finish_path(self, last_val=0):
        """Computes GAE-Advantage and Rewards-to-Go (Returns)."""
        path_slice = slice(self.path_start_idx, self.ptr)

        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        # GAE-Lambda advantage computation
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = self._discount_cumsum(deltas, self.gamma * self.lam)

        # Rewards-to-go (Returns) computation
        self.ret_buf[path_slice] = self._discount_cumsum(rews, self.gamma)[:-1]

        self.path_start_idx = self.ptr

    def get(self):
        """Returns all data necessary for PPO update and resets the buffer."""
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        # Convert numpy arrays to PyTorch tensors
        data = dict(
            obs=self.obs_buf,
            act=self.act_buf,
            ret=self.ret_buf,
            adv=self.adv_buf,
            logp=self.logp_buf,
        )

        # Normalize advantages
        mean, std = np.mean(data["adv"]), np.std(data["adv"])
        data["adv"] = (data["adv"] - mean) / (std + 1e-8)

        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data.items()}

    def _discount_cumsum(self, x, discount):
        """Helper function to compute discounted cumulative sums of vectors."""
        # Simple reversed cumulative sum
        return np.append(x[::-1].cumsum()[::-1], 0)[:-1]


class PPOAgent:
    """Proximal Policy Optimization Agent."""

    def __init__(self, env):
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create actor and critic
        self.actor = Actor(self.obs_dim, self.act_dim, HIDDEN_SIZES).to(self.device)
        self.critic = Critic(self.obs_dim, self.act_dim, HIDDEN_SIZES).to(self.device)

        # Create optimizers
        self.pi_optimizer = Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.vf_optimizer = Adam(self.critic.parameters(), lr=CRITIC_LR)

        # Create buffer
        self.buffer = PPOBuffer(
            size=PPO_STEPS,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            gamma=GAMMA,
            lam=LAMBDA,
        )

    @torch.no_grad()
    def get_action(self, obs):
        """Selects an action based on the current policy and estimates V(s)."""
        obs = torch.as_tensor(obs, dtype=torch.float32).to(self.device)

        # Get action and log probability from actor
        act, logp = self.actor(obs)

        # Get value estimate from critic
        val = self.critic(obs)

        # Return numpy arrays for interaction with the environment
        return act.cpu().numpy(), val.cpu().numpy(), logp.cpu().numpy()

    def update(self):
        """Performs PPO updates using the data in the buffer."""
        data = self.buffer.get()
        data = {k: v.to(self.device) for k, v in data.items()}

        obs, act, ret, adv, logp_old = (
            data["obs"],
            data["act"],
            data["ret"],
            data["adv"],
            data["logp"],
        )

        # PPO optimization loop
        for i in range(PPO_EPOCHS):
            # --- Policy (Actor) Update ---
            self.pi_optimizer.zero_grad()

            # Recalculate log probabilities with the current policy
            logp = self.actor(obs, act)

            # Calculate PPO ratio
            ratio = torch.exp(logp - logp_old)

            # PPO clipping objective
            clip_adv = torch.clamp(ratio, 1 - CLIP_RATIO, 1 + CLIP_RATIO) * adv

            # Policy loss (maximize: ratio * adv, minimize: clipped_adv)
            pi_loss = -(torch.min(ratio * adv, clip_adv)).mean()

            # Add entropy bonus (maximize entropy)
            dist = self.actor._distribution(obs)
            # Log_std is a single tensor, need to expand it for entropy calculation
            entropy = (
                (dist.base_dist.entropy() + torch.log(1 - (act * 2 - 1).pow(2) + 1e-6))
                .sum(axis=-1)
                .mean()
            )
            pi_loss -= ENTROPY_COEFF * entropy

            # Update actor
            pi_loss.backward()
            self.pi_optimizer.step()

            # --- Value (Critic) Update ---
            self.vf_optimizer.zero_grad()

            # Current value estimate
            v = self.critic(obs)

            # Mean Squared Error loss between V(s) and Returns
            vf_loss = VF_COEFF * ((v - ret) ** 2).mean()

            # Update critic
            vf_loss.backward()
            self.vf_optimizer.step()

        # Print update stats
        print(
            f"PPO Update: Pi Loss={pi_loss.item():.4f}, VF Loss={vf_loss.item():.4f}, Entropy={entropy.item():.4f}"
        )


def train_ppo():
    """Main training function for the DataCenterEnv using PPO."""

    # 1. Environment and Agent Setup
    seed = 42
    np.random.seed(seed)

    # Create the environment (3 racks, 288 steps/day)
    env = DataCenterEnv(n_racks=3, episode_len=288)

    # Initialize the PPO agent
    agent = PPOAgent(env)
    print(f"PPO Agent initialized on device: {agent.device}")

    # --- Training Loop ---
    obs, info = env.reset(seed=seed)
    total_steps = 0
    ep_rew = 0
    ep_len = 0

    print("Starting PPO training...")

    while total_steps < TOTAL_TIMESTEPS:
        # Collect trajectories until the buffer is full
        for t in range(PPO_STEPS):
            # Agent selects action and estimates value
            action, value, logp = agent.get_action(obs)

            # Step the environment
            # Action is clipped in the environment step, but action from agent is already in [0,1]
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store transition in buffer
            agent.buffer.store(obs, action, reward, value, logp)

            # Update tracking metrics
            obs = next_obs
            ep_rew += reward
            ep_len += 1
            total_steps += 1

            # Check for episode termination
            if done:
                # Compute GAE-Lambda for the finished trajectory
                agent.buffer.finish_path(last_val=0)

                print(
                    f"Step {total_steps} | Episode Finished | Return: {ep_rew:.2f} | Length: {ep_len} | T_max: {info['T_max']:.2f} | Energy: {info['energy']:.2f}kW"
                )

                # Reset environment and episode metrics
                obs, info = env.reset()
                ep_rew = 0
                ep_len = 0
                break  # Break out of the inner loop to update PPO

        # Perform the PPO update after collecting PPO_STEPS or after episode termination
        if total_steps % PPO_STEPS == 0:
            # Estimate value for the last observation (if not done)
            if not done:
                _, last_val, _ = agent.get_action(obs)
                agent.buffer.finish_path(last_val=last_val)

            # Perform PPO optimization update
            agent.update()

    print("\nTraining finished.")


# Check if PyTorch is installed before running
if __name__ == "__main__":
    try:
        train_ppo()
    except ImportError:
        print("=" * 60)
        print("PyTorch not found.")
        print("Please ensure PyTorch is installed to run the PPO training script.")
        print("Install with: pip install torch")
        print("=" * 60)
    except FileNotFoundError as e:
        print("=" * 60)
        print(f"File Error: {e}")
        print(
            "Please ensure 'data_center_env.py' and 'config.py' are present in the same directory."
        )
        print("=" * 60)
