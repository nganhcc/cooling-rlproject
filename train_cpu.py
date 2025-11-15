#!/usr/bin/env python3
"""
Train DQN with CPU (while waiting for GPU driver update)
"""

import torch
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from agents.DQNAgent import DQNAgent, DiscreteActionMapper, train
from envs.datacenter_env import DataCenterEnv

def main():
    print("=== Training with CPU ===")
    print("Note: This will be slower than GPU, but will work with your current setup")
    
    # Force CPU usage
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Create environment
    env = DataCenterEnv()
    
    # Train with smaller parameters for faster CPU training
    agent, mapper, rewards, losses, metrics = train(
        env=env,
        n_bins=5,  # Smaller action space
        num_episodes=100,  # Fewer episodes for testing
        max_steps_per_episode=100,  # Shorter episodes
        buffer_size=10000,  # Smaller buffer
        batch_size=32,  # Smaller batch
        lr=0.001,
        start_epsilon=1.0,
        end_epsilon=0.1,
        epsilon_decay_episodes=50,
        target_update_freq_steps=500,
        checkpoint_dir="checkpoints_cpu",
        save_freq=25,
        seed=42
    )
    
    print("\n=== Training Complete ===")
    print(f"Final average reward: {sum(rewards[-10:])/10:.2f}")
    print(f"Best reward: {max(rewards):.2f}")
    
    # Quick evaluation
    print("\n=== Quick Evaluation ===")
    eval_results = agent.evaluate(env, mapper, num_episodes=10)
    print(f"Evaluation mean reward: {eval_results['mean_reward']:.2f}")
    
    env.close()

if __name__ == "__main__":
    main()

