#!/usr/bin/env python3
"""
Model Evaluation Script for DQN Agent

This script provides comprehensive evaluation capabilities for trained DQN models:
- Load trained models from checkpoints
- Evaluate performance over multiple episodes
- Generate detailed performance reports
- Compare different models
- Visualize training progress
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from agents.DQNAgent import DQNAgent, DiscreteActionMapper, safe_env_step
from envs.datacenter_env import DataCenterEnv


def load_agent_from_checkpoint(checkpoint_path: str, obs_dim: int, n_actions: int, device: torch.device = None):
    """Load a trained agent from checkpoint file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    agent = DQNAgent(obs_dim=obs_dim, n_actions=n_actions, device=device)
    checkpoint_data = agent.load(checkpoint_path)
    
    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"Training episode: {checkpoint_data.get('episode', 'Unknown')}")
    print(f"Total steps: {agent.total_steps}")
    
    return agent, checkpoint_data


def evaluate_model(env, agent, mapper, num_episodes: int = 100, render: bool = False):
    """Evaluate model performance and return detailed metrics."""
    print(f"\n=== Evaluating Model for {num_episodes} episodes ===")
    
    eval_results = agent.evaluate(env, mapper, num_episodes=num_episodes, render=render)
    
    print(f"\n=== Evaluation Results ===")
    print(f"Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"Mean Episode Length: {eval_results['mean_length']:.1f}")
    print(f"Mean Q-Value: {eval_results['mean_q_value']:.3f}")
    print(f"Min Reward: {np.min(eval_results['rewards']):.2f}")
    print(f"Max Reward: {np.max(eval_results['rewards']):.2f}")
    
    return eval_results


def plot_training_curves(checkpoint_data: dict, save_path: str = None):
    """Plot training curves from checkpoint data."""
    if 'rewards_history' not in checkpoint_data:
        print("No training history found in checkpoint")
        return
    
    rewards = checkpoint_data['rewards_history']
    losses = checkpoint_data.get('losses', [])
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    axes[0, 0].plot(rewards, alpha=0.6, label='Episode Reward')
    if len(rewards) >= 10:
        # Moving average
        window = min(50, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(rewards)), moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss curve
    if losses:
        axes[0, 1].plot(losses, alpha=0.6, label='Training Loss')
        if len(losses) >= 10:
            window = min(100, len(losses) // 10)
            moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
            axes[0, 1].plot(range(window-1, len(losses)), moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].set_xlabel('Update Step')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, 'No loss data available', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Training Loss')
    
    # Reward distribution
    axes[1, 0].hist(rewards, bins=30, alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(np.mean(rewards), color='red', linestyle='--', label=f'Mean: {np.mean(rewards):.2f}')
    axes[1, 0].set_title('Reward Distribution')
    axes[1, 0].set_xlabel('Reward')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning progress (recent vs early performance)
    if len(rewards) >= 20:
        early_rewards = rewards[:len(rewards)//4]
        recent_rewards = rewards[-len(rewards)//4:]
        axes[1, 1].boxplot([early_rewards, recent_rewards], labels=['Early', 'Recent'])
        axes[1, 1].set_title('Learning Progress')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Not enough data for comparison', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Learning Progress')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    else:
        plt.show()


def compare_models(checkpoint_paths: list, env, num_episodes: int = 50):
    """Compare multiple trained models."""
    print(f"\n=== Comparing {len(checkpoint_paths)} models ===")
    
    # Setup environment
    obs_sample, _ = env.reset()
    obs_dim = int(np.array(obs_sample).reshape(-1).shape[0])
    mapper = DiscreteActionMapper(env.action_space, n_bins=9)
    
    results = {}
    
    for i, checkpoint_path in enumerate(checkpoint_paths):
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}")
            continue
            
        print(f"\nEvaluating model {i+1}: {os.path.basename(checkpoint_path)}")
        
        try:
            agent, checkpoint_data = load_agent_from_checkpoint(
                checkpoint_path, obs_dim, mapper.n_actions
            )
            
            eval_results = evaluate_model(env, agent, mapper, num_episodes=num_episodes)
            results[checkpoint_path] = {
                'eval_results': eval_results,
                'checkpoint_data': checkpoint_data
            }
            
        except Exception as e:
            print(f"Error loading {checkpoint_path}: {e}")
            continue
    
    # Print comparison table
    if results:
        print(f"\n{'Model':<30} {'Mean Reward':<12} {'Std Reward':<12} {'Mean Length':<12} {'Episodes':<10}")
        print("-" * 80)
        
        for path, data in results.items():
            eval_res = data['eval_results']
            episodes = data['checkpoint_data'].get('episode', 'Unknown')
            print(f"{os.path.basename(path):<30} {eval_res['mean_reward']:<12.2f} {eval_res['std_reward']:<12.2f} {eval_res['mean_length']:<12.1f} {episodes:<10}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained DQN models")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--env", type=str, default="DataCenterEnv-v0", help="Environment name")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument("--render", action="store_true", help="Render environment during evaluation")
    parser.add_argument("--plot", action="store_true", help="Plot training curves")
    parser.add_argument("--save_plot", type=str, help="Save plot to file")
    parser.add_argument("--compare", nargs="+", help="Compare multiple checkpoints")
    parser.add_argument("--n_bins", type=int, default=9, help="Number of action bins")
    
    args = parser.parse_args()
    
    # Create environment
    try:
        env = DataCenterEnv()
    except Exception as e:
        print(f"Error creating environment: {e}")
        return
    
    # Get environment info
    obs_sample, _ = env.reset()
    obs_dim = int(np.array(obs_sample).reshape(-1).shape[0])
    mapper = DiscreteActionMapper(env.action_space, n_bins=args.n_bins)
    
    print(f"Environment: {args.env}")
    print(f"Observation dimension: {obs_dim}")
    print(f"Action space: {mapper.n_actions} discrete actions")
    
    if args.compare:
        # Compare multiple models
        compare_models(args.compare, env, args.episodes)
    else:
        # Evaluate single model
        if not os.path.exists(args.checkpoint):
            print(f"Checkpoint not found: {args.checkpoint}")
            return
        
        # Load and evaluate model
        agent, checkpoint_data = load_agent_from_checkpoint(
            args.checkpoint, obs_dim, mapper.n_actions
        )
        
        eval_results = evaluate_model(env, agent, mapper, args.episodes, args.render)
        
        # Plot training curves if requested
        if args.plot or args.save_plot:
            plot_training_curves(checkpoint_data, args.save_plot)
    
    env.close()


if __name__ == "__main__":
    main()
