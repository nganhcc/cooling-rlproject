#!/usr/bin/env python3
"""
Real-time Training Monitor for DQN Agent

This script provides real-time monitoring of training progress:
- Live plotting of training metrics
- Performance tracking
- Early stopping based on performance
- Training statistics
"""

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from agents.DQNAgent import DQNAgent, DiscreteActionMapper, safe_env_step
from envs.datacenter_env import DataCenterEnv


class TrainingMonitor:
    def __init__(self, checkpoint_dir: str = "checkpoints", update_freq: int = 10):
        self.checkpoint_dir = checkpoint_dir
        self.update_freq = update_freq
        self.metrics_history = {
            'episodes': [],
            'rewards': [],
            'losses': [],
            'q_values': [],
            'epsilon': [],
            'episode_lengths': []
        }
        self.last_checkpoint = None
        self.setup_plot()
    
    def setup_plot(self):
        """Setup the monitoring plots."""
        plt.ion()  # Interactive mode
        self.fig, self.axes = plt.subplots(2, 3, figsize=(18, 10))
        self.fig.suptitle('DQN Training Monitor', fontsize=16)
        
        # Initialize empty plots
        self.axes[0, 0].set_title('Episode Rewards')
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Reward')
        self.axes[0, 0].grid(True, alpha=0.3)
        
        self.axes[0, 1].set_title('Training Loss')
        self.axes[0, 1].set_xlabel('Update Step')
        self.axes[0, 1].set_ylabel('Loss')
        self.axes[0, 1].grid(True, alpha=0.3)
        
        self.axes[0, 2].set_title('Q-Values')
        self.axes[0, 2].set_xlabel('Episode')
        self.axes[0, 2].set_ylabel('Q-Value')
        self.axes[0, 2].grid(True, alpha=0.3)
        
        self.axes[1, 0].set_title('Epsilon Decay')
        self.axes[1, 0].set_xlabel('Episode')
        self.axes[1, 0].set_ylabel('Epsilon')
        self.axes[1, 0].grid(True, alpha=0.3)
        
        self.axes[1, 1].set_title('Episode Lengths')
        self.axes[1, 1].set_xlabel('Episode')
        self.axes[1, 1].set_ylabel('Length')
        self.axes[1, 1].grid(True, alpha=0.3)
        
        self.axes[1, 2].set_title('Recent Performance')
        self.axes[1, 2].set_xlabel('Episode')
        self.axes[1, 2].set_ylabel('Reward')
        self.axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def update_metrics(self, checkpoint_data: dict):
        """Update metrics from checkpoint data."""
        if 'rewards_history' in checkpoint_data:
            rewards = checkpoint_data['rewards_history']
            self.metrics_history['episodes'] = list(range(1, len(rewards) + 1))
            self.metrics_history['rewards'] = rewards
        
        if 'losses' in checkpoint_data:
            self.metrics_history['losses'] = checkpoint_data['losses']
        
        if 'q_values_history' in checkpoint_data:
            self.metrics_history['q_values'] = checkpoint_data['q_values_history']
        
        if 'epsilon_history' in checkpoint_data:
            self.metrics_history['epsilon'] = checkpoint_data['epsilon_history']
        
        if 'episode_lengths' in checkpoint_data:
            self.metrics_history['episode_lengths'] = checkpoint_data['episode_lengths']
    
    def plot_metrics(self):
        """Update the plots with current metrics."""
        # Clear all axes
        for ax in self.axes.flat:
            ax.clear()
        
        # Episode rewards
        if self.metrics_history['rewards']:
            episodes = self.metrics_history['episodes']
            rewards = self.metrics_history['rewards']
            
            self.axes[0, 0].plot(episodes, rewards, alpha=0.6, color='blue', label='Episode Reward')
            
            # Moving average
            if len(rewards) >= 10:
                window = min(50, len(rewards) // 10)
                moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
                self.axes[0, 0].plot(episodes[window-1:], moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
            
            self.axes[0, 0].set_title('Episode Rewards')
            self.axes[0, 0].set_xlabel('Episode')
            self.axes[0, 0].set_ylabel('Reward')
            self.axes[0, 0].legend()
            self.axes[0, 0].grid(True, alpha=0.3)
        
        # Training loss
        if self.metrics_history['losses']:
            losses = self.metrics_history['losses']
            loss_steps = list(range(len(losses)))
            
            self.axes[0, 1].plot(loss_steps, losses, alpha=0.6, color='red', label='Training Loss')
            
            # Moving average
            if len(losses) >= 10:
                window = min(100, len(losses) // 10)
                moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
                self.axes[0, 1].plot(loss_steps[window-1:], moving_avg, 'orange', linewidth=2, label=f'Moving Avg ({window})')
            
            self.axes[0, 1].set_title('Training Loss')
            self.axes[0, 1].set_xlabel('Update Step')
            self.axes[0, 1].set_ylabel('Loss')
            self.axes[0, 1].legend()
            self.axes[0, 1].grid(True, alpha=0.3)
        
        # Q-values
        if self.metrics_history['q_values']:
            episodes = self.metrics_history['episodes']
            q_values = self.metrics_history['q_values']
            
            self.axes[0, 2].plot(episodes, q_values, alpha=0.6, color='green', label='Q-Value')
            self.axes[0, 2].set_title('Q-Values')
            self.axes[0, 2].set_xlabel('Episode')
            self.axes[0, 2].set_ylabel('Q-Value')
            self.axes[0, 2].legend()
            self.axes[0, 2].grid(True, alpha=0.3)
        
        # Epsilon decay
        if self.metrics_history['epsilon']:
            episodes = self.metrics_history['episodes']
            epsilon = self.metrics_history['epsilon']
            
            self.axes[1, 0].plot(episodes, epsilon, alpha=0.6, color='purple', label='Epsilon')
            self.axes[1, 0].set_title('Epsilon Decay')
            self.axes[1, 0].set_xlabel('Episode')
            self.axes[1, 0].set_ylabel('Epsilon')
            self.axes[1, 0].legend()
            self.axes[1, 0].grid(True, alpha=0.3)
        
        # Episode lengths
        if self.metrics_history['episode_lengths']:
            episodes = self.metrics_history['episodes']
            lengths = self.metrics_history['episode_lengths']
            
            self.axes[1, 1].plot(episodes, lengths, alpha=0.6, color='orange', label='Episode Length')
            self.axes[1, 1].set_title('Episode Lengths')
            self.axes[1, 1].set_xlabel('Episode')
            self.axes[1, 1].set_ylabel('Length')
            self.axes[1, 1].legend()
            self.axes[1, 1].grid(True, alpha=0.3)
        
        # Recent performance (last 50 episodes)
        if self.metrics_history['rewards']:
            rewards = self.metrics_history['rewards']
            episodes = self.metrics_history['episodes']
            
            recent_episodes = episodes[-50:] if len(episodes) > 50 else episodes
            recent_rewards = rewards[-50:] if len(rewards) > 50 else rewards
            
            self.axes[1, 2].plot(recent_episodes, recent_rewards, alpha=0.6, color='blue', label='Recent Rewards')
            
            if len(recent_rewards) >= 10:
                window = min(10, len(recent_rewards) // 2)
                moving_avg = np.convolve(recent_rewards, np.ones(window)/window, mode='valid')
                self.axes[1, 2].plot(recent_episodes[window-1:], moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
            
            self.axes[1, 2].set_title('Recent Performance (Last 50 Episodes)')
            self.axes[1, 2].set_xlabel('Episode')
            self.axes[1, 2].set_ylabel('Reward')
            self.axes[1, 2].legend()
            self.axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.draw()
        plt.pause(0.01)
    
    def check_for_updates(self):
        """Check for new checkpoints and update plots."""
        checkpoint_files = []
        
        if os.path.exists(self.checkpoint_dir):
            for file in os.listdir(self.checkpoint_dir):
                if file.endswith('.pth') and 'checkpoint_episode_' in file:
                    checkpoint_files.append(file)
        
        if not checkpoint_files:
            return False
        
        # Get the latest checkpoint
        latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        checkpoint_path = os.path.join(self.checkpoint_dir, latest_checkpoint)
        
        if checkpoint_path == self.last_checkpoint:
            return False
        
        self.last_checkpoint = checkpoint_path
        
        try:
            # Load checkpoint data
            checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
            self.update_metrics(checkpoint_data)
            self.plot_metrics()
            
            # Print current status
            if 'rewards_history' in checkpoint_data:
                rewards = checkpoint_data['rewards_history']
                if rewards:
                    recent_avg = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
                    print(f"Episode {len(rewards)}: Recent avg reward = {recent_avg:.2f}")
            
            return True
            
        except Exception as e:
            print(f"Error loading checkpoint {checkpoint_path}: {e}")
            return False
    
    def monitor(self, refresh_interval: float = 5.0):
        """Start monitoring training progress."""
        print(f"Monitoring training in {self.checkpoint_dir}")
        print(f"Refresh interval: {refresh_interval} seconds")
        print("Press Ctrl+C to stop monitoring")
        
        try:
            while True:
                self.check_for_updates()
                time.sleep(refresh_interval)
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
        finally:
            plt.ioff()
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="Monitor DQN training progress")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory to monitor")
    parser.add_argument("--refresh_interval", type=float, default=5.0, help="Refresh interval in seconds")
    
    args = parser.parse_args()
    
    monitor = TrainingMonitor(args.checkpoint_dir)
    monitor.monitor(args.refresh_interval)


if __name__ == "__main__":
    main()
