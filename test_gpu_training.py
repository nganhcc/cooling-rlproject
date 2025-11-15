#!/usr/bin/env python3
"""
Test GPU training with a small example
"""

import torch
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from agents.DQNAgent import DQNAgent, DiscreteActionMapper
from envs.datacenter_env import DataCenterEnv

def test_gpu_training():
    print("=== GPU Training Test ===")
    
    # Check CUDA
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Create environment
    env = DataCenterEnv()
    mapper = DiscreteActionMapper(env.action_space, n_bins=5)  # Small for testing
    
    # Get observation dimension
    obs_sample, _ = env.reset()
    obs_dim = int(np.array(obs_sample).reshape(-1).shape[0])
    
    print(f"Observation dim: {obs_dim}")
    print(f"Action space: {mapper.n_actions} actions")
    
    # Create agent (will auto-detect GPU)
    agent = DQNAgent(
        obs_dim=obs_dim,
        n_actions=mapper.n_actions,
        buffer_size=1000,  # Small for testing
        batch_size=32,
        hidden_dims=(64, 64)  # Small network for testing
    )
    
    print(f"Agent device: {agent.device}")
    
    # Test a few episodes
    print("\n=== Testing Training ===")
    for episode in range(5):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(10):  # Short episodes
            # Select action
            action_idx = agent.select_action(state, epsilon=0.1)
            action = mapper.index_to_action(action_idx)
            
            # Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.push_transition(state, action_idx, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # Optimize
        loss = agent.optimize()
        
        loss_str = f"{loss:.4f}" if (loss is not None) else "N/A"
        print(f"Episode {episode+1}: Reward={total_reward:.2f}, Loss={loss_str}")
        
        # Check GPU memory usage
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / 1024**2
            print(f"  GPU memory used: {memory_used:.1f} MB")
    
    print("\n=== Test Complete ===")
    if torch.cuda.is_available():
        print(f"Max GPU memory used: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")
    
    env.close()

if __name__ == "__main__":
    import numpy as np
    test_gpu_training()

