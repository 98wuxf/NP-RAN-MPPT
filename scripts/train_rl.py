"""
Reinforcement Learning Fine-tuning Script
=========================================

Fine-tune NP-RAN using REINFORCE algorithm with physics-aware reward function.

Reward function:
    R = α·(P_t - P_{t-1}) - β·|dP/dt| + γ·(P_t/P_max)³

Physics guidance:
    - Power improvement term (α·ΔP)
    - Ripple suppression term (-β·|dP/dt|)
    - High-power prioritization (cubic scaling)

Usage:
    python scripts/train_rl.py --bc-checkpoint experiments/checkpoints/np_ran_bc.pth

Output:
    - experiments/checkpoints/np_ran_rl.pth
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from env.pv_env import PVBoostEnv
from models.np_ran import NP_RAN


class RewardNormalizer:
    """Running statistics for reward normalization."""
    
    def __init__(self, gamma=0.99):
        self.gamma = gamma
        self.returns = deque(maxlen=10000)
        self.mean = 0
        self.std = 1
        
    def update(self, rewards):
        """Update running statistics."""
        self.returns.extend(rewards)
        if len(self.returns) > 100:
            self.mean = np.mean(self.returns)
            self.std = np.std(self.returns) + 1e-8
    
    def normalize(self, reward):
        """Normalize reward."""
        return (reward - self.mean) / self.std


def compute_physics_reward(p, p_old, p_max, alpha=1.0, beta=0.1, gamma=0.5):
    """
    Physics-aware reward function.
    
    Components:
        1. Power improvement: α·(P_t - P_{t-1})
        2. Ripple penalty: -β·|dP/dt|
        3. High-power bonus: γ·(P_t/P_max)³
    """
    delta_p = p - p_old
    
    # Power improvement term
    reward_improve = alpha * delta_p
    
    # Ripple suppression term (penalty for large power fluctuations)
    ripple_penalty = -beta * abs(delta_p)
    
    # Cubic power scaling (prioritizes high-power states)
    power_ratio = p / p_max if p_max > 0 else 0
    reward_power = gamma * (power_ratio ** 3)
    
    return reward_improve + ripple_penalty + reward_power


def train_rl(args):
    """Train NP-RAN with REINFORCE algorithm."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create environment
    env = PVBoostEnv()
    
    # Create model
    model = NP_RAN(state_dim=4, action_dim=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Load BC checkpoint if provided
    if args.bc_checkpoint and os.path.exists(args.bc_checkpoint):
        print(f"Loading BC checkpoint: {args.bc_checkpoint}")
        checkpoint = torch.load(args.bc_checkpoint, map_location=device, weights_only=False)
        # Load only matching layers
        model_dict = model.state_dict()
        pretrained_dict = checkpoint['model_state_dict']
        pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                          if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print("BC pretraining loaded successfully")
    
    # Reward normalizer
    reward_norm = RewardNormalizer()
    
    # Training loop
    best_reward = -float('inf')
    episode_rewards = []
    
    for episode in range(args.episodes):
        # Reset environment
        G = np.random.choice([800, 1000, 1200])  # Random irradiance
        env.reset(G=G, initial_duty=0.5)
        
        # Episode storage
        log_probs = []
        rewards = []
        
        p_old = 0.0
        v_old = 0.0
        
        for step in range(args.steps_per_episode):
            # Physics-aware state: [P, dP, V, dV]
            p = env.P_pv
            v = env.V_pv
            state = np.array([p, p - p_old, v, v - v_old], dtype=np.float32)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            # Get action
            action, mean, log_prob = model.get_action(state_tensor)
            delta_d = action.cpu().numpy()[0, 0]
            
            # Clip action
            delta_d = np.clip(delta_d, -0.01, 0.01)
            
            # Step environment
            _, _, _ = env.step(delta_d)
            
            # Compute reward
            reward = compute_physics_reward(
                env.P_pv, p, env.P_mpp,
                alpha=args.alpha, beta=args.beta, gamma=args.gamma
            )
            
            log_probs.append(log_prob)
            rewards.append(reward)
            
            p_old, v_old = p, v
        
        # Update reward normalizer
        reward_norm.update(rewards)
        
        # Normalize rewards
        normalized_rewards = [reward_norm.normalize(r) for r in rewards]
        
        # Compute returns (discounted cumulative rewards)
        returns = []
        G_return = 0
        for r in reversed(normalized_rewards):
            G_return = r + args.gamma * G_return
            returns.insert(0, G_return)
        
        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        
        # Policy gradient update
        loss = 0
        for log_prob, G_t in zip(log_probs, returns):
            loss -= log_prob * G_t
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        episode_reward = sum(rewards)
        episode_rewards.append(episode_reward)
        
        # Logging
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode+1}/{args.episodes}, "
                  f"Avg Reward: {avg_reward:.2f}, "
                  f"Current: {episode_reward:.2f}")
            
            # Save best model
            if avg_reward > best_reward:
                best_reward = avg_reward
                save_path = Path(args.output)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                torch.save({
                    'episode': episode,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'reward': best_reward
                }, save_path)
    
    print(f"\nTraining complete!")
    print(f"Best reward: {best_reward:.2f}")
    print(f"Model saved to: {args.output}")


def main():
    parser = argparse.ArgumentParser(description='RL Fine-tuning for NP-RAN')
    parser.add_argument('--bc-checkpoint', type=str,
                        default='experiments/checkpoints/np_ran_bc.pth',
                        help='Path to BC pre-trained checkpoint')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--steps-per-episode', type=int, default=200, help='Steps per episode')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--alpha', type=float, default=1.0, help='Power improvement weight')
    parser.add_argument('--beta', type=float, default=0.1, help='Ripple penalty weight')
    parser.add_argument('--output', type=str,
                        default='experiments/checkpoints/np_ran_rl.pth',
                        help='Output checkpoint path')
    args = parser.parse_args()
    
    train_rl(args)


if __name__ == '__main__':
    main()
