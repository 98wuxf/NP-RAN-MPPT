"""
NP-RAN: Neural Physics-guided Reactive Attention Network
========================================================

This module implements the NP-RAN architecture with:
- Attention Gate: Learns to weight important features
- Residual Path: Maintains gradient flow
- Hadamard Product: Fuses attention and residual features

Reference:
    Wu, X. (2026). NP-RAN: Neural Physics-guided Reactive Attention Network 
    for Maximum Power Point Tracking. IEEE Transactions on Power Electronics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NPRANet(nn.Module):
    """
    NP-RAN Network Architecture for Behavior Cloning.
    
    State space (physics-informed):
        [P_t, dP_t, V_t, dV_t] where dP and dV are power/voltage differences
    
    Action space:
        Delta duty cycle adjustment
    """
    
    def __init__(self, state_dim=4, action_dim=1):
        super(NPRANet, self).__init__()
        
        # Feature extraction layer: 64 dimensions
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU()
        )
        
        # Attention gate: outputs 32-dimensional weights
        self.attention_gate = nn.Sequential(
            nn.Linear(64, 32),
            nn.Sigmoid()  # Soft gating in [0, 1]
        )
        
        # Residual path: outputs 32-dimensional features
        self.res_path = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # Output layer
        self.output = nn.Linear(32, action_dim)
        
    def forward(self, x):
        """
        Forward pass with attention-residual fusion.
        
        Args:
            x: State tensor [batch_size, state_dim]
            
        Returns:
            action: Delta duty cycle [batch_size, action_dim]
        """
        # Extract features
        feat = self.feature_layer(x)
        
        # Attention weights a (32-dim)
        a = self.attention_gate(feat)
        
        # Residual output r (32-dim)
        r = self.res_path(feat)
        
        # Core: Hadamard product (element-wise multiplication)
        # This allows attention to selectively amplify residual features
        out = a * r
        
        # Output Delta d
        return self.output(out)


class NP_RAN(nn.Module):
    """
    Actor network for REINFORCE algorithm.
    Outputs mean and log_std for Gaussian policy.
    
    This is the RL version of NPRANet with stochastic policy.
    """
    
    def __init__(self, state_dim=4, action_dim=1, hidden_dim=64):
        super(NP_RAN, self).__init__()
        
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.attention_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Sigmoid()
        )
        
        self.res_path = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Output mean and log_std for Gaussian policy
        self.mean_head = nn.Linear(hidden_dim // 2, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
    def forward(self, state):
        """
        Returns:
            mean: Mean of action distribution
            std: Standard deviation of action distribution
        """
        feat = self.feature_layer(state)
        a = self.attention_gate(feat)
        r = self.res_path(feat)
        fused = a * r
        
        mean = self.mean_head(fused)
        std = torch.exp(self.log_std)
        
        return mean, std
    
    def get_action(self, state, deterministic=False):
        """Sample action from policy."""
        mean, std = self.forward(state)
        
        if deterministic:
            return mean, mean, None
        
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, mean, log_prob


class VanillaRL(nn.Module):
    """
    Vanilla RL baseline (Ablation Study).
    
    Uses simple [V, I] state without physics features (dP, dV).
    This demonstrates the importance of physics-guided state space.
    
    Architecture matches the original training script for checkpoint compatibility.
    """
    
    def __init__(self, state_dim=2, action_dim=1, hidden_dim=64):
        super(VanillaRL, self).__init__()
        
        # Simple MLP without attention mechanism
        # Architecture matches train_vanilla_rl.py
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
            nn.Tanh()  # Output [-1, 1]
        )
        
    def forward(self, state):
        """Forward pass."""
        feat = self.feature(state)
        action = self.policy(feat)
        return action
    
    def get_action(self, state, deterministic=False):
        """Sample action from policy."""
        action = self.forward(state)
        return action, action, None
