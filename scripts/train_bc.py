"""
Behavior Cloning (BC) Pre-training Script
=========================================

Pre-train NP-RAN using expert demonstrations from Incremental Conductance (InC) algorithm.
This provides a warm start for RL fine-tuning.

Usage:
    python scripts/train_bc.py --data data/expert_mppt_data_v5.csv --epochs 100

Output:
    - experiments/checkpoints/np_ran_bc.pth
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from models.np_ran import NPRANet


class ExpertDataset(Dataset):
    """Dataset for expert demonstrations."""
    
    def __init__(self, data_path):
        df = pd.read_csv(data_path)
        
        # Physics-aware features: [P, dP, V, dV]
        self.states = df[['P', 'dP', 'V', 'dV']].values.astype(np.float32)
        self.actions = df['action'].values.astype(np.float32).reshape(-1, 1)
        
        print(f"Loaded {len(self.states)} expert samples")
        
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]


def train_bc(args):
    """Train NP-RAN with behavior cloning."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    dataset = ExpertDataset(args.data)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Create model
    model = NPRANet(state_dim=4, action_dim=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for states, actions in dataloader:
            states = states.to(device)
            actions = actions.to(device)
            
            # Forward pass
            pred_actions = model(states)
            loss = criterion(pred_actions, actions)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.6f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = Path(args.output)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss
            }, save_path)
    
    print(f"\nTraining complete!")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Model saved to: {args.output}")


def main():
    parser = argparse.ArgumentParser(description='BC Pre-training for NP-RAN')
    parser.add_argument('--data', type=str, default='data/expert_mppt_data_v5.csv',
                        help='Path to expert data CSV')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--output', type=str, 
                        default='experiments/checkpoints/np_ran_bc.pth',
                        help='Output checkpoint path')
    args = parser.parse_args()
    
    train_bc(args)


if __name__ == '__main__':
    main()
