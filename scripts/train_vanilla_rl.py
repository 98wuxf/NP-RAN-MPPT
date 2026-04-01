"""
Vanilla RL Baseline - 消融实验
- 输入: [V, I] (移除物理特征 dP, dV)
- 奖励: R = P_curr (原始功率奖励，无物理引导)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import sys
import os
from collections import deque

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.simul.pv_env import PVBoostEnv
from src.models.np_ran import NPRANet

class VanillaRLAgent(nn.Module):
    """Vanilla RL Agent - 简化版NP-RAN"""
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=1):
        super().__init__()
        # 简化网络结构
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
            nn.Tanh()  # 输出 [-1, 1]
        )
    
    def forward(self, x):
        feat = self.feature(x)
        return self.policy(feat)

class VanillaRLTrainer:
    def __init__(self, device='cuda'):
        self.device = device
        self.env = PVBoostEnv()
        
        # 创建Vanilla RL Agent (输入2维: V, I)
        self.policy = VanillaRLAgent(input_dim=2).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=1e-4)
        
        # 训练参数
        self.max_steps = 500
        self.gamma = 0.95
        self.LABEL_SCALE = 100.0
        
        # 记录
        self.episode_rewards = []
        self.episode_powers = []
    
    def compute_returns(self, rewards):
        """计算折扣回报"""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return returns
    
    def run_episode(self, G, initial_duty):
        """运行一个episode"""
        self.env.reset()
        duty = initial_duty
        v, i, p = self.env.step(duty, G=G)
        
        log_probs = []
        rewards = []
        powers = []
        
        for step in range(self.max_steps):
            # Vanilla RL: 只输入 [V, I]
            state = torch.FloatTensor([v, i]).to(self.device)
            
            # 前向传播
            action = self.policy(state.unsqueeze(0))
            delta_d = action.item() * 0.005  # 缩放动作到 [-0.005, 0.005]
            
            # 更新duty
            duty = np.clip(duty + delta_d, 0.05, 0.95)
            v_new, i_new, p_new = self.env.step(duty, G=G)
            
            # Vanilla RL奖励: 原始功率 (无物理引导)
            reward = p_new / 500.0  # 简单归一化
            
            # 存储
            log_probs.append(torch.log(torch.abs(action) + 1e-8))
            rewards.append(reward)
            powers.append(p_new)
            
            v, i, p = v_new, i_new, p_new
        
        return log_probs, rewards, powers
    
    def update_policy(self, log_probs, rewards):
        """更新策略"""
        returns = self.compute_returns(rewards)
        returns = torch.FloatTensor(returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        loss = 0
        for log_prob, R in zip(log_probs, returns):
            loss -= log_prob * R
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def train(self, num_episodes=200):
        """训练Vanilla RL"""
        print("=" * 80)
        print("🤖 训练 Vanilla RL Baseline (消融实验)")
        print("=" * 80)
        print("配置:")
        print("  - 输入特征: [V, I] (无物理特征)")
        print("  - 奖励函数: R = P (原始功率)")
        print("  - 训练回合:", num_episodes)
        print("=" * 80)
        
        # 训练条件
        train_conditions = [
            (1000.0, 0.3), (1000.0, 0.5), (1000.0, 0.7),
            (600.0, 0.3), (600.0, 0.5), (600.0, 0.7),
            (900.0, 0.3), (900.0, 0.5), (900.0, 0.7),
        ]
        
        best_avg_power = 0
        
        for episode in range(num_episodes):
            # 随机选择训练条件
            G, initial_duty = train_conditions[episode % len(train_conditions)]
            
            # 运行episode
            log_probs, rewards, powers = self.run_episode(G, initial_duty)
            
            # 更新策略
            loss = self.update_policy(log_probs, rewards)
            
            # 记录
            avg_power = np.mean(powers[-100:])
            self.episode_rewards.append(np.sum(rewards))
            self.episode_powers.append(avg_power)
            
            # 打印进度
            if (episode + 1) % 20 == 0:
                recent_powers = self.episode_powers[-20:]
                mean_power = np.mean(recent_powers)
                max_power = np.max(recent_powers)
                
                print(f"Episode {episode+1}/{num_episodes} | "
                      f"Loss: {loss:.4f} | "
                      f"Avg Power: {mean_power:.2f}W | "
                      f"Max Power: {max_power:.2f}W")
                
                # 保存最佳模型
                if mean_power > best_avg_power:
                    best_avg_power = mean_power
                    self.save_checkpoint(episode + 1, best_avg_power)
        
        print("\n" + "=" * 80)
        print("✅ Vanilla RL 训练完成!")
        print(f"最佳平均功率: {best_avg_power:.2f}W")
        print("=" * 80)
    
    def save_checkpoint(self, episode, avg_power):
        """保存检查点"""
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'avg_power': avg_power
        }
        
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
        save_path = os.path.join(project_root, 'experiments', 'checkpoints', 'vanilla_rl_baseline.pth')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(checkpoint, save_path)
        print(f"  💾 保存模型: {save_path} (Avg Power: {avg_power:.2f}W)")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    trainer = VanillaRLTrainer(device=device)
    trainer.train(num_episodes=200)

if __name__ == "__main__":
    main()
