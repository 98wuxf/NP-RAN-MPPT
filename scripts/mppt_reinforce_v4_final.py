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

def reinforce_train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PVBoostEnv()
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    checkpoint_path = os.path.join(project_root, 'experiments', 'checkpoints', 'np_ran_pretrain_v8_emergency.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"错误: 未找到预训练模型 {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    
    model = NPRANet().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    X_mean = torch.FloatTensor(checkpoint['X_mean']).to(device)
    X_std = torch.FloatTensor(checkpoint['X_std']).to(device)
    
    LABEL_SCALE = checkpoint.get('label_scale', 100.0)
    print(f"加载预训练模型，标签缩放因子: {LABEL_SCALE}")
    
    # 优化参数
    optimizer = optim.Adam(model.parameters(), lr=2e-4)
    
    P_NORM = 500.0
    P_MPP_THEORY = 489.91
    
    # 动态alpha和beta
    alpha_base = 2.5
    beta_base = 0.05
    
    gamma = 0.95
    
    # 探索参数
    epsilon_start = 0.3
    epsilon_end = 0.05
    
    epochs = 200
    steps_per_epoch = 1000
    
    # 滑动平均窗口（平滑功率计算delta_p）
    power_window = deque(maxlen=10)
    
    print("=" * 70)
    print("🎯 NP-RAN 终极强化学习 V4 (冲刺480W+)")
    print("=" * 70)
    print(f"设备: {device}")
    print(f"学习率: {optimizer.param_groups[0]['lr']}")
    print(f"Alpha基础: {alpha_base} | Beta基础: {beta_base}")
    print(f"ΔD范围: [-0.005, 0.005] (精细微调)")
    print(f"目标功率: {P_MPP_THEORY}W")
    print("=" * 70)
    
    history = {'epoch': [], 'avg_power': [], 'avg_reward': [], 'avg_v': [], 'avg_i': [], 'duty': []}
    
    best_power = 0
    stagnant_epochs = 0
    
    for epoch in range(epochs):
        # 动态光照
        if epoch < 100:
            G = 1000.0
        else:
            G = np.random.choice([600.0, 900.0, 1000.0])
        
        # 随机初始化占空比
        duty = np.random.uniform(0.3, 0.7)
        v_old, i_old, p_old = env.step(duty, G=G)
        
        # 初始化滑动窗口
        power_window.clear()
        power_window.append(p_old)
        
        log_probs = []
        rewards = []
        attention_weights = []
        
        epoch_power = 0
        epoch_reward = 0
        epoch_v = 0
        epoch_i = 0
        
        # 当前探索率
        epsilon = epsilon_start - (epsilon_start - epsilon_end) * (epoch / epochs)
        
        for step in range(steps_per_epoch):
            v_curr, i_curr, p_curr = env.step(duty, G=G)
            power_window.append(p_curr)
            
            # 使用滑动平均功率计算delta_p（平滑噪声）
            p_smooth_old = np.mean(list(power_window)[:-1]) if len(power_window) > 1 else p_old
            p_smooth_curr = np.mean(power_window)
            
            # === 终极奖励函数：冲刺480W ===
            power_ratio = p_curr / P_MPP_THEORY
            
            # 1. 功率接近度奖励（立方放大）
            if power_ratio > 0.92:  # 超过92%给予爆炸级奖励
                alpha = alpha_base * 2.0  # 双倍奖励
                r_power = alpha * (power_ratio ** 4)  # 四次方放大
            elif power_ratio > 0.85:
                alpha = alpha_base * 1.5
                r_power = alpha * (power_ratio ** 3)
            else:
                alpha = alpha_base
                r_power = alpha * power_ratio
            
            # 2. 功率增量奖励（使用平滑后的功率）
            delta_p = (p_smooth_curr - p_smooth_old) / P_MPP_THEORY
            if delta_p > 0:
                r_delta = delta_p * 8.0  # 增强正向激励
            else:
                r_delta = delta_p * 3.0  # 轻微负向惩罚
            
            # 3. 动态纹波惩罚（功率越高，惩罚越强）
            if p_curr > 470:  # 接近MPP，严格惩罚
                beta = beta_base * 3.0
                r_ripple = -beta * abs(p_curr - p_old) / 30.0
            elif p_curr > 420:
                beta = beta_base * 1.5
                r_ripple = -beta * abs(p_curr - p_old) / 40.0
            elif p_curr > 350:
                beta = beta_base
                r_ripple = -beta * abs(p_curr - p_old) / 50.0
            else:
                r_ripple = 0.0  # 低功率不惩罚，允许横冲直撞
            
            # 4. 电压引导奖励（推动V_pv向35V靠近）
            v_target = 35.0  # MPP电压目标
            v_error = abs(v_curr - v_target) / v_target
            if p_curr > 300:  # 只有高功率时才引导电压
                r_voltage = -0.5 * v_error  # 惩罚偏离35V
            else:
                r_voltage = 0.0
            
            reward = r_power + r_delta + r_ripple + r_voltage
            
            # 构建状态
            state = torch.FloatTensor([p_curr, p_curr-p_old, v_curr, v_curr-v_old]).to(device)
            state_norm = (state - X_mean) / (X_std + 1e-8)
            
            # 前向传播
            raw_output = model(state_norm.unsqueeze(0))
            delta_d = raw_output / LABEL_SCALE
            
            # 监控注意力
            with torch.no_grad():
                feat = model.feature_layer(state_norm.unsqueeze(0))
                attn = model.attention_gate(feat)
                attention_weights.append(attn.mean().item())
            
            log_probs.append(delta_d.squeeze())
            rewards.append(reward)
            
            # === 精细动作控制：ΔD限制在[-0.005, 0.005] ===
            if np.random.random() < epsilon:
                # 随机探索：小步微调
                dd_ai = np.random.uniform(-0.005, 0.005)
            else:
                # 利用：使用模型预测，但限制范围
                dd_ai = np.clip(delta_d.item(), -0.005, 0.005)
            
            # 扩大动作空间到 [0.05, 0.95]
            duty = np.clip(duty + dd_ai, 0.05, 0.95)
            
            # 更新历史
            v_old, i_old, p_old = v_curr, i_curr, p_curr
            epoch_power += p_curr
            epoch_reward += reward
            epoch_v += v_curr
            epoch_i += i_curr
        
        # 计算折扣回报
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns).to(device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # 策略梯度更新
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss -= log_prob * G
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 记录
        avg_power = epoch_power / steps_per_epoch
        avg_reward = epoch_reward / steps_per_epoch
        avg_v = epoch_v / steps_per_epoch
        avg_i = epoch_i / steps_per_epoch
        
        history['epoch'].append(epoch + 1)
        history['avg_power'].append(avg_power)
        history['avg_reward'].append(avg_reward)
        history['avg_v'].append(avg_v)
        history['avg_i'].append(avg_i)
        history['duty'].append(duty)
        
        # 检测停滞
        if avg_power > best_power:
            best_power = avg_power
            stagnant_epochs = 0
        else:
            stagnant_epochs += 1
        
        # 如果停滞超过20轮且功率<350W，强制重置
        if stagnant_epochs > 20 and avg_power < 350:
            print(f"\n⚠️ 检测到停滞，强制重置 Duty Cycle...")
            duty = np.random.uniform(0.2, 0.8)
            stagnant_epochs = 0
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}] | "
                  f"Power: {avg_power:6.2f}W | "
                  f"V_pv: {avg_v:5.2f}V | "
                  f"I_pv: {avg_i:5.2f}A | "
                  f"Duty: {duty:.3f} | "
                  f"Reward: {avg_reward:8.4f} | "
                  f"ε: {epsilon:.2f}")
        
        # 保存最佳模型
        if avg_power > 450:
            save_path = os.path.join(project_root, 'experiments', 'checkpoints', f'np_ran_rl_v4_power{avg_power:.0f}.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'X_mean': X_mean.cpu(),
                'X_std': X_std.cpu(),
                'epoch': epoch,
                'avg_power': avg_power,
                'label_scale': LABEL_SCALE
            }, save_path)
            print(f"\n🎉 突破 {avg_power:.0f}W! 模型已保存")
    
    # 保存最终模型
    save_path = os.path.join(project_root, 'experiments', 'checkpoints', 'np_ran_rl_v4_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'X_mean': X_mean.cpu(),
        'X_std': X_std.cpu(),
        'history': history,
        'label_scale': LABEL_SCALE
    }, save_path)
    
    print(f"\n✅ RL训练完成!")
    print(f"   最佳功率: {best_power:.2f}W")
    print(f"   最终模型: {save_path}")

if __name__ == "__main__":
    reinforce_train()
