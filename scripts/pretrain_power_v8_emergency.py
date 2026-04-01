import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.models.np_ran import NPRANet

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    data_path = os.path.join(project_root, 'data', 'expert_mppt_data_v5.csv')
    if not os.path.exists(data_path):
        print("错误：未找到专家数据文件，请先运行 resample_data_v5.py")
        return

    print(f"加载数据: {data_path}")
    df = pd.read_csv(data_path)
    X = df[['P', 'dP', 'V', 'dV']].values
    y = df[['target_dd']].values
    
    # 添加功率信息用于功率引导损失
    P_values = X[:, 0]  # 第一列是功率
    P_max = 500.0  # 理论最大功率

    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"输入特征范围: P=[{X[:,0].min():.2f}, {X[:,0].max():.2f}], V=[{X[:,2].min():.2f}, {X[:,2].max():.2f}]")
    print(f"目标范围 (原始): [{y.min():.4f}, {y.max():.4f}]")
    
    # 标签放大 - 但限制在合理范围
    LABEL_SCALE = 100.0  # 改为100倍，避免数值过大
    y_scaled = y * LABEL_SCALE
    print(f"目标范围 (放大{LABEL_SCALE}倍后): [{y_scaled.min():.2f}, {y_scaled.max():.2f}]")
    
    # 简化数据增强
    print("\n🔧 数据增强...")
    noise_factor = 0.01  # 1%噪声
    X_noise = X + np.random.normal(0, X.std(axis=0) * noise_factor, X.shape)
    X = np.vstack([X, X_noise])
    y_scaled = np.vstack([y_scaled, y_scaled])
    P_values = np.concatenate([P_values, P_values[:len(X_noise)]])
    print(f"   增强后数据量: {len(X)}")

    # 标准归一化 - 不使用clip，保持数据分布
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X = (X - X_mean) / (X_std + 1e-8)
    print(f"归一化后X范围: [{X.min():.2f}, {X.max():.2f}]")

    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y_scaled).to(device)
    P_tensor = torch.FloatTensor(P_values).to(device)
    
    dataset = TensorDataset(X_tensor, y_tensor, P_tensor)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)  # 减小batch size

    model = NPRANet().to(device)
    
    # 急救：只用MSE，先让模型跑起来
    mse_criterion = nn.MSELoss()
    
    # 提高学习率
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 学习率调度器 - 如果停滞就降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    epochs = 100
    print(f"\n🚀 开始预训练 (急救版V8)...")
    print(f"Epochs: {epochs}, Batch size: 512, LR: 1e-3")
    print(f"标签放大: {LABEL_SCALE}x")
    print(f"策略: 先只用MSE让模型跑起来，后期再加入功率引导")
    
    best_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    # 分阶段训练
    for epoch in range(epochs):
        model.train()
        total_mse = 0
        total_power_loss = 0
        
        # 动态lambda：前20轮只用MSE，后期逐渐加入功率引导
        if epoch < 20:
            lambda_power = 0.0
        elif epoch < 40:
            lambda_power = 0.5
        else:
            lambda_power = 1.0
        
        for batch_X, batch_y, batch_P in loader:
            optimizer.zero_grad()
            
            outputs = model(batch_X)
            
            # MSE Loss - 确保维度匹配
            mse_loss = mse_criterion(outputs.view(-1), batch_y.view(-1))
            
            # Power Loss - 简化版本
            if lambda_power > 0:
                power_error = (P_max - batch_P) / P_max
                p_loss = torch.mean(power_error ** 2)  # MSE形式
            else:
                p_loss = torch.tensor(0.0).to(device)
            
            loss = mse_loss + lambda_power * p_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_mse += mse_loss.item()
            total_power_loss += p_loss.item()
        
        avg_mse = total_mse / len(loader)
        avg_power_loss = total_power_loss / len(loader)
        avg_loss = avg_mse + lambda_power * avg_power_loss
        
        # 学习率调度
        scheduler.step(avg_loss)
        
        if (epoch + 1) % 5 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1:3d}/{epochs}] | MSE: {avg_mse:.6f} | Power: {avg_power_loss:.6f} | LR: {current_lr:.6f} | λ={lambda_power}")
        
        # 检查是否收敛
        if avg_mse < best_loss:
            best_loss = avg_mse
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience and avg_mse < 0.1:
            print(f"Early stopping at epoch {epoch+1}, MSE: {avg_mse:.8f}")
            break
        
        # 如果MSE一直不动，可能是模型问题
        if epoch == 30 and avg_mse > 0.5:
            print(f"⚠️ 警告: 30轮后MSE仍高达{avg_mse:.4f}，模型可能未学习")

    # 保存模型
    save_dir = os.path.join(project_root, 'experiments', 'checkpoints')
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'X_mean': X_mean,
        'X_std': X_std,
        'final_mse': avg_mse,
        'label_scale': LABEL_SCALE
    }
    
    save_path = os.path.join(save_dir, 'np_ran_pretrain_v8_emergency.pth')
    torch.save(checkpoint, save_path)
    
    print(f"\n✅ 预训练完成 (急救版V8)!")
    print(f"   最终 MSE: {avg_mse:.8f}")
    print(f"   标签缩放因子: {LABEL_SCALE}")
    print(f"   模型已保存: {save_path}")
    
    # 验证
    print(f"\n🔍 验证模型:")
    model.eval()
    with torch.no_grad():
        test_cases = [
            ([100, 50, 20, 5], "低功率->大步追踪"),
            ([200, 30, 28, 3], "中功率->中步追踪"),
            ([400, 10, 34, 1], "近MPP->小步微调"),
            ([480, 0, 35.5, 0], "MPP->稳态"),
        ]
        
        print("   测试场景                |  预测 Δd    |  评价")
        print("   " + "-" * 60)
        
        for state, desc in test_cases:
            state_norm = (np.array(state) - X_mean) / (X_std + 1e-8)
            state_tensor = torch.FloatTensor(state_norm).unsqueeze(0).to(device)
            output_scaled = model(state_tensor).cpu().item()
            output = output_scaled / LABEL_SCALE
            
            if "低功率" in desc and abs(output) > 0.0005:
                status = "✅ 大步追踪"
            elif "近MPP" in desc and abs(output) < 0.001:
                status = "✅ 精准微调"
            elif "MPP" in desc and abs(output) < 0.0001:
                status = "✅ 稳态保持"
            else:
                status = f"⚠️  {output:.6f}"
            
            print(f"   {desc:20s} |  {output:10.6f}  |  {status}")

if __name__ == "__main__":
    train()
