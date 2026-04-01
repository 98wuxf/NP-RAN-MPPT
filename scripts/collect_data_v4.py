import pandas as pd
import numpy as np
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.simul.pv_env import PVBoostEnv

def collect_expert_data():
    """高质量专家数据采集 - 分阶段采样 + 稳态驻留 + 数据平衡"""
    env = PVBoostEnv()
    raw_data = []  # 原始数据缓冲区
    
    # 三种光照条件
    irradiance_conditions = [1000, 600, 900]
    target_samples = 350000
    samples_per_condition = target_samples // len(irradiance_conditions)
    
    print(f"🚀 开始采集专家数据 (高质量版)...")
    print(f"   目标样本数: {target_samples}")
    print(f"   每种光照条件: ~{samples_per_condition} 样本")
    print(f"   策略: 30%爬坡 + 70%稳态驻留 + 数据平衡")
    
    for G in irradiance_conditions:
        print(f"\n📊 采集 G={G}W/m² 数据...")
        
        # 获取该光照下的理论MPP
        V_mpp_theory, I_mpp_theory, P_mpp_theory = env.get_mpp_point(G)
        print(f"   理论MPP: V={V_mpp_theory:.2f}V, P={P_mpp_theory:.2f}W")
        
        # 分阶段采样参数
        phase1_ratio = 0.3  # 爬坡阶段
        phase2_ratio = 0.7  # 稳态驻留阶段
        
        num_episodes = 300
        samples_per_episode = samples_per_condition // num_episodes
        phase1_steps = int(samples_per_episode * phase1_ratio)
        phase2_steps = samples_per_episode - phase1_steps
        
        for episode in tqdm(range(num_episodes), desc=f"G={G}W/m²"):
            # 重置环境
            env.reset()
            
            # 策略二：起始点对齐 - 随机初始化在有效功率区
            duty = np.random.uniform(0.3, 0.7)
            
            # 先运行几步让系统稳定
            for _ in range(10):
                v, i, p = env.step(duty, G)
            
            v_old, i_old, p_old = v, i, p
            
            # ========== 阶段一：爬坡追踪 (30%) ==========
            for step in range(phase1_steps):
                v_curr, i_curr, p_curr = env.step(duty, G)
                
                # 标准InC算法
                dv = v_curr - v_old
                di = i_curr - i_old
                
                if abs(dv) < 1e-6:
                    delta_d = 0.0005 if di > 0 else -0.0005
                else:
                    inc = di / dv + i_curr / v_curr
                    if abs(inc) < 0.01:
                        delta_d = 0
                    else:
                        delta_d = 0.001 if inc > 0 else -0.001
                
                raw_data.append([
                    p_curr, p_curr - p_old, v_curr, v_curr - v_old, delta_d, G,
                    P_mpp_theory, 'tracking'  # 标记为追踪阶段
                ])
                
                duty = np.clip(duty + delta_d, 0.1, 0.9)
                v_old, i_old, p_old = v_curr, i_curr, p_curr
            
            # ========== 阶段二：稳态驻留 (70%) ==========
            for step in range(phase2_steps):
                v_curr, i_curr, p_curr = env.step(duty, G)
                
                # 微小扰动让系统在MPP附近徘徊
                dv = v_curr - v_old
                di = i_curr - i_old
                
                if abs(dv) < 1e-6:
                    # 在稳态时添加微小扰动
                    if np.random.random() < 0.1:  # 10%概率扰动
                        delta_d = np.random.choice([-0.0002, 0.0002])
                    else:
                        delta_d = 0
                else:
                    inc = di / dv + i_curr / v_curr
                    if abs(inc) < 0.005:  # 非常接近MPP
                        delta_d = 0
                    elif abs(inc) < 0.02:
                        delta_d = 0.0001 if inc > 0 else -0.0001
                    else:
                        delta_d = 0.0005 if inc > 0 else -0.0005
                
                raw_data.append([
                    p_curr, p_curr - p_old, v_curr, v_curr - v_old, delta_d, G,
                    P_mpp_theory, 'steady'  # 标记为稳态阶段
                ])
                
                duty = np.clip(duty + delta_d, 0.1, 0.9)
                v_old, i_old, p_old = v_curr, i_curr, p_curr
    
    print(f"\n📊 原始数据收集完成: {len(raw_data)} 样本")
    
    # ========== 策略三：数据平衡 (Oversampling) ==========
    print("\n🔧 进行数据平衡筛选...")
    
    balanced_data = []
    for row in raw_data:
        # row格式: [P, dP, V, dV, target_dd, G, P_mpp_theory, phase]
        p_curr = row[0]
        P_mpp_theory = row[6]
        
        # 高功率样本 (P > 0.9 * P_mpp): 保留
        if p_curr > 0.9 * P_mpp_theory:
            balanced_data.append(row[:6])  # 只保留前6列: P, dP, V, dV, target_dd, G
        
        # 中等功率样本 (0.5 * P_mpp <= P <= 0.9 * P_mpp): 保留
        elif p_curr >= 0.5 * P_mpp_theory:
            balanced_data.append(row[:6])
        
        # 低功率样本 (P < 0.5 * P_mpp): 50%概率丢弃
        else:
            if np.random.random() < 0.5:
                balanced_data.append(row[:6])
    
    print(f"   筛选后样本数: {len(balanced_data)}")
    
    # 如果样本不足，补充高功率区域数据
    if len(balanced_data) < target_samples:
        print(f"   样本不足，补充高功率区域数据...")
        # 从原始数据中筛选高功率样本补充
        high_power_samples = [row[:6] for row in raw_data if row[0] > 0.8 * row[6]]
        
        while len(balanced_data) < target_samples and high_power_samples:
            idx = np.random.randint(0, len(high_power_samples))
            balanced_data.append(high_power_samples[idx])
    
    # 最终随机打乱
    np.random.shuffle(balanced_data)
    balanced_data = balanced_data[:target_samples]  # 确保正好350k
    
    # 保存数据
    df = pd.DataFrame(balanced_data, columns=['P', 'dP', 'V', 'dV', 'target_dd', 'G'])
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    data_dir = os.path.join(project_root, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    output_path = os.path.join(data_dir, 'expert_mppt_data_v4.csv')
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ 数据采集完成!")
    print(f"   总样本数: {len(df)}")
    print(f"   保存路径: {output_path}")
    
    # ========== 数据质量验证 ==========
    print(f"\n📈 数据质量报告:")
    
    for G in irradiance_conditions:
        df_g = df[df['G'] == G]
        if len(df_g) > 0:
            print(f"\n   G={G}W/m²:")
            print(f"     样本数: {len(df_g)}")
            print(f"     功率 P: 均值={df_g['P'].mean():.2f}W, 最大值={df_g['P'].max():.2f}W")
            print(f"     电压 V: 均值={df_g['V'].mean():.2f}V, 标准差={df_g['V'].std():.2f}V")
            
            # MPP附近样本统计
            V_mpp, _, P_mpp = env.get_mpp_point(G)
            near_mpp = df_g[(df_g['V'] >= V_mpp - 1.5) & (df_g['V'] <= V_mpp + 1.5)]
            high_power = df_g[df_g['P'] >= 0.9 * P_mpp]
            print(f"     MPP附近 (V={V_mpp:.1f}V±1.5V): {len(near_mpp)} ({len(near_mpp)/len(df_g)*100:.1f}%)")
            print(f"     高功率 (P≥0.9P_mpp): {len(high_power)} ({len(high_power)/len(df_g)*100:.1f}%)")
    
    # 总体统计
    print(f"\n   📊 总体统计:")
    near_mpp_total = df[(df['V'] >= 34.0) & (df['V'] <= 37.0)]
    print(f"     MPP附近 (34V~37V): {len(near_mpp_total)} ({len(near_mpp_total)/len(df)*100:.1f}%) ⭐")
    
    steady_state = df[abs(df['target_dd']) < 0.0001]
    print(f"     稳态样本 (Δd≈0): {len(steady_state)} ({len(steady_state)/len(df)*100:.1f}%)")
    
    # 验证V≈35.5V时的动作分布
    v_at_mpp = df[(df['V'] >= 35.0) & (df['V'] <= 36.0)]
    if len(v_at_mpp) > 0:
        print(f"\n🔍 V≈35.5V时的动作分布:")
        action_dist = v_at_mpp['target_dd'].value_counts().sort_index()
        for action, count in action_dist.head(5).items():
            print(f"       Δd={action:+.4f}: {count} 次")
    
    return output_path

if __name__ == "__main__":
    collect_expert_data()
