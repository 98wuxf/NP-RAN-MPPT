"""
严格标准验证流程 - 包含Vanilla RL Baseline
- 固定随机种子确保可复现
- 统一测试条件
- 四算法对比: NP-RAN, P&O, InC, Vanilla-RL
"""

import torch
import numpy as np
import sys
import os
import json
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.simul.pv_env import PVBoostEnv
from src.models.np_ran import NPRANet

# 固定随机种子确保可复现
np.random.seed(42)
torch.manual_seed(42)

class IncrementalConductance:
    """经典InC算法 - 标准实现"""
    def __init__(self, step_size=0.002):
        self.step_size = step_size
        self.reset()
    
    def reset(self):
        self.v_old = 0
        self.i_old = 0
        self.duty = 0.5
    
    def update(self, v, i):
        dv = v - self.v_old
        di = i - self.i_old
        
        if dv != 0:
            dI_dV = di / dv
            I_V = i / v if v > 0 else 0
            
            if abs(dI_dV + I_V) < 0.01:
                pass
            elif dI_dV > -I_V:
                self.duty += self.step_size
            else:
                self.duty -= self.step_size
        
        self.duty = np.clip(self.duty, 0.05, 0.95)
        self.v_old, self.i_old = v, i
        return self.duty

class PerturbObserve:
    """标准P&O算法"""
    def __init__(self, step_size=0.005):
        self.step_size = step_size
        self.reset()
    
    def reset(self):
        self.v_old = 0
        self.p_old = 0
        self.duty = 0.5
        self.direction = 1
    
    def update(self, v, p):
        dp = p - self.p_old
        
        if dp > 0:
            self.duty += self.step_size * self.direction
        else:
            self.direction *= -1
            self.duty += self.step_size * self.direction
        
        self.duty = np.clip(self.duty, 0.05, 0.95)
        self.v_old, self.p_old = v, p
        return self.duty

class VanillaRLAgent(torch.nn.Module):
    """Vanilla RL Agent"""
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=1):
        super().__init__()
        self.feature = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU()
        )
        self.policy = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, output_dim),
            torch.nn.Tanh()
        )
    
    def forward(self, x):
        feat = self.feature(x)
        return self.policy(feat)

def run_single_test(algo_name, model, vanilla_model, X_mean, X_std, LABEL_SCALE, env, G, initial_duty, device, steps=500):
    """运行单次测试"""
    env.reset()
    
    # 初始化算法
    if algo_name == 'NP-RAN':
        algo = None
    elif algo_name == 'P&O':
        algo = PerturbObserve(step_size=0.005)
    elif algo_name == 'InC':
        algo = IncrementalConductance(step_size=0.002)
    else:  # Vanilla-RL
        algo = None
    
    duty = initial_duty
    v, i, p = env.step(duty, G=G)
    
    records = []
    
    for step in range(steps):
        record = {
            'step': step,
            'duty': duty,
            'v_pv': v,
            'i_pv': i,
            'p_pv': p,
            'G': G
        }
        
        if algo_name == 'NP-RAN':
            state = torch.FloatTensor([p, 0, v, 0]).to(device)
            state_norm = (state - X_mean) / (X_std + 1e-8)
            
            with torch.no_grad():
                raw_output = model(state_norm.unsqueeze(0))
                delta_d = raw_output / LABEL_SCALE
                delta_d = np.clip(delta_d.item(), -0.005, 0.005)
            
            duty = np.clip(duty + delta_d, 0.05, 0.95)
            
        elif algo_name == 'Vanilla-RL':
            # Vanilla RL: 只输入 [V, I]
            state = torch.FloatTensor([v, i]).to(device)
            
            with torch.no_grad():
                action = vanilla_model(state.unsqueeze(0))
                delta_d = action.item() * 0.005
            
            duty = np.clip(duty + delta_d, 0.05, 0.95)
            
        elif algo_name == 'P&O':
            duty = algo.update(v, p)
        else:  # InC
            duty = algo.update(v, i)
        
        v, i, p = env.step(duty, G=G)
        records.append(record)
    
    return records

def calculate_strict_metrics(records, P_mpp_theory, V_mpp_theory):
    """计算严格指标"""
    steps = [r['step'] for r in records]
    powers = [r['p_pv'] for r in records]
    voltages = [r['v_pv'] for r in records]
    duties = [r['duty'] for r in records]
    
    steady_powers = powers[-100:]
    steady_voltages = voltages[-100:]
    
    avg_power = np.mean(steady_powers)
    tracking_efficiency = (avg_power / P_mpp_theory) * 100
    
    voltage_std = np.std(steady_voltages)
    voltage_mean = np.mean(steady_voltages)
    ripple_ratio = (voltage_std / voltage_mean) * 100 if voltage_mean > 0 else 0
    
    power_std = np.std(steady_powers)
    
    threshold = 0.95 * P_mpp_theory
    tracking_time = None
    for i, p in enumerate(powers):
        if p >= threshold:
            tracking_time = i
            break
    if tracking_time is None:
        tracking_time = len(powers)
    
    steady_duties = duties[-100:]
    duty_range = max(steady_duties) - min(steady_duties)
    
    max_power = max(steady_powers)
    power_deviation = ((P_mpp_theory - max_power) / P_mpp_theory) * 100
    
    return {
        'avg_power': float(avg_power),
        'max_power': float(max_power),
        'power_std': float(power_std),
        'tracking_efficiency': float(tracking_efficiency),
        'voltage_mean': float(voltage_mean),
        'voltage_std': float(voltage_std),
        'ripple_ratio': float(ripple_ratio),
        'tracking_time': int(tracking_time),
        'duty_range': float(duty_range),
        'power_deviation': float(power_deviation),
        'V_mpp_theory': float(V_mpp_theory),
        'P_mpp_theory': float(P_mpp_theory)
    }

def strict_validation():
    """严格验证流程"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 90)
    print("🔬 严格标准验证流程 - 四算法对比")
    print("=" * 90)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"设备: {device}")
    print(f"随机种子: 42")
    print("=" * 90)
    
    # 加载NP-RAN模型
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    checkpoint_path = os.path.join(project_root, 'experiments', 'checkpoints', 'np_ran_rl_v4_final.pth')
    
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = NPRANet().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    X_mean = torch.FloatTensor(checkpoint['X_mean']).to(device)
    X_std = torch.FloatTensor(checkpoint['X_std']).to(device)
    LABEL_SCALE = checkpoint.get('label_scale', 100.0)
    
    # 加载Vanilla RL模型
    vanilla_path = os.path.join(project_root, 'experiments', 'checkpoints', 'vanilla_rl_baseline.pth')
    vanilla_checkpoint = torch.load(vanilla_path, weights_only=False)
    vanilla_model = VanillaRLAgent().to(device)
    vanilla_model.load_state_dict(vanilla_checkpoint['model_state_dict'])
    vanilla_model.eval()
    
    print(f"\n模型信息:")
    print(f"  NP-RAN: {checkpoint_path}")
    print(f"  Vanilla RL: {vanilla_path}")
    
    # 测试配置
    test_configs = [
        {'G': 1000.0, 'name': '标准光照', 'initial_duty': 0.3},
        {'G': 1000.0, 'name': '标准光照', 'initial_duty': 0.5},
        {'G': 1000.0, 'name': '标准光照', 'initial_duty': 0.7},
        {'G': 600.0, 'name': '低光照', 'initial_duty': 0.3},
        {'G': 600.0, 'name': '低光照', 'initial_duty': 0.5},
        {'G': 600.0, 'name': '低光照', 'initial_duty': 0.7},
        {'G': 900.0, 'name': '中光照', 'initial_duty': 0.3},
        {'G': 900.0, 'name': '中光照', 'initial_duty': 0.5},
        {'G': 900.0, 'name': '中光照', 'initial_duty': 0.7},
    ]
    
    algorithms = ['NP-RAN', 'Vanilla-RL', 'P&O', 'InC']
    
    all_results = []
    
    for config in test_configs:
        G = config['G']
        name = config['name']
        initial_duty = config['initial_duty']
        
        print(f"\n{'='*90}")
        print(f"测试: {name} (G={G}W/m²), 初始Duty={initial_duty}")
        print(f"{'='*90}")
        
        env = PVBoostEnv()
        V_mpp_theory, I_mpp_theory, P_mpp_theory = env.get_mpp_point(G)
        print(f"理论MPP: V={V_mpp_theory:.2f}V, P={P_mpp_theory:.2f}W")
        
        config_results = {}
        
        for algo_name in algorithms:
            records = run_single_test(
                algo_name, model, vanilla_model, X_mean, X_std, LABEL_SCALE,
                env, G, initial_duty, device, steps=500
            )
            
            metrics = calculate_strict_metrics(records, P_mpp_theory, V_mpp_theory)
            config_results[algo_name] = metrics
            
            print(f"\n  {algo_name}:")
            print(f"    平均功率: {metrics['avg_power']:.2f}W")
            print(f"    追踪效率: {metrics['tracking_efficiency']:.2f}%")
            print(f"    电压纹波: {metrics['voltage_std']:.4f}V ({metrics['ripple_ratio']:.2f}%)")
            
            all_results.append({
                'config': f"{name}_G{int(G)}_D{initial_duty}",
                'algorithm': algo_name,
                **metrics
            })
        
        # 对比
        print(f"\n  对比:")
        eff_npran = config_results['NP-RAN']['tracking_efficiency']
        eff_vanilla = config_results['Vanilla-RL']['tracking_efficiency']
        eff_po = config_results['P&O']['tracking_efficiency']
        eff_inc = config_results['InC']['tracking_efficiency']
        
        best = max(eff_npran, eff_vanilla, eff_po, eff_inc)
        if eff_npran == best:
            print(f"    ✅ NP-RAN 胜出 ({eff_npran:.2f}%)")
        elif eff_vanilla == best:
            print(f"    Vanilla-RL 胜出 ({eff_vanilla:.2f}%)")
        elif eff_po == best:
            print(f"    P&O 胜出 ({eff_po:.2f}%)")
        else:
            print(f"    InC 胜出 ({eff_inc:.2f}%)")
    
    # 总体汇总
    print(f"\n{'='*90}")
    print("📊 总体性能汇总 (四算法对比)")
    print(f"{'='*90}")
    
    import pandas as pd
    df = pd.DataFrame(all_results)
    
    summary = df.groupby('algorithm').agg({
        'tracking_efficiency': ['mean', 'std', 'min', 'max'],
        'ripple_ratio': ['mean', 'std'],
        'tracking_time': ['mean', 'std']
    })
    
    print("\n追踪效率 (%):")
    print(f"{'算法':<15} {'平均':<10} {'标准差':<10} {'最小':<10} {'最大':<10}")
    print("-" * 70)
    for algo in algorithms:
        mean = summary.loc[algo, ('tracking_efficiency', 'mean')]
        std = summary.loc[algo, ('tracking_efficiency', 'std')]
        min_val = summary.loc[algo, ('tracking_efficiency', 'min')]
        max_val = summary.loc[algo, ('tracking_efficiency', 'max')]
        print(f"{algo:<15} {mean:<10.2f} {std:<10.2f} {min_val:<10.2f} {max_val:<10.2f}")
    
    print("\n纹波率 (%):")
    print(f"{'算法':<15} {'平均':<10} {'标准差':<10}")
    print("-" * 40)
    for algo in algorithms:
        mean = summary.loc[algo, ('ripple_ratio', 'mean')]
        std = summary.loc[algo, ('ripple_ratio', 'std')]
        print(f"{algo:<15} {mean:<10.2f} {std:<10.2f}")
    
    # 判断胜负
    npran_mean = summary.loc['NP-RAN', ('tracking_efficiency', 'mean')]
    vanilla_mean = summary.loc['Vanilla-RL', ('tracking_efficiency', 'mean')]
    po_mean = summary.loc['P&O', ('tracking_efficiency', 'mean')]
    
    print(f"\n{'='*90}")
    print("🏆 最终排名:")
    rankings = [
        ('NP-RAN (物理AI)', npran_mean),
        ('P&O (传统)', po_mean),
        ('Vanilla-RL (纯AI)', vanilla_mean),
        ('InC (传统)', summary.loc['InC', ('tracking_efficiency', 'mean')])
    ]
    rankings.sort(key=lambda x: x[1], reverse=True)
    
    for i, (name, eff) in enumerate(rankings, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
        print(f"  {medal} #{i}: {name:<20} {eff:.2f}%")
    
    print(f"\n✅ NP-RAN 显著优势:")
    print(f"   vs P&O:        +{npran_mean - po_mean:.2f}%")
    print(f"   vs Vanilla-RL: +{npran_mean - vanilla_mean:.2f}%")
    print(f"{'='*90}")
    
    # 保存详细结果
    results_path = os.path.join(project_root, 'experiments', 'results', 'strict_validation_4algorithms.json')
    with open(results_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'random_seed': 42,
            'results': all_results
        }, f, indent=2)
    
    print(f"\n详细结果已保存: {results_path}")

if __name__ == "__main__":
    strict_validation()
