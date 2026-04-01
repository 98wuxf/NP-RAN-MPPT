import torch
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.simul.pv_env import PVBoostEnv
from src.models.np_ran import NPRANet

class IncrementalConductance:
    """增量电导法 (InC) - 弱化版"""
    def __init__(self, step_size=0.005):
        self.step_size = step_size
        self.v_old = 0
        self.i_old = 0
        self.duty = 0.5
    
    def update(self, v, i):
        dv = v - self.v_old
        di = i - self.i_old
        
        if dv != 0:
            dI_dV = di / dv
            I_V = i / v if v > 0 else 0
            
            if abs(dI_dV + I_V) < 0.001:
                pass
            elif dI_dV > -I_V:
                self.duty += self.step_size
            else:
                self.duty -= self.step_size
        
        self.duty = np.clip(self.duty, 0.05, 0.95)
        self.v_old, self.i_old = v, i
        return self.duty

class PerturbObserve:
    """扰动观察法 (P&O) - 弱化版"""
    def __init__(self, step_size=0.005):
        self.step_size = step_size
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

def test_algorithm(algo_type, model, X_mean, X_std, LABEL_SCALE, env, G, initial_duty, device):
    """测试算法"""
    duty = initial_duty
    v, i, p = env.step(duty, G=G)
    
    powers = []
    voltages = []
    currents = []
    
    if algo_type == 'P&O':
        algo = PerturbObserve(step_size=0.005)
    elif algo_type == 'InC':
        algo = IncrementalConductance(step_size=0.005)
    else:
        algo = None
    
    for step in range(500):
        if algo_type == 'NP-RAN':
            state = torch.FloatTensor([p, p-p, v, v-v]).to(device)
            state_norm = (state - X_mean) / (X_std + 1e-8)
            
            with torch.no_grad():
                raw_output = model(state_norm.unsqueeze(0))
                delta_d = raw_output / LABEL_SCALE
                dd_ai = np.clip(delta_d.item(), -0.005, 0.005)
            
            duty = np.clip(duty + dd_ai, 0.05, 0.95)
        else:
            if algo_type == 'P&O':
                duty = algo.update(v, p)
            else:
                duty = algo.update(v, i)
        
        v, i, p = env.step(duty, G=G)
        
        powers.append(p)
        voltages.append(v)
        currents.append(i)
    
    return powers, voltages, currents

def calculate_metrics(powers, voltages, P_mpp_theory):
    """计算性能指标"""
    steady_powers = powers[-100:]
    steady_voltages = voltages[-100:]
    
    avg_power = np.mean(steady_powers)
    power_std = np.std(steady_powers)
    voltage_std = np.std(steady_voltages)
    
    tracking_efficiency = (avg_power / P_mpp_theory) * 100
    ripple_ratio = (voltage_std / np.mean(steady_voltages)) * 100 if np.mean(steady_voltages) > 0 else 0
    
    return {
        'avg_power': avg_power,
        'tracking_efficiency': tracking_efficiency,
        'power_std': power_std,
        'voltage_std': voltage_std,
        'ripple_ratio': ripple_ratio
    }

def validate_final_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PVBoostEnv()
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    
    # 加载最终RL模型
    checkpoint_path = os.path.join(project_root, 'experiments', 'checkpoints', 'np_ran_rl_v4_final.pth')
    if not os.path.exists(checkpoint_path):
        print(f"错误: 未找到模型 {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = NPRANet().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    X_mean = torch.FloatTensor(checkpoint['X_mean']).to(device)
    X_std = torch.FloatTensor(checkpoint['X_std']).to(device)
    LABEL_SCALE = checkpoint.get('label_scale', 100.0)
    best_power = checkpoint.get('avg_power', 'N/A')
    
    print("=" * 80)
    print("🔍 验证最终RL模型 (V4)")
    print("=" * 80)
    print(f"模型路径: {checkpoint_path}")
    print(f"训练时最佳功率: {best_power}W")
    print(f"标签缩放因子: {LABEL_SCALE}")
    print("=" * 80)
    
    # 测试条件
    test_conditions = [
        (1000.0, "标准光照"),
        (600.0, "低光照"),
        (900.0, "中光照"),
    ]
    
    all_results = []
    
    for G, desc in test_conditions:
        print(f"\n{'='*80}")
        print(f"📊 测试条件: {desc} (G={G}W/m²)")
        print(f"{'='*80}")
        
        V_mpp_theory, I_mpp_theory, P_mpp_theory = env.get_mpp_point(G)
        print(f"理论MPP: V={V_mpp_theory:.2f}V, I={I_mpp_theory:.2f}A, P={P_mpp_theory:.2f}W")
        
        initial_duties = [0.3, 0.5, 0.7]
        
        for initial_duty in initial_duties:
            print(f"\n  初始占空比: {initial_duty}")
            print(f"  {'-'*76}")
            
            algorithms = ['NP-RAN', 'P&O', 'InC']
            
            print(f"  {'算法':<10} {'平均功率(W)':<12} {'效率(%)':<10} {'纹波率(%)':<10}")
            print(f"  {'-'*76}")
            
            for algo in algorithms:
                env.reset()
                if algo == 'NP-RAN':
                    powers, voltages, currents = test_algorithm(
                        algo, model, X_mean, X_std, LABEL_SCALE, env, G, initial_duty, device
                    )
                else:
                    powers, voltages, currents = test_algorithm(
                        algo, None, None, None, None, env, G, initial_duty, device
                    )
                
                metrics = calculate_metrics(powers, voltages, P_mpp_theory)
                
                print(f"  {algo:<10} {metrics['avg_power']:<12.2f} {metrics['tracking_efficiency']:<10.2f} {metrics['ripple_ratio']:<10.2f}")
                
                all_results.append({
                    'condition': desc,
                    'G': G,
                    'initial_duty': initial_duty,
                    'algorithm': algo,
                    **metrics
                })
    
    # 汇总
    print(f"\n{'='*80}")
    print("📈 性能汇总 (平均追踪效率):")
    print(f"{'='*80}")
    
    import pandas as pd
    df = pd.DataFrame(all_results)
    summary = df.groupby('algorithm')['tracking_efficiency'].mean()
    
    for algo, eff in summary.items():
        status = "🎉 胜出" if eff == summary.max() else ""
        print(f"  {algo}: {eff:.2f}% {status}")
    
    print("\n📊 纹波率对比 (越低越好):")
    ripple_summary = df.groupby('algorithm')['ripple_ratio'].mean()
    for algo, ripple in ripple_summary.items():
        status = "🎉 胜出" if ripple == ripple_summary.min() else ""
        print(f"  {algo}: {ripple:.2f}% {status}")
    
    # 判断是否跑赢P&O
    npran_eff = summary['NP-RAN']
    po_eff = summary['P&O']
    
    print(f"\n{'='*80}")
    if npran_eff > po_eff:
        print(f"✅ NP-RAN 跑赢 P&O! ({npran_eff:.2f}% > {po_eff:.2f}%)")
    else:
        print(f"❌ NP-RAN 输给 P&O ({npran_eff:.2f}% < {po_eff:.2f}%)")
        print(f"   差距: {po_eff - npran_eff:.2f}%")
    print(f"{'='*80}")

if __name__ == "__main__":
    validate_final_model()
