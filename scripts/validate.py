"""
NP-RAN Validation Script
========================
Reproduce Table I results from the paper:
"NP-RAN: Neural Physics-guided Reactive Attention Network for MPPT"

This script runs strict validation comparing 4 algorithms:
- NP-RAN (Proposed)
- Vanilla-RL (Ablation)
- P&O (Baseline)
- InC (Classic)

Usage:
    python scripts/validate.py --checkpoint experiments/checkpoints/np_ran_rl_v4_final.pth

Output:
    - experiments/results/validation_results.json
    - Console table with tracking efficiency, ripple ratio, etc.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from env.pv_env import PVBoostEnv
from models.np_ran import NPRANet, VanillaRL


def evaluate_npran(env, checkpoint_path, max_steps=500, G=1000, initial_duty=0.5):
    """Evaluate NP-RAN model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # Determine model type based on state dict keys
    if 'output.weight' in state_dict:
        # BC-trained model (NPRANet)
        model = NPRANet(state_dim=4, action_dim=1).to(device)
        is_bc_model = True
    else:
        # RL-trained model (NP_RAN with mean_head)
        from models.np_ran import NP_RAN
        model = NP_RAN(state_dim=4, action_dim=1).to(device)
        is_bc_model = False
    
    model.load_state_dict(state_dict)
    model.eval()
    
    # Reset environment
    env.reset(G=G, initial_duty=initial_duty)
    
    powers = []
    voltages = []
    duties = []
    
    p_old, v_old = 0.0, 0.0
    
    with torch.no_grad():
        for step in range(max_steps):
            p, v = env.P_pv, env.V_pv
            
            # Physics-aware state: [P, dP, V, dV]
            state = np.array([p, p - p_old, v, v - v_old], dtype=np.float32)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            # Get action
            if is_bc_model:
                delta_d = model(state_tensor).cpu().numpy()[0, 0]
            else:
                mean, _ = model(state_tensor)
                delta_d = mean.cpu().numpy()[0, 0]
            
            # Update environment
            env.step(delta_d)
            
            powers.append(p)
            voltages.append(v)
            duties.append(env.duty_cycle)
            
            p_old, v_old = p, v
    
    return {
        'powers': np.array(powers),
        'voltages': np.array(voltages),
        'duties': np.array(duties),
        'max_power': env.P_mpp,
        'V_mpp': env.V_mpp
    }


def evaluate_vanilla_rl(env, checkpoint_path, max_steps=500, G=1000, initial_duty=0.5):
    """Evaluate Vanilla RL baseline (without physics features)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VanillaRL(state_dim=2, action_dim=1).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    env.reset(G=G, initial_duty=initial_duty)
    
    powers = []
    voltages = []
    
    with torch.no_grad():
        for step in range(max_steps):
            p, v = env.P_pv, env.V_pv
            
            # Simple state: [V, I] - no physics features
            # Note: VanillaRL uses [V, I] instead of [P, V]
            i = p / v if v > 0 else 0
            state = np.array([v, i], dtype=np.float32)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            action = model(state_tensor)
            delta_d = action.cpu().numpy()[0, 0] * 0.01  # Scale Tanh output
            
            env.step(delta_d)
            
            powers.append(p)
            voltages.append(v)
    
    return {
        'powers': np.array(powers),
        'voltages': np.array(voltages),
        'max_power': env.P_mpp
    }


def evaluate_po(env, max_steps=500, G=1000, initial_duty=0.5, delta_d=0.005):
    """Evaluate Perturb and Observe (P&O) algorithm."""
    env.reset(G=G, initial_duty=initial_duty)
    
    powers = []
    voltages = []
    
    p_old = env.P_pv
    
    for step in range(max_steps):
        p = env.P_pv
        
        # P&O logic
        if step > 0:
            dp = p - p_old
            if dp > 0:
                env.duty_cycle += delta_d
            else:
                env.duty_cycle -= delta_d
            
            env.duty_cycle = np.clip(env.duty_cycle, 0.05, 0.95)
            env._update_pv_voltage()
        
        powers.append(env.P_pv)
        voltages.append(env.V_pv)
        p_old = p
    
    return {
        'powers': np.array(powers),
        'voltages': np.array(voltages),
        'max_power': env.P_mpp
    }


def evaluate_inc(env, max_steps=500, G=1000, initial_duty=0.5, delta_d=0.002):
    """Evaluate Incremental Conductance (InC) algorithm."""
    env.reset(G=G, initial_duty=initial_duty)
    
    powers = []
    voltages = []
    
    p_old, v_old = env.P_pv, env.V_pv
    
    for step in range(max_steps):
        p, v = env.P_pv, env.V_pv
        
        if step > 0:
            dp = p - p_old
            dv = v - v_old
            
            if abs(dv) > 1e-6:
                inc = dp / dv
                if inc > -p / v:
                    env.duty_cycle -= delta_d
                elif inc < -p / v:
                    env.duty_cycle += delta_d
            
            env.duty_cycle = np.clip(env.duty_cycle, 0.05, 0.95)
            env._update_pv_voltage()
        
        powers.append(p)
        voltages.append(v)
        p_old, v_old = p, v
    
    return {
        'powers': np.array(powers),
        'voltages': np.array(voltages),
        'max_power': env.P_mpp
    }


def calculate_metrics(results):
    """Calculate tracking efficiency, ripple ratio, etc."""
    powers = results['powers']
    voltages = results['voltages']
    max_power = results['max_power']
    
    avg_power = np.mean(powers)
    tracking_efficiency = (avg_power / max_power) * 100
    ripple_ratio = (np.std(voltages) / np.mean(voltages)) * 100 if np.mean(voltages) > 0 else 0
    
    return {
        'avg_power': float(avg_power),
        'max_power': float(max_power),
        'tracking_efficiency': float(tracking_efficiency),
        'ripple_ratio': float(ripple_ratio),
        'voltage_std': float(np.std(voltages)),
        'voltage_mean': float(np.mean(voltages))
    }


def print_results_table(all_results):
    """Print formatted results table."""
    print("\n" + "="*80)
    print("NP-RAN Validation Results - Table I Reproduction")
    print("="*80)
    print(f"{'Algorithm':<20} {'Avg. Eff. (%)':<15} {'Ripple (%)':<12} {'Avg. Power (W)':<15}")
    print("-"*80)
    
    for algo_name, metrics in all_results.items():
        print(f"{algo_name:<20} {metrics['tracking_efficiency']:>14.2f} "
              f"{metrics['ripple_ratio']:>11.2f} {metrics['avg_power']:>14.2f}")
    
    print("="*80)
    
    # Calculate improvements
    npran_eff = all_results['NP-RAN']['tracking_efficiency']
    po_eff = all_results['P&O']['tracking_efficiency']
    vanilla_eff = all_results['Vanilla-RL']['tracking_efficiency']
    
    print(f"\nKey Findings:")
    print(f"  • NP-RAN vs P&O: +{npran_eff - po_eff:.2f}% efficiency improvement")
    print(f"  • NP-RAN vs Vanilla-RL: +{npran_eff - vanilla_eff:.2f}% efficiency improvement")
    print(f"  • Physics guidance contribution: {npran_eff - vanilla_eff:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='NP-RAN Validation Script')
    parser.add_argument('--checkpoint', type=str, 
                        default='experiments/checkpoints/np_ran_rl_v4_final.pth',
                        help='Path to NP-RAN checkpoint')
    parser.add_argument('--vanilla-checkpoint', type=str,
                        default='experiments/checkpoints/vanilla_rl_baseline.pth',
                        help='Path to Vanilla RL checkpoint')
    parser.add_argument('--G', type=int, default=1000, help='Irradiance level (W/m^2)')
    parser.add_argument('--duty', type=float, default=0.5, help='Initial duty cycle')
    parser.add_argument('--steps', type=int, default=500, help='Number of steps')
    parser.add_argument('--output', type=str, 
                        default='experiments/results/validation_results.json',
                        help='Output JSON file')
    args = parser.parse_args()
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    npran_path = base_dir / args.checkpoint
    vanilla_path = base_dir / args.vanilla_checkpoint
    
    print(f"Loading NP-RAN from: {npran_path}")
    print(f"Loading Vanilla-RL from: {vanilla_path}")
    
    # Create environment
    env = PVBoostEnv()
    
    # Run evaluations
    print(f"\nRunning validation (G={args.G} W/m^2, initial_duty={args.duty})...")
    
    print("  1. Evaluating NP-RAN...")
    npran_results = evaluate_npran(env, str(npran_path), args.steps, args.G, args.duty)
    
    print("  2. Evaluating Vanilla-RL...")
    vanilla_results = evaluate_vanilla_rl(env, str(vanilla_path), args.steps, args.G, args.duty)
    
    print("  3. Evaluating P&O...")
    po_results = evaluate_po(env, args.steps, args.G, args.duty)
    
    print("  4. Evaluating InC...")
    inc_results = evaluate_inc(env, args.steps, args.G, args.duty)
    
    # Calculate metrics
    all_results = {
        'NP-RAN': calculate_metrics(npran_results),
        'Vanilla-RL': calculate_metrics(vanilla_results),
        'P&O': calculate_metrics(po_results),
        'InC': calculate_metrics(inc_results)
    }
    
    # Print results
    print_results_table(all_results)
    
    # Save results
    output_path = base_dir / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'config': {'G': args.G, 'initial_duty': args.duty, 'steps': args.steps},
            'results': all_results
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
