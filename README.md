# NP-RAN: Neural Physics-guided Reactive Attention Network for MPPT

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the official implementation of **NP-RAN** (Neural Physics-guided Reactive Attention Network) for Maximum Power Point Tracking (MPPT) in photovoltaic systems.

> **Paper**: NP-RAN: Neural Physics-guided Reactive Attention Network for Maximum Power Point Tracking  
> **Author**: Xiaofeng Wu, Guangzhou Songtian Polytechnic College  
> **Email**: wuxiaofengszu@gmail.com

## 🎯 Key Features

- **Physics-Guided Architecture**: Integrates domain knowledge through gradient features `[ΔP, ΔV]`
- **Attention-Residual Fusion**: Novel Hadamard product fusion for selective feature amplification
- **Ablation Study**: Includes Vanilla RL baseline to demonstrate physical guidance contribution (+17.30% efficiency)
- **Comprehensive Baselines**: Fair comparison with P&O and InC algorithms
- **Pure Python**: No MATLAB dependency, easy to reproduce

## 📊 Performance Highlights

| Algorithm | Avg. Efficiency (%) | Ripple (%) | Physics Guidance |
|-----------|---------------------|------------|------------------|
| **NP-RAN (Ours)** | **68.84** | 9.70 | ✅ Yes |
| P&O (Baseline) | 60.00 | 11.11 | ❌ No |
| Vanilla-RL | 51.54 | 0.72 | ❌ No |
| InC (Classic) | 17.69 | 76.22 | ❌ No |

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/NP-RAN-MPPT.git
cd NP-RAN-MPPT

# Install dependencies
pip install -r requirements.txt
```

### Reproduce Paper Results (Table I)

Run the validation script to compare all four algorithms:

```bash
python scripts/validate.py --checkpoint experiments/checkpoints/np_ran_rl_v4_final.pth
```

Expected output:
```
================================================================================
NP-RAN Validation Results - Table I Reproduction
================================================================================
Algorithm            Avg. Eff. (%)   Ripple (%)   Avg. Power (W)
--------------------------------------------------------------------------------
NP-RAN                     68.84         9.70           303.22
Vanilla-RL                 51.54         0.72           227.03
P&O                        60.00        11.11           264.32
InC                        17.69        76.22            77.92
================================================================================

Key Findings:
  • NP-RAN vs P&O: +8.84% efficiency improvement
  • NP-RAN vs Vanilla-RL: +17.30% efficiency improvement
  • Physics guidance contribution: 17.30%
```

## 📁 Project Structure

```
NP-RAN-OpenSource/
├── data/                          # Expert demonstration data
│   └── expert_mppt_data_v5.csv   # 350k samples from InC algorithm
├── src/
│   ├── env/
│   │   └── pv_env.py             # PV physics simulation (single-diode model)
│   ├── models/
│   │   └── np_ran.py             # NP-RAN & VanillaRL architectures
│   └── utils/                    # Utility functions
├── scripts/                       # Training and validation scripts
│   ├── collect_data_v4.py        # Generate 350k expert data (InC algorithm)
│   ├── pretrain_power_v8_emergency.py  # BC pre-training (MSE Loss)
│   ├── mppt_reinforce_v4_final.py      # Final RL training (physics reward)
│   ├── train_vanilla_rl.py       # Pure RL training (no physics guidance)
│   ├── strict_validation_with_vanilla_rl.py  # Four-algorithm validation
│   ├── validate_final_model.py   # Model validation
│   ├── validate.py               # Simple validation entry
│   ├── train_bc.py               # BC training (simplified)
│   └── train_rl.py               # RL training (simplified)
├── experiments/
│   ├── checkpoints/              # Pre-trained model weights
│   │   ├── np_ran_pretrain_v8_emergency.pth  # BC pre-trained model
│   │   ├── np_ran_rl_v4_final.pth            # Final RL model (best)
│   │   └── vanilla_rl_baseline.pth           # Ablation model
│   └── results/                  # Validation outputs
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 📋 Complete File List

### Core Model Code (src/)

| File | Description |
|------|-------------|
| `src/models/np_ran.py` | NP-RAN network architecture (Attention + Residual) |
| `src/env/pv_env.py` | PVBoost environment simulation (single-diode model) |

### Training Scripts (scripts/)

#### 1. Expert Data Collection
| File | Description |
|------|-------------|
| `collect_data_v4.py` | Generate 350k expert data (InC algorithm) |

#### 2. Pre-training (BC)
| File | Description |
|------|-------------|
| `pretrain_power_v8_emergency.py` | BC pre-training (MSE Loss) → Output: `np_ran_pretrain_v8_emergency.pth` |
| `train_bc.py` | Simplified BC training script |

#### 3. RL Fine-tuning
| File | Description |
|------|-------------|
| `mppt_reinforce_v4_final.py` | Final RL training (physics reward function) → Output: `np_ran_rl_v4_final.pth` |
| `train_rl.py` | Simplified RL training script |

#### 4. Vanilla RL Baseline (Ablation Study)
| File | Description |
|------|-------------|
| `train_vanilla_rl.py` | Pure RL training (no physics guidance) → Output: `vanilla_rl_baseline.pth` |

### Validation Scripts (scripts/)

| File | Description |
|------|-------------|
| `strict_validation_with_vanilla_rl.py` | Four-algorithm strict validation |
| `validate_final_model.py` | Model validation |
| `validate.py` | Simple validation entry point |

### Data Files (experiments/)

#### Model Checkpoints (checkpoints/)
| File | Description |
|------|-------------|
| `np_ran_pretrain_v8_emergency.pth` | BC pre-trained model |
| `np_ran_rl_v4_final.pth` | Final RL model (best) |
| `vanilla_rl_baseline.pth` | Ablation experiment model |

## 🔬 Training Pipeline

### Step 1: Behavior Cloning (BC) Pre-training

Initialize NP-RAN with expert demonstrations from Incremental Conductance algorithm:

```bash
python scripts/pretrain_power_v8_emergency.py
```

Or use the simplified version:
```bash
python scripts/train_bc.py \
    --data data/expert_mppt_data_v5.csv \
    --epochs 100 \
    --batch-size 256 \
    --output experiments/checkpoints/np_ran_bc.pth
```

**Physics Insight**: Expert data contains physical knowledge about MPP tracking trajectories.

### Step 2: RL Fine-tuning

Fine-tune with REINFORCE algorithm using physics-aware reward:

```bash
python scripts/mppt_reinforce_v4_final.py
```

Or use the simplified version:
```bash
python scripts/train_rl.py \
    --bc-checkpoint experiments/checkpoints/np_ran_bc.pth \
    --episodes 1000 \
    --alpha 1.0 \
    --beta 0.1 \
    --output experiments/checkpoints/np_ran_rl.pth
```

**Reward Function**:
```
R = α·(P_t - P_{t-1}) - β·|dP/dt| + γ·(P_t/P_max)³
```

Components:
- **α·ΔP**: Power improvement (primary objective)
- **-β·|dP/dt|**: Ripple suppression (stability)
- **γ·(P/P_max)³**: High-power prioritization (cubic scaling)

## 🔍 Physics-Aware Design

### State Space (Physics-Informed)

```python
# Physics-aware features: [P, dP, V, dV]
state = [
    P_t,           # Current power
    P_t - P_{t-1}, # Power gradient (physics: indicates curve slope)
    V_t,           # Current voltage
    V_t - V_{t-1}  # Voltage gradient (physics: indicates direction to MPP)
]
```

**Physical Meaning**:
- `dP/dV` ratio helps the agent perceive the I-V curve slope
- When `dP/dV > 0`: Moving toward MPP (left side of curve)
- When `dP/dV < 0`: Moving away from MPP (right side of curve)
- When `dP/dV ≈ 0`: At MPP (optimal operating point)

### Network Architecture

```python
# Attention-Residual Fusion
feat = feature_layer(state)      # [batch, 64]
a = attention_gate(feat)          # [batch, 32] - soft gating weights
r = residual_path(feat)           # [batch, 32] - residual features
fused = a * r                     # Hadamard product - selective amplification
output = output_layer(fused)      # [batch, 1] - delta duty cycle
```

## 📈 Ablation Study

We include **Vanilla RL** as an ablation baseline to demonstrate the importance of physics guidance:

| Aspect | NP-RAN | Vanilla RL |
|--------|--------|------------|
| State Space | `[P, dP, V, dV]` (4D) | `[V, I]` (2D) |
| Architecture | Attention + Residual | Simple MLP |
| Reward Function | Physics-aware | Simple power difference |
| Efficiency | **68.84%** | 51.54% |

**Conclusion**: Physical guidance contributes **+17.30%** efficiency improvement.

## 🧪 PV Environment

The environment implements a **single-diode model** for accurate PV simulation:

```
I = I_ph - I_0[exp((V + I·R_s)/(n·N_s·V_t)) - 1] - (V + I·R_s)/R_sh
```

**Parameters** (calibrated for 440W MPP at STC):
- Short-circuit current: `I_sc = 15.0 A`
- Open-circuit voltage: `V_oc = 43.5 V`
- MPP voltage: `V_mpp = 35.5 V`
- Series resistance: `R_s = 0.15 Ω`
- Ideality factor: `n = 1.3`

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@article{wu2026npran,
  title={NP-RAN: Neural Physics-guided Reactive Attention Network for Maximum Power Point Tracking},
  author={Wu, Xiaofeng},
  journal={IEEE Transactions on Power Electronics},
  year={2026},
  publisher={IEEE}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- PV model parameters calibrated for 440W maximum power at standard test conditions
- Expert data generated using Incremental Conductance (InC) algorithm
- Baseline comparisons implemented following fair evaluation protocols

## 📧 Contact

For questions or suggestions, please contact:
- **Xiaofeng Wu** - wuxiaofengszu@gmail.com
- **Affiliation**: Guangzhou Songtian Polytechnic College

---

**Note**: This repository provides pre-trained checkpoints (`np_ran_rl_v4_final.pth`) so you can reproduce our results without training from scratch. Training from scratch requires ~350k expert samples and several hours on a GPU.
