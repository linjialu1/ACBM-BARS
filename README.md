# ACBM-BARS

Official implementation of:

**Bounded Anisotropic Replay with Shrinkage for Exemplar-Free Time-Series Class-Incremental Learning**

## Overview

**ACBM** (Aligned Concept Bottleneck Model) is an exemplar-free time-series class-incremental learning (TSCIL) framework built on a frozen physical-neural joint space ($D = d_h + d_p$) with **BARS** (*Bounded Anisotropic Replay with Shrinkage*) as its built-in replay engine:

- **Frozen Physical-Neural Joint Space**: concatenates a parameter-free uniform mean-pooled closed-form continuous-time (CfC) temporal encoder ($d_h = 48$) with domain physical statistical descriptors ($d_p = 8$), frozen after Task 1.
- **BARS (Built-in Replay Engine)**: stores only $O(D)$ per-class diagonal variances and sample counts beyond centroids ($228\text{ B/class}$ at $D = 56$), combining Empirical-Bayes variance shrinkage ($\kappa = 5$), bounded per-dimension anisotropic scaling ($[0.5, 2.0]$), and mean-normalized inverse-frequency class weighting.
- **Dual Deployment Modes**:
  - `ACBM-Direct`: primary mode classifying directly in the frozen physical-neural joint space with an $L_1$-sparse linear head.
  - `ACBM-Concept`: optional mode inserting a physics-aligned concept projector with old-concept distillation ($\beta = 1.0$) for named physical attribution.
  - `ACBM-Rigid`: ablation control removing BARS and reverting to rigid centroid translation.

## Repository Structure

```text
ACBM-BARS/
├── acbm_bars/
│   ├── __init__.py          # Public API
│   ├── descriptors.py       # 8-D physical statistical descriptors (UCI-HAR, WISDM-6, UWave)
│   ├── bars.py              # BARS replay engine & ACBM-Rigid toggle
│   ├── model.py             # Mean-pooled CfC encoder, ACBM-Direct, ACBM-Concept
│   ├── datasets.py          # Standalone UCI-HAR, WISDM-6, and UWave loaders
│   └── metrics.py           # Macro accuracy, old/new accuracy, A_T, F_T, class forgetting
├── run_benchmark.py         # Standalone CLI benchmark runner (8 paired streams)
├── demo_synthetic.py        # Self-contained 3-task heteroscedastic demo (no data download)
├── experiments/             # Archived paper-audit runner scripts
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Zero-download synthetic verification (~10 seconds)
python demo_synthetic.py

# 2. Standalone benchmark reproduction on UCI-HAR / WISDM-6 / UWave
python run_benchmark.py --data-dir ./data --dataset uwave --methods ACBM-Rigid ACBM-Direct ACBM-Concept --n-streams 8
python run_benchmark.py --data-dir ./data --dataset uci_har --methods ACBM-Rigid ACBM-Direct ACBM-Concept --n-streams 8
python run_benchmark.py --data-dir ./data --dataset wisdm --methods ACBM-Rigid ACBM-Direct ACBM-Concept --n-streams 8
```

## Dataset Placement (`./data`)

Place the three public datasets (not bundled in this repository) under `--data-dir`:
- **UCI-HAR** (Anguita et al., ESANN 2013): `./data/UCI HAR Dataset/{train,test}/Inertial Signals/...`
- **WISDM** (Kwapisz et al., ACM SIGKDD Explorations 2011): `./data/wisdm.zip`
- **UWaveGestureLibrary** (Liu et al., Pervasive and Mobile Computing 2009): `./data/UWaveGestureLibrary_TRAIN.ts` and `./data/UWaveGestureLibrary_TEST.ts`

## License

Released under the [MIT License](LICENSE).
