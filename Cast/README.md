# CAST: Causal Structure Discovery Under Zero Inflation for Sparse Sequence Learning

This repository contains the official PyTorch implementation of **CAST** (Causal-Aware Sparse Time-series Framework).

> Time series modeling under extreme zero-inflation remains a fundamental challenge in fields such as retail and e-commerce. Existing approaches fail to distinguish *structural zeros* that encode genuine latent inactivity from *stochastic zeros* arising from continuous processes, which forces models to overfit sparsity patterns. We propose CAST, a causal learning framework that reframes structural sparsity from a modeling obstacle into an inductive bias. CAST integrates three components: a zero-inflated structural equation model (ZI-SEM) for recovering temporal causal dependencies; a hyperbolic embedding module that transforms the discovered causal graph into geometry-aware positional encodings; and adaptive causal gates that modulate Kolmogorov–Arnold Network (KAN) layers by emphasizing causally active positions while suppressing redundant connections.

## Framework Overview

CAST proceeds in three stages:

- **Stage I — Zero-Inflated Causal Structure Learning (ZI-SEM):** Recovers temporal causal dependencies from both active observations and dormant states via a differentiable DAG learning objective with zero-inflated likelihood.
- **Stage II — Hyperbolic Causal Embedding:** Embeds the discovered causal DAG into a continuous Poincaré ball using topology-aware contrastive learning and PageRank hierarchy regularization.
- **Stage III — Causal-Gated KAN Sequence Model:** Transforms the hyperbolic positional encodings into sample-adaptive gates that dynamically modulate KAN basis functions, allocating parameter capacity to causally active positions.

## Project Structure

```
CAST/
├── cast/                        # Core package
│   ├── config.py                # CASTConfig dataclass
│   ├── train.py                 # CASTTrainer (Stage I → II → III pipeline)
│   ├── models/
│   │   ├── cast_model.py        # CASTModel (main model)
│   │   ├── cast_kan.py          # Causal-gated KAN sequence model
│   │   ├── kan_layers.py        # KAN basis variants (Taylor, B-Spline, Fourier, etc.)
│   │   ├── causal_discovery.py  # ZI-SEM-based temporal causal graph learning
│   │   ├── hyperbolic.py        # Poincaré ball / hyperboloid embeddings
│   │   └── baselines.py         # 12 baseline models (statistical + neural)
│   ├── data/
│   │   └── dataset.py           # Dataset loading & preprocessing
│   └── utils/
│       ├── focal_loss.py        # Focal loss with label smoothing
│       ├── metrics.py           # Binary classification metrics
│       └── seed.py              # Reproducibility utilities
├── configs/                     # YAML hyperparameter configs
│   ├── default.yaml             # Base configuration
│   ├── sales_weekly.yaml        # Sales-Weekly / Risk task
│   └── sales_weekly_seasonality.yaml  # Sales-Weekly / Seasonality task
├── run.py                       # Main entry point
└── requirements.txt
```

## Installation

```bash
conda create -n cast python=3.10 -y
conda activate cast
pip install -r requirements.txt
```

**Requirements:** PyTorch ≥ 2.0, NumPy, scikit-learn, pandas, scipy, PyYAML.

## Datasets

CAST is evaluated on five real-world benchmarks exhibiting varying degrees of zero-inflation. Place raw data under `./data/`:

```
data/
├── tabular_datasets/
│   ├── retail.csv
│   ├── CDNOW_master.txt
│   ├── ta_feng.csv
│   └── ...
├── instacart/
│   ├── orders.csv
│   ├── order_products__prior.csv
│   └── ...
└── sales_weekly/
    └── sales_weekly.csv
```

| Dataset | Samples | Pos. Ratio | Sparsity | Task 1 | Task 2 |
|---------|--------:|-----------:|---------:|--------|--------|
| Retail | 4,338 | 35.0% | 76.9% | Risk Classification | Churn Prediction |
| CDNOW | 23,502 | 35.2% | 84.5% | Risk Classification | Churn Prediction |
| Instacart | 102,589 | 35.0% | 47.3% | Risk Classification | Churn Prediction |
| Sales-Weekly | 811 | 35.0% | 28.2% | Risk Classification | Seasonality Detection |
| Ta-Feng | 32,266 | 35.0% | 82.8% | Risk Classification | Repurchase Prediction |

All datasets follow a **70 / 15 / 15** train / validation / test split.

## Usage

All experiments report **mean ± std** over 3 random seeds (42, 123, 456).

### Train CAST on a Single Dataset

```bash
# Default task (Risk Classification), single seed
python run.py --dataset sales_weekly --seed 42

# Auxiliary task
python run.py --dataset sales_weekly --task seasonality --seed 42

# Specify data directory
python run.py --dataset sales_weekly --data_root ./data --seed 42
```

### Run All 10 Tasks (5 Datasets × 2 Tasks)

```bash
python run.py --run_all --data_root ./data --save_path results/
```

### Multi-Seed Benchmark (CAST + All Baselines)

Runs CAST and all 12 baselines across all datasets with 3 seeds:

```bash
python run.py --benchmark --data_root ./data --save_path results/
```

### Run Baselines Only

```bash
# All baselines, all datasets, 3 seeds
python run.py --run_baselines --run_all --data_root ./data --save_path results/

# Specific baselines with parallel workers
python run.py --run_baselines --run_all --baseline_model GRU-D MambaSL --max_workers 2

# Single dataset
python run.py --run_baselines --dataset sales_weekly --data_root ./data
```

### Ablation Study

Runs Full CAST and 4 ablation variants (w/o Causal Discovery, w/o Hyperbolic, w/o Sparsity Gate, w/o Causal Attention) across all datasets with 3 seeds:

```bash
python run.py --ablation --run_all --data_root ./data --save_path results/ablation

# Specific variants only
python run.py --ablation --run_all --ablation_variants Full A1 A3
```

### KAN Basis Function Selection

```bash
# Available: taylor (default), bspline, fourier, chebykan, jacobikan, rbfkan, waveletkan, legendrekan
python run.py --dataset sales_weekly --kan_type fourier --seed 42
```

## Configuration

Default hyperparameters are defined in `configs/default.yaml`. Dataset-specific overrides are placed in `configs/<dataset>.yaml` (or `configs/<dataset>_<task>.yaml`). CLI arguments take highest priority.

**Priority:** CLI args > dataset YAML > `default.yaml`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `embedding_dim` | 32 | Causal positional encoding dimension *d* |
| `kan_hidden_dim` | 64 | KAN layer hidden dimension *C* |
| `kan_num_layers` | 3 | Number of stacked CAST-KAN layers *L* |
| `kan_order` | 8 | Basis function order *K* |
| `kan_type` | taylor | KAN basis type |
| `khop` | 2 | *k*-hop neighborhood for causal graph |
| `pretrain_epochs` | 100 | Stage I + II: causal discovery & hyperbolic embedding |
| `finetune_epochs` | 100 | Stage III: end-to-end fine-tuning |
| `learning_rate` | 0.001 | Learning rate |
| `batch_size` | 128 | Batch size |
| `dropout` | 0.1 | Dropout rate |
| `weight_decay` | 0.0001 | Weight decay |
| `dag_threshold` | 0.1 | Edge pruning threshold τ for causal DAG |
| `sparsity_lambda` | 1.0 | L₁ sparsity penalty λ_s for DAG learning |
| `focal_gamma` | 1.0 | Focal loss focusing parameter γ |
| `focal_alpha` | 0.7 | Focal loss class-balancing weight α |

## Baseline Models

12 baselines are included in `cast/models/baselines.py`:

- **Statistical:** Croston, SBA, ZIP, Hurdle
- **Time-Series Classification:** DSN, SoftShape, TimeMIL, InterpGN
- **State-Space / Sequential:** UniTS, Mamba, MambaSL, GRU-D

## License

This project is released under the MIT License.
