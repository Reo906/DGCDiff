# Dynamic Graph-Conditioned Diffusion (DGCDiff)

![DGCDiff model architecture](assets/architecture.png)

DGCDiff is a deep learning framework for probabilistic spatiotemporal forecasting under evolving spatial dependencies. It integrates recurrent graph evolution, stochastic latent conditioning, and graph-conditioned diffusion to jointly model dynamic inter-node relationships and predictive uncertainty.

During autoregressive forecasting, both the latent node representations and the graph evolve in response to generated predictions.

This repository provides a general-purpose PyTorch implementation supporting:

- Dynamic graph-conditioned probabilistic forecasting.
- Sample-specific graphs and variable node sets.
- Multivariate and multi-step forecasting.
- Optional static and temporal covariates.
- Missing observations through masking.
- Custom datasets and graph construction.
- Predictive distribution and graph evolution visualization.

## Research

DGCDiff was originally developed for probabilistic slope displacement forecasting. The framework is applicable to other spatiotemporal forecasting tasks, including traffic forecasting and environmental monitoring.

**Associated paper**

Reona Nakagawa, Antoinette Tordesillas, and Yuansan Liu. Dynamic Graph-Conditioned Diffusion for Probabilistic Spatiotemporal Slope Displacement Forecasting. Australasian Joint Conference on Artificial Intelligence (AJCAI 2026), Lecture Notes in Computer Science, vol. 17354, pp. 96–107, Springer, 2027. DOI: 10.1007/978-981-92-8964-6_8

### Experimental Results

DGCDiff is evaluated on SSR-XT, a slope displacement dataset containing ground-based radar measurements from six monitored regions at an active mine. Models are trained on five regions and tested on a held-out region with entirely unseen monitoring nodes, assessing spatial generalization to previously unseen slope failure events.

The forecasting task uses 100 historical time steps to predict the subsequent 10 steps. Results are reported as mean ± standard deviation across five random seeds.

| Model | MAE ↓ | RMSE ↓ | CRPS ↓ | WIS ↓ | Energy ↓ | Variogram ↓ | CE90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| DCRNN | **0.424 ± 0.009** | **0.489 ± 0.009** | — | — | — | — | — |
| D2STGNN | 0.563 ± 0.018 | 0.649 ± 0.020 | — | — | — | — | — |
| DiffSTG | 0.929 ± 0.037 | 1.092 ± 0.038 | 0.746 ± 0.028 | 0.614 ± 0.024 | 2.325 ± 0.089 | 0.0179 ± 0.0005 | **0.360 ± 0.010** |
| TimeGrad | 0.987 ± 0.022 | 1.155 ± 0.022 | 0.830 ± 0.019 | 0.715 ± 0.016 | 2.543 ± 0.052 | 0.0123 ± 0.0002 | 0.464 ± 0.020 |
| StochDiff | 0.793 ± 0.002 | 0.936 ± 0.004 | 0.660 ± 0.003 | 0.560 ± 0.009 | 2.065 ± 0.016 | 0.0095 ± 0.0013 | 0.517 ± 0.041 |
| **DGCDiff** | 0.435 ± 0.042 | 0.512 ± 0.039 | **0.468 ± 0.034** | **0.398 ± 0.027** | **1.204 ± 0.105** | **0.0063 ± 0.0004** | 0.385 ± 0.056 |

DGCDiff achieves a **29.1% reduction in CRPS** and a **41.7% reduction in Energy Score** compared with the best-performing probabilistic baseline, while maintaining competitive point forecasting accuracy against deterministic models.

Results are from the extended experimental evaluation of the original AJCAI study.

## Setup

Use Python 3.11 or later. Run the following command from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Training and Evaluation

A synthetic dataset is provided as a runnable example.

```bash
python examples/generate_synthetic.py
python train.py --config configs/synthetic.yaml
python evaluate.py --config runs/synthetic_dgcdiff/config.yaml
```

Training saves the executed configuration, epoch metrics, `best.pth`, and `latest.pth` in the configured run directory.

Evaluation produces `summary.json`, `per_window.csv`, and optional visualizations.

To evaluate a specific checkpoint:

```bash
python evaluate.py --config runs/synthetic_dgcdiff/config.yaml --checkpoint PATH
```

To resume training, specify `checkpoint.resume_from` and set `training.epochs` to the desired total number of epochs.

## Custom Datasets

DGCDiff uses a standard PyTorch `Dataset` interface. Users can implement their own dataset class to handle raw data loading, preprocessing, temporal window extraction, node selection, and graph construction.

Only the returned sample format is standardized.

### Sample Format

Each sample returned by `__getitem__()` is a dictionary of NumPy arrays or PyTorch tensors.

| Field | Shape | Required | Description |
|---|---|---|---|
| `history` | `(L, N, C)` | Yes | Historical target observations |
| `target` | `(H, N, C)` | Yes | Future target observations |
| `adjacency` | `(N, N)` | Yes | Initial adjacency matrix |
| `static_features` | `(N, F_s)` | No | Time-invariant node features |
| `historical_features` | `(L, N, F_h)` | No | Historical covariates |
| `known_features` | `(L+H, N, F_k)` | No | Covariates known at the forecast origin |
| `history_mask` | `(L, N, C)` | No | Historical observation mask |
| `target_mask` | `(H, N, C)` | No | Future observation mask |

Where:

- `L`: context length.
- `H`: forecast horizon.
- `N`: number of nodes.
- `C`: number of target channels.
- `F_s`, `F_h`, `F_k`: feature dimensions.

All node-indexed fields must follow the same node ordering within a sample. Adjacency weights must be finite and within `[0, 1]`. Initial adjacency matrices are row-normalized internally.

Different samples may contain different graphs and node sets. Samples within a batch must have matching shapes.

Unused optional fields can be omitted. Nonfinite target observations are automatically treated as missing, and masks can specify additional missing observations (`True` indicates a valid observation). Covariates must be finite.

### Example Dataset

A complete example is provided in `src/data_processing/synthetic.py`.

The general dataset structure is:

```python
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, **kwargs):
        # Application-specific data loading and preparation.
        ...

    def __len__(self):
        ...

    def __getitem__(self, index):
        # Construct a sample.
        ...

        return {
            "history": history,
            "target": target,
            "adjacency": adjacency,
        }
```

Optional covariates and masks can be included in the returned dictionary.

## Configuration

Use `configs/synthetic.yaml` as a reference configuration.

Dataset classes and their constructor arguments are specified independently for each data split. For example:

```yaml
task:
  context_length: 30
  horizon: 10

data:
  train:
    dataset:
      target: data_processing.custom.CustomDataset
      parameters:
        data_path: data/custom/train
        context_length: 30
        horizon: 10
        patch_size: 30
    loader:
      batch_size: 8
      shuffle: true
      num_workers: 0
```

Configure `data.validation` and `data.test` using the same structure.

Dataset parameters are passed directly to the specified class constructor. Parameter names and data formats are defined by the custom dataset implementation.

Returned window lengths must match the configured task lengths. Target and covariate dimensions are inferred automatically during training.

## Normalization

Target normalization is handled internally and configured as follows:

```yaml
normalization:
  mode: window
  eps: 1.0e-06
```

| Mode | Description |
|---|---|
| `window` | Per sample and target channel, across historical time steps and nodes |
| `window_node` | Per sample, node, and target channel, across historical time steps |
| `global` | Per target channel, using historical observations from the training loader |
| `none` | No normalization |

Window-based normalization uses statistics computed from each sample's history. Global normalization uses statistics fitted before training.

The same normalization procedure is applied during training, validation, and evaluation. Normalization settings and fitted global statistics are stored in checkpoints.

Forecast samples are inverse-normalized before evaluation and visualization. Covariate preprocessing and additional target transformations are handled by the custom dataset or application.

## Evaluation and Visualization

Evaluation settings can be configured as follows:

```yaml
evaluation:
  checkpoint: runs/synthetic_dgcdiff/best.pth
  split: test
  num_samples: 100
  sample_batch_size: 8
  interval: 0.9
  output_dir: runs/synthetic_dgcdiff/evaluation
  visualization:
    num_windows: 5
    node_indices: [0]
    channel_indices: [0]
```

Evaluation reports MAE, RMSE, MAPE, CRPS, prediction interval coverage, and mean interval width.

Two plots are generated for each selected window:

- **Predictive distribution:** historical observations, forecast mean, prediction interval, and ground truth for selected nodes and target channels.
- **Graph evolution:** initial and evolving adjacency matrices at approximately equally spaced steps across the historical and forecasting periods, using a single stochastic forecast trajectory.

Plots are saved in the `plots/` subdirectory of the evaluation output directory. Set `visualization.num_windows: 0` to disable visualization.
