# Dynamic Graph-Conditioned Diffusion (DGCDiff)

<p align="center">
  <img src="assets/architecture.png" width="850"
       alt="DGCDiff model architecture">
</p>

DGCDiff is a deep learning framework for probabilistic spatiotemporal forecasting under evolving spatial dependencies. It integrates recurrent graph evolution, stochastic latent conditioning, and graph-conditioned diffusion to jointly model dynamic inter-node relationships and predictive uncertainty.

During autoregressive forecasting, both the latent node representations and the underlying graph evolve in response to generated predictions, allowing spatial dependencies to adapt throughout the forecast horizon.

This repository provides a general-purpose PyTorch implementation of DGCDiff, supporting:

- Sample-specific graphs and variable node sets.
- Multivariate and multi-step probabilistic forecasting.
- Optional static and temporal covariates.
- Missing observations through masking.
- Application-specific datasets and graph construction.
- Predictive distribution and graph evolution visualization.

## Research

DGCDiff was originally developed for probabilistic slope displacement forecasting, where spatial dependencies evolve alongside ground movement. The framework is applicable to broader spatiotemporal forecasting tasks, including traffic forecasting and environmental monitoring.

**Associated paper**

Reona Nakagawa, Antoinette Tordesillas, and Yuansan Liu. *Dynamic Graph-Conditioned Diffusion for Probabilistic Spatiotemporal Slope Displacement Forecasting*. Australasian Joint Conference on Artificial Intelligence (AJCAI 2026), Springer, forthcoming.

## Setup

Use Python 3.11 or later and run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Training and evaluation

The synthetic example generates multivariate observations and constructs weighted graphs for spatial patches at dataset access time.

```bash
python examples/generate_synthetic.py
python train.py --config configs/synthetic.yaml
python evaluate.py --config runs/synthetic_dgcdiff/config.yaml
```

Training saves the executed configuration, epoch metrics, `best.pth`, and `latest.pth` in the configured run directory. Evaluation uses the saved configuration and checkpoint and writes `summary.json`, `per_window.csv`, and optional plots. To evaluate another checkpoint, pass `--checkpoint PATH`. To resume training, set `checkpoint.resume_from` to a checkpoint path and set `training.epochs` to the desired total number of epochs.

## Custom datasets

Implement a PyTorch `Dataset` in `src/data_processing/` or another importable module. The dataset can load any raw format, select nodes or spatial patches, build graphs, and extract temporal windows using application-specific logic. Only the returned sample format is fixed. No intermediate file format is required.

### Sample contract

Return a dictionary of NumPy arrays or PyTorch tensors from `__getitem__()`.

| Field | Shape | Required | Description |
|---|---|---|---|
| `history` | `(L, N, C)` | Yes | Historical target observations |
| `target` | `(H, N, C)` | Yes | Future target observations for training and evaluation |
| `adjacency` | `(N, N)` | Yes | Initial weighted adjacency matrix |
| `static_features` | `(N, F_s)` | No | Time-invariant node features, including coordinates |
| `historical_features` | `(L, N, F_h)` | No | Covariates available only during the context window |
| `known_features` | `(L+H, N, F_k)` | No | Covariates available at the forecast origin for the context and horizon |
| `history_mask` | `(L, N, C)` | No | Valid historical observations |
| `target_mask` | `(H, N, C)` | No | Valid future observations |

`L` is the context length, `H` the forecast horizon, `N` the number of nodes, `C` the target channel count, and `F` the feature dimension. Use an explicit channel dimension even for a single target. All node-indexed fields must follow the same node ordering within a sample. Return finite adjacency weights in `[0, 1]`; directed or weighted graphs and zero-valued edges are supported. Initial adjacency matrices are row-normalized by the model. Different samples may supply different graphs and node sets.

Omit unused optional fields rather than returning `None`. Optional feature fields and their dimensions must be consistent across training, validation, and testing. The standard PyTorch `DataLoader` stacks samples, adding a leading batch dimension. Samples in a batch must have matching shapes. For datasets with varying node counts, use `batch_size: 1`, or arrange batches of samples with equal node counts. The model's parameters do not depend on node count.

Targets and historical observations should be returned in their original units, without target normalization. Nonfinite observations are automatically treated as missing. Boolean masks can mark additional missing observations (`True` means valid). Zero remains a valid value. Covariates must be finite and prepared for the model by the dataset; fit any covariate preprocessing using training data only. Known future covariates must be available at the forecast origin, not realized future measurements that would leak information.

### Example dataset

`src/data_processing/synthetic.py` contains a complete implementation. It loads synthetic observations, selects a node set, extracts a temporal window, and constructs the initial weighted adjacency from pairwise coordinate distances. Each sample is returned in the format above. Graphs need not be stored on disk.

For another application, implement a class following the same pattern:

```python
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, data_path, context_length, horizon, **kwargs):
        # Load raw data and define sample indices for this application.
        ...

    def __len__(self):
        ...

    def __getitem__(self, index):
        # Construct observations and the graph for this sample.
        ...
        return {
            "history": history,
            "target": target,
            "adjacency": adjacency,
        }
```

Add optional covariates and masks to the returned dictionary when needed. The training and evaluation scripts do not access dataset-specific attributes or methods beyond the standard PyTorch dataset interface.

### Configuration

Copy `configs/synthetic.yaml` and change the dataset class and parameters for each split. Dataset parameters are passed directly to the selected class constructor, without injected arguments or required path names. The class controls split boundaries, spatial sampling, and all raw data processing. Use separate, appropriately disjoint splits to avoid information leakage.

```yaml
task:
  context_length: &context_length 30
  horizon: &horizon 10
data:
  train:
    dataset:
      target: data_processing.custom.CustomDataset
      parameters:
        data_path: data/custom/train
        context_length: *context_length
        horizon: *horizon
        patch_size: 30
    loader:
      batch_size: 8
      shuffle: true
      num_workers: 0
  validation:
    dataset:
      target: data_processing.custom.CustomDataset
      parameters:
        data_path: data/custom/validation
        context_length: *context_length
        horizon: *horizon
        patch_size: 30
    loader:
      batch_size: 8
      shuffle: false
  test:
    dataset:
      target: data_processing.custom.CustomDataset
      parameters:
        data_path: data/custom/test
        context_length: *context_length
        horizon: *horizon
        patch_size: 30
    loader:
      batch_size: 8
      shuffle: false
```

The dataset constructor may use completely different argument names or accept different parameters for each split. The example uses YAML anchors to share the task lengths. Returned window lengths must match `task`. Model target and covariate dimensions are inferred from the first training batch and saved in the executed configuration and checkpoint. File paths in custom dataset arguments are interpreted by the dataset; the example uses paths relative to the repository root. All run and checkpoint paths are relative to the working directory unless absolute paths are specified.

### Normalization

Target normalization is handled centrally by the same module during training, validation, and evaluation. The custom dataset must not normalize `history` or `target` itself unless the configured mode is `none`.

```yaml
normalization:
  mode: window
  eps: 1.0e-06
```

| Mode | Statistics |
|---|---|
| `window` | Per sample and target channel, across historical time steps and nodes |
| `window_node` | Per sample, node, and target channel, across historical time steps |
| `global` | Per target channel, across valid historical observations from one pass through the training loader |
| `none` | No scaling |

For a sample, the same mean and standard deviation are used for its history and target. Missing observations are excluded from the statistics and replaced with zero in normalized space, with masks passed to the model. Standard deviations smaller than `eps` are replaced by one. For window modes, completely missing histories use mean zero and standard deviation one for the affected channel or node.

- `window` and `window_node` use only observations available at the forecast origin, independently for every sample. Future targets never determine the normalization statistics.
- `global` fits statistics once before training using only the training loader, then freezes them. The statistics describe the sampled historical windows: overlapping windows or repeated spatial patches contribute repeatedly. Global normalization requires at least one valid historical observation per target channel. Validation and test data never update the fitted statistics.
- Checkpoints store the normalization mode, epsilon, and fitted global statistics, when applicable. Resuming training restores these values without refitting. Evaluation loads them directly from the selected checkpoint; it does not load or fit the training dataset.
- Evaluation inverse-normalizes every stochastic forecast sample before computing metrics and plotting. Metrics and plots are therefore in the same units as the observations returned by the dataset.

Static and temporal covariates are not automatically normalized. The custom dataset defines their preprocessing. For datasets using other target transformations (for example, displacement increments rather than cumulative displacement), evaluation reports the target representation returned by the dataset; application-specific reconstruction is not automatic.

## Evaluation visualization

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

Evaluation creates two PNG files per selected window, up to `num_windows` available windows, under the evaluation directory's `plots/` subdirectory:

- `window_0000_prediction.png`: history, forecast mean, empirical prediction interval, and ground truth. Selected node/channel combinations are subplots in one figure. The time axis uses window steps 1 through L+H, with the forecast starting at L+1.
- `window_0000_graph_evolution.png`: the row-normalized initial graph at step 0 and the graph states after approximately 25%, 50%, 75%, and 100% of the full history and forecast sequence (L+H steps). The first stochastic forecast trajectory is used without averaging. The final graph includes the update from the final generated observation. All heatmaps share a color scale from zero to one. Snapshot steps are rounded to the nearest integer, with duplicates omitted for short sequences. For example, 20 total steps produce snapshots at 0, 5, 10, 15, and 20. Step indices are within each window, not dataset-wide timestamps.

For the low-level API, `sample_many(..., return_graphs=True)` returns graph states of the first trajectory per window in `result.graphs`, with shape `(B, L+H+1, N, N)`. The forecast sample tensor remains `(B, S, H, N, C)`.

Node indices are local to each dataset sample. Set `num_windows: 0` to disable plotting. The first windows in evaluation-loader order are selected; use `shuffle: false` for repeatable ordering. Each evaluation replaces its previously generated plot files.

Evaluation reports MAE, RMSE, MAPE, CRPS, prediction interval coverage, and mean interval width, averaged across windows. Missing targets are excluded, and MAPE also excludes zero targets. Valid zero targets are included in the remaining metrics.

## Source layout

```text
configs/              Training and evaluation configurations
examples/             Synthetic data generation
src/data_processing/  Custom dataset example and preprocessing utilities
src/models/            DGCDiff architecture and diffusion
src/training/          Training, data loading, and checkpoint management
src/evaluation/        Forecast metrics and visualization
train.py               Training entry point
evaluate.py            Evaluation entry point
```
