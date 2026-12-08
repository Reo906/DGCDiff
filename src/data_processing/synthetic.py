from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    def __init__(self, data_path, context_length, horizon, start_index, end_index,
                 patch_size=3, temporal_stride=3, sigma=0.3):
        path = Path(data_path)
        self.values = np.load(path / "values.npy", allow_pickle=False)
        self.static = np.load(path / "static.npy", allow_pickle=False)
        self.historical = np.load(path / "historical.npy", allow_pickle=False)
        self.known = np.load(path / "known.npy", allow_pickle=False)
        self.mask = np.load(path / "mask.npy", allow_pickle=False)
        self.context_length = int(context_length)
        self.horizon = int(horizon)
        self.sigma = float(sigma)
        total, nodes, _ = self.values.shape
        if not 1 <= patch_size <= nodes or self.sigma <= 0:
            raise ValueError("Invalid patch_size or sigma")
        if min(self.context_length, self.horizon, temporal_stride) < 1:
            raise ValueError("Context length, horizon, and stride must be positive")
        if not 0 <= start_index < end_index <= total:
            raise ValueError("Invalid time split")
        distance = np.linalg.norm(self.static[:, None] - self.static[None, :], axis=-1)
        self.patches = np.argsort(distance, axis=1)[:, :patch_size]
        self.starts = np.arange(start_index, end_index - self.context_length - self.horizon + 1,
                                temporal_stride)
        if not len(self.starts):
            raise ValueError("Split is shorter than one complete window")

    def __len__(self):
        return len(self.starts) * len(self.patches)

    def __getitem__(self, index):
        start = int(self.starts[index // len(self.patches)])
        nodes = self.patches[index % len(self.patches)]
        middle = start + self.context_length
        end = middle + self.horizon
        static = self.static[nodes]
        distance = np.linalg.norm(static[:, None] - static[None, :], axis=-1)
        adjacency = np.exp(-distance**2 / (2 * self.sigma**2)).astype(np.float32)
        known = np.broadcast_to(self.known[start:end, None, :], (end - start, len(nodes), self.known.shape[-1]))
        sample = {
            "history": self.values[start:middle, nodes],
            "target": self.values[middle:end, nodes],
            "adjacency": adjacency,
            "static_features": static,
            "historical_features": self.historical[start:middle, nodes],
            "known_features": known,
            "history_mask": self.mask[start:middle, nodes],
            "target_mask": self.mask[middle:end, nodes],
        }
        return {key: torch.from_numpy(np.array(value, copy=True)) for key, value in sample.items()}
