import importlib
import math
import random
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass
class ForecastBatch:
    history: torch.Tensor
    target: torch.Tensor
    adjacency: torch.Tensor
    static_features: torch.Tensor | None = None
    historical_features: torch.Tensor | None = None
    known_features: torch.Tensor | None = None
    history_mask: torch.Tensor | None = None
    target_mask: torch.Tensor | None = None

    @classmethod
    def from_dataset(cls, tensors, device, task=None):
        required = {"history", "target", "adjacency"}
        allowed = {field.name for field in fields(cls)}
        if not isinstance(tensors, dict):
            raise TypeError("Dataset must return a dictionary of tensors or arrays")
        missing = required - tensors.keys()
        unknown = tensors.keys() - allowed
        if missing or unknown:
            raise ValueError(f"Invalid dataset fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
        data = {
            key: torch.as_tensor(value).to(
                device=device, dtype=torch.bool if key.endswith("_mask") else torch.float32,
                non_blocking=True,
            )
            for key, value in tensors.items() if value is not None
        }
        if not required <= data.keys():
            raise ValueError("History, target and adjacency cannot be None")
        batch = cls(**data)
        batch.validate(task)
        for key in ("history", "target"):
            values = getattr(batch, key)
            mask = getattr(batch, f"{key}_mask")
            valid = torch.isfinite(values)
            if mask is not None:
                valid = valid & mask
            setattr(batch, f"{key}_mask", valid)
        return batch

    def validate(self, task=None):
        if self.history.ndim != 4 or min(self.history.shape) < 1:
            raise ValueError("Batched history must have shape (B, L, N, C)")
        b, length, n, c = self.history.shape
        if self.target.ndim != 4 or self.target.shape[0] != b or self.target.shape[2:] != (n, c):
            raise ValueError("Batched target must have shape (B, H, N, C) matching history")
        horizon = self.target.shape[1]
        if horizon < 1:
            raise ValueError("Target horizon must be positive")
        if task is not None and (length != int(task["context_length"]) or horizon != int(task["horizon"])):
            raise ValueError("Dataset history and target lengths must match task.context_length and task.horizon")
        if self.adjacency.shape != (b, n, n):
            raise ValueError("Batched adjacency must have shape (B, N, N)")
        if not torch.isfinite(self.adjacency).all() or (self.adjacency < 0).any() or (self.adjacency > 1).any():
            raise ValueError("Adjacency weights must be finite and in [0, 1]")
        for name, shape in (
            ("history_mask", self.history.shape), ("target_mask", self.target.shape),
        ):
            value = getattr(self, name)
            if value is not None and value.shape != shape:
                raise ValueError(f"{name} must match its observation tensor")
        for name, prefix in (
            ("static_features", (b, n)),
            ("historical_features", (b, length, n)),
            ("known_features", (b, length + horizon, n)),
        ):
            value = getattr(self, name)
            if value is not None and (value.ndim != len(prefix) + 1 or value.shape[:-1] != prefix or not torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite and have shape {prefix} + (F,)")

    def dimensions(self):
        return {
            "x_dim": self.history.shape[-1],
            "static_dim": 0 if self.static_features is None else self.static_features.shape[-1],
            "historical_dim": 0 if self.historical_features is None else self.historical_features.shape[-1],
            "known_dim": 0 if self.known_features is None else self.known_features.shape[-1],
        }

    def model_inputs(self):
        return {key: getattr(self, key) for key in (
            "history", "adjacency", "static_features", "historical_features",
            "known_features", "history_mask",
        )}

    def training_inputs(self):
        return {**self.model_inputs(), "target": self.target, "target_mask": self.target_mask}


class RunningMetrics:
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, values, weight=1):
        for name, value in values.items():
            if value is None:
                continue
            scalar = float(torch.as_tensor(value).detach().mean().cpu())
            if not math.isfinite(scalar):
                raise ValueError(f"Nonfinite metric: {name}")
            self.sums[name] = self.sums.get(name, 0.0) + scalar * weight
            self.counts[name] = self.counts.get(name, 0) + weight

    def result(self):
        return {name: total / self.counts[name] for name, total in self.sums.items()}


def construct(spec, **injected):
    module_name, class_name = spec["target"].rsplit(".", 1)
    constructor = getattr(importlib.import_module(module_name), class_name)
    return constructor(**{**(spec.get("parameters") or {}), **injected})


def resolve_model_spec(spec, task, batch):
    parameters = dict(spec.get("parameters") or {})
    dimensions = {**batch.dimensions(), "context_len": int(task["context_length"])}
    for key, value in dimensions.items():
        if key in parameters and parameters[key] != value:
            raise ValueError(f"Model {key} does not match dataset")
        parameters[key] = value
    return {"target": spec["target"], "parameters": parameters}


def build_model(spec, device):
    return construct(spec).to(device)


def build_loader(spec):
    dataset = construct(spec["dataset"])
    loader = DataLoader(dataset, **dict(spec.get("loader") or {}))
    if len(loader) == 0:
        raise ValueError("Dataset or loader is empty")
    return loader


def choose_device(requested="auto"):
    if requested in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
