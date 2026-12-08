from dataclasses import replace

import torch


class Normalizer:
    def __init__(self, mode="window", eps=1e-6):
        if mode not in {"global", "window", "window_node", "none"}:
            raise ValueError(f"Unknown normalization mode: {mode}")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.mode = mode
        self.eps = float(eps)
        self.stats = None

    @staticmethod
    def _moments(values, mask, dims):
        dtype = torch.float32 if values.device.type == "mps" else torch.float64
        clean = torch.where(mask, values, 0).to(dtype)
        count = mask.sum(dim=dims, keepdim=True).to(dtype)
        mean = clean.sum(dim=dims, keepdim=True) / count.clamp_min(1)
        m2 = torch.where(mask, (clean - mean).square(), 0).sum(dim=dims, keepdim=True)
        return count, mean, m2

    def _scale(self, count, mean, m2):
        std = (m2 / count.clamp_min(1)).clamp_min(0).sqrt()
        std = torch.where((count > 0) & (std >= self.eps), std, 1)
        return mean, std

    def fit(self, batches):
        if self.mode != "global":
            return self
        count = mean = m2 = None
        for batch in batches:
            n, avg, ss = self._moments(batch.history, batch.history_mask, (0, 1, 2))
            if count is None:
                count, mean, m2 = n, avg, ss
                continue
            if n.shape != count.shape:
                raise ValueError("Target channel count differs between training batches")
            total = count + n
            delta = avg - mean
            m2 = m2 + ss + delta.square() * count * n / total.clamp_min(1)
            mean = mean + delta * n / total.clamp_min(1)
            count = total
        if count is None or (count == 0).any():
            raise ValueError("Global normalization requires observed training history in every target channel")
        mean, std = self._scale(count, mean, m2)
        self.stats = torch.stack((mean[0, 0], std[0, 0]), dim=-1).float().cpu()
        return self

    def for_batch(self, history, mask):
        if self.mode == "global":
            if self.stats is None:
                raise RuntimeError("Global normalizer has not been fitted")
            if self.stats.shape != (1, history.shape[-1], 2):
                raise ValueError("Global normalization statistics do not match target channels")
            return self.stats.to(history).unsqueeze(0).expand(history.shape[0], -1, -1, -1)
        if self.mode == "none":
            shape = (history.shape[0], 1, history.shape[-1])
            return torch.stack((history.new_zeros(shape), history.new_ones(shape)), dim=-1)
        dims = (1, 2) if self.mode == "window" else (1,)
        mean, std = self._scale(*self._moments(history, mask, dims))
        return torch.stack((mean[:, 0], std[:, 0]), dim=-1).to(history)

    @staticmethod
    def transform(values, mask, stats):
        mean, std = stats[..., 0].unsqueeze(1), stats[..., 1].unsqueeze(1)
        return torch.where(mask, (values - mean) / std, 0)

    def normalize(self, batch):
        stats = self.for_batch(batch.history, batch.history_mask)
        normalized = replace(
            batch,
            history=self.transform(batch.history, batch.history_mask, stats),
            target=self.transform(batch.target, batch.target_mask, stats),
        )
        return normalized, stats

    @staticmethod
    def inverse(values, stats):
        if values.ndim not in (4, 5) or values.shape[0] != stats.shape[0]:
            raise ValueError("Expected batched values or forecast samples matching statistics")
        mean, std = stats[..., 0], stats[..., 1]
        for _ in range(values.ndim - 3):
            mean, std = mean.unsqueeze(1), std.unsqueeze(1)
        return values * std + mean

    def state_dict(self):
        return {"mode": self.mode, "eps": self.eps, "stats": self.stats}

    @classmethod
    def from_state_dict(cls, state):
        normalizer = cls(state["mode"], state["eps"])
        normalizer.stats = state["stats"]
        if normalizer.mode == "global" and normalizer.stats is None:
            raise ValueError("Checkpoint is missing fitted global normalization statistics")
        return normalizer
