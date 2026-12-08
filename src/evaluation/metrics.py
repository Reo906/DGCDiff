import torch


def compute_metrics(pred, truth, *, mask=None, interval=0.9):
    if pred.ndim != truth.ndim + 1 or pred.shape[1:] != truth.shape or pred.shape[0] < 1:
        raise ValueError("Predictions must have shape (S, H, N, C) matching truth")
    if not 0 < interval < 1:
        raise ValueError("interval must be between zero and one")
    valid = torch.isfinite(truth)
    if mask is not None:
        if mask.shape != truth.shape:
            raise ValueError("Mask must match truth")
        valid &= mask.bool()
    percentage = round(interval * 100)
    keys = ("MAE", "RMSE", "MAPE", "CRPS", f"PICP_{percentage}", f"MPIW_{percentage}")
    if not valid.any():
        return dict.fromkeys(keys)
    samples = pred[:, valid]
    observed = truth[valid]
    if not torch.isfinite(samples).all():
        raise ValueError("Nonfinite forecast samples")
    error = samples.mean(dim=0) - observed
    count = samples.shape[0]
    sorted_samples = samples.sort(dim=0).values
    ranks = torch.arange(1, count + 1, device=pred.device, dtype=pred.dtype)
    half_pairwise = ((2 * ranks - count - 1)[:, None] * sorted_samples).sum(dim=0) / count**2
    crps = (samples - observed).abs().mean(dim=0) - half_pairwise
    tail = (1 - interval) / 2
    lower, upper = torch.quantile(samples, samples.new_tensor([tail, 1 - tail]), dim=0)
    nonzero = observed != 0
    mape = (error[nonzero].abs() / observed[nonzero].abs()).mean().mul(100).item() if nonzero.any() else None
    return {
        "MAE": error.abs().mean().item(), "RMSE": error.square().mean().sqrt().item(),
        "MAPE": mape, "CRPS": crps.clamp_min(0).mean().item(),
        f"PICP_{percentage}": ((observed >= lower) & (observed <= upper)).float().mean().item(),
        f"MPIW_{percentage}": (upper - lower).mean().item(),
    }
