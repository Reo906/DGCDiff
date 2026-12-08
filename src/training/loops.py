import torch
from tqdm.auto import tqdm

from .core import ForecastBatch, RunningMetrics


def run_epoch(model, loader, device, task, normalizer, objective, optimizer=None,
              gradient_clipping=1.0, description=None):
    training = optimizer is not None
    model.train(training)
    metrics = RunningMetrics()
    batches = tqdm(loader, desc=description, leave=False) if description else loader
    for tensors in batches:
        raw = ForecastBatch.from_dataset(tensors, device, task)
        if not raw.target_mask.any():
            continue
        batch, _ = normalizer.normalize(raw)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(**batch.training_inputs(), **objective)
            loss = output.loss.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training or validation loss")
            if training:
                loss.backward()
                if gradient_clipping is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
        metrics.add(output.metrics, weight=batch.history.shape[0])
    if not metrics.counts:
        raise ValueError("No observed targets in dataset")
    return metrics.result()
