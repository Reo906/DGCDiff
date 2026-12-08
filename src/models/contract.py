from dataclasses import dataclass

import torch


@dataclass
class LossOutput:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


@dataclass
class SampleOutput:
    samples: torch.Tensor
    graphs: torch.Tensor | None = None


class ForecastContractMixin:
    @torch.no_grad()
    def predict(self, batch, context_length=None, horizon=None):
        if context_length is not None and context_length != batch.history.shape[1]:
            raise ValueError("context_length does not match the batch")
        return self.sample(
            **batch.model_inputs(),
            horizon=horizon if horizon is not None else batch.target.shape[1],
        )

    @torch.no_grad()
    def predict_many(self, batch, num_samples, horizon=None, sample_batch_size=None,
                     return_graphs=False):
        return self.sample_many(
            **batch.model_inputs(),
            horizon=horizon if horizon is not None else batch.target.shape[1],
            num_samples=num_samples, sample_batch_size=sample_batch_size,
            return_graphs=return_graphs,
        )
