import torch
from torch import nn

from models.contract import ForecastContractMixin, LossOutput, SampleOutput
from models.gaussian_diffusion import GaussianDiffusion
from models.networks import (
    DynamicGraphEvolution, GraphAwareDenoiseNet, NodeWiseLSTMBlock, SpatialBlock,
)


class InputEncoder(nn.Module):
    def __init__(self, x_dim, hidden_dim, u_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, u_dim),
        )

    def forward(self, values):
        return self.net(values)


class DGCDiff(ForecastContractMixin, nn.Module):
    def __init__(
        self, x_dim, h_dim=128, u_dim=64, diff_dim=None, hidden_dim=128,
        diff_steps=50, dropout=0.1, context_len=12, horizon_decay=0.98,
        graph_state_dim=None, graph_attn_dim=32, graph_update_scale=1.0,
        num_graph_blocks=2, time_hidden_dim=32, static_dim=0,
        historical_dim=0, known_dim=0, clip_range=None, beta_end=0.1,
    ):
        super().__init__()
        if min(x_dim, context_len, h_dim, u_dim) < 1:
            raise ValueError("Model dimensions and context_len must be positive")
        if min(static_dim, historical_dim, known_dim) < 0:
            raise ValueError("Feature dimensions must be nonnegative")
        if not 0 < horizon_decay <= 1 or not 0 <= graph_update_scale <= 1:
            raise ValueError("Invalid horizon_decay or graph_update_scale")
        self.context_len = context_len
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.u_dim = u_dim
        self.static_dim = static_dim
        self.historical_dim = historical_dim
        self.known_dim = known_dim
        self.horizon_decay = horizon_decay
        graph_state_dim = graph_state_dim or h_dim
        self.input_encoder = InputEncoder(2 * x_dim, hidden_dim, u_dim, dropout)
        self.static_encoder = self._feature_encoder(static_dim, time_hidden_dim, u_dim, dropout)
        self.historical_encoder = self._feature_encoder(historical_dim, time_hidden_dim, u_dim, dropout)
        self.known_encoder = self._feature_encoder(known_dim, time_hidden_dim, u_dim, dropout)
        self.spatial_block = SpatialBlock(u_dim, h_dim, h_dim, h_dim, dropout)
        self.lstm = NodeWiseLSTMBlock(h_dim, h_dim, dropout)
        self.dynamic_graph_evolution = DynamicGraphEvolution(
            h_dim, u_dim, hidden_dim, graph_state_dim, graph_attn_dim,
            dropout, graph_update_scale,
        )
        state_dim = h_dim
        self.forecast_feature_proj = (
            nn.Linear(u_dim, state_dim, bias=False) if static_dim or known_dim else None
        )
        self.prior_mean = nn.Linear(state_dim, h_dim)
        self.prior_logvar = nn.Linear(state_dim, h_dim)
        self.posterior_x_encoder = nn.Linear(2 * x_dim, h_dim)
        self.enc_mean = nn.Linear(state_dim + h_dim, h_dim)
        self.enc_logvar = nn.Linear(state_dim + h_dim, h_dim)
        self.z_proj = nn.Sequential(nn.Linear(h_dim, h_dim), nn.Softplus())
        self.denoise_net = GraphAwareDenoiseNet(
            x_dim, h_dim, h_dim, diff_step_emb_dim=diff_dim or h_dim,
            dropout=dropout, num_graph_blocks=num_graph_blocks,
        )
        self.diffusion = GaussianDiffusion(
            self.denoise_net, beta_end=beta_end, diff_steps=diff_steps,
            clip_range=clip_range,
        )

    @staticmethod
    def _feature_encoder(dim, hidden, output, dropout):
        if dim == 0:
            return None
        return nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, output),
        )

    @staticmethod
    def _masked_values(values, mask):
        valid = torch.isfinite(values)
        if mask is not None:
            if mask.shape != values.shape:
                raise ValueError("Mask must match observation shape")
            valid = valid & mask.bool()
        return torch.where(valid, values, 0.0), valid

    def _prepare(self, history, horizon, adjacency, static_features,
                 historical_features, known_features, history_mask):
        if history.ndim != 4 or history.shape[1] != self.context_len or history.shape[-1] != self.x_dim:
            raise ValueError("history must have shape (B, context_len, N, x_dim)")
        if horizon < 1 or history.shape[2] < 1:
            raise ValueError("horizon and node count must be positive")
        batch, length, nodes, _ = history.shape
        history, mask = self._masked_values(history, history_mask)
        if adjacency is None:
            raise ValueError("adjacency is required")
        adjacency = adjacency.to(history)
        if adjacency.ndim == 2:
            adjacency = adjacency.unsqueeze(0).expand(batch, -1, -1)
        if adjacency.shape != (batch, nodes, nodes):
            raise ValueError("adjacency must have shape (N, N) or (B, N, N)")
        if not torch.isfinite(adjacency).all() or (adjacency < 0).any():
            raise ValueError("adjacency must be finite and nonnegative")
        adjacency = adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1e-6)
        static = self._encode_features(
            static_features, self.static_encoder, (batch, nodes, self.static_dim), history,
        )
        historical = self._encode_features(
            historical_features, self.historical_encoder,
            (batch, length, nodes, self.historical_dim), history,
        )
        known = self._encode_features(
            known_features, self.known_encoder,
            (batch, length + horizon, nodes, self.known_dim), history,
        )
        return history, mask, adjacency, static, historical, known

    def _encode_features(self, values, encoder, shape, reference):
        if values is None:
            if encoder is not None:
                raise ValueError(f"Missing configured features with shape {shape}")
            return reference.new_zeros((*shape[:-1], self.u_dim))
        if values.shape != shape:
            raise ValueError(f"Expected feature shape {shape}, received {tuple(values.shape)}")
        if encoder is None:
            return reference.new_zeros((*shape[:-1], self.u_dim))
        if not torch.isfinite(values).all():
            raise ValueError("Covariates must be finite; impute missing covariates before use")
        return encoder(values.to(reference))

    def _initial_state(self, history, adjacency):
        batch, _, nodes, _ = history.shape
        args = (batch, nodes, history.device, history.dtype)
        hidden, cell = self.lstm.init_states(*args)
        graph = history.new_zeros(batch, nodes, self.dynamic_graph_evolution.graph_state_dim)
        return hidden, cell, adjacency, graph

    def _step(self, state, values, mask, features):
        hidden, cell, adjacency, graph_state = state
        inputs = self.input_encoder(torch.cat((values, mask.to(values)), dim=-1)) + features
        spatial = self.spatial_block(inputs, hidden, adjacency)
        hidden, cell = self.lstm(spatial, hidden, cell)
        adjacency, graph_state = self.dynamic_graph_evolution(hidden, inputs, adjacency, graph_state)
        return hidden, cell, adjacency, graph_state

    def _encode_history(self, history, mask, adjacency, static, historical, known,
                        graphs=None):
        state = self._initial_state(history, adjacency)
        if graphs is not None:
            graphs.append(state[2])
        for step in range(history.shape[1]):
            state = self._step(
                state, history[:, step], mask[:, step],
                static + historical[:, step] + known[:, step],
            )
            if graphs is not None:
                graphs.append(state[2])
        return state

    def _condition(self, state, features):
        hidden = state[0]
        if self.forecast_feature_proj is not None:
            hidden = hidden + self.forecast_feature_proj(features)
        return hidden

    @staticmethod
    def _stabilize_logvar(logvar):
        return torch.nan_to_num(logvar, nan=0, posinf=10, neginf=-10).clamp(-10, 10)

    def _prior(self, state):
        return self.prior_mean(state), self._stabilize_logvar(self.prior_logvar(state))

    def _posterior(self, state, target, mask):
        encoded = self.posterior_x_encoder(torch.cat((target, mask.to(target)), dim=-1))
        combined = torch.cat((state, encoded), dim=-1)
        return self.enc_mean(combined), self._stabilize_logvar(self.enc_logvar(combined))

    def _sample_latent(self, mean, logvar):
        return self.z_proj(mean + torch.randn_like(mean) * (0.5 * logvar).exp().clamp_min(1e-6))

    @staticmethod
    def _kld(mean_1, logvar_1, mean_2, logvar_2, mask):
        kld = (logvar_2 - logvar_1) / 2
        kld = kld + (logvar_1.exp() + (mean_1 - mean_2).square()) / (2 * logvar_2.exp()) - 0.5
        valid = mask.any(dim=-1, keepdim=True).expand_as(kld)
        return (kld * valid).sum() / valid.sum().clamp_min(1)

    def forward(self, history, target, adjacency, static_features=None,
                historical_features=None, known_features=None, history_mask=None,
                target_mask=None, kld_weight=0.0, rec_weight=1.0):
        if target.ndim != 4 or target.shape[0] != history.shape[0] or target.shape[2:] != history.shape[2:]:
            raise ValueError("target must have shape (B, H, N, C) matching history")
        horizon = target.shape[1]
        history, mask, adjacency, static, historical, known = self._prepare(
            history, horizon, adjacency, static_features, historical_features,
            known_features, history_mask,
        )
        target, target_mask = self._masked_values(target, target_mask)
        state = self._encode_history(history, mask, adjacency, static, historical, known)
        kld = history.new_zeros(())
        pred_loss = history.new_zeros(())
        weight_sum = history.new_zeros(())
        valid_steps = history.new_zeros(())
        for step in range(horizon):
            features = static + known[:, self.context_len + step]
            hidden = self._condition(state, features)
            truth, valid = target[:, step], target_mask[:, step]
            prior = self._prior(hidden)
            posterior = self._posterior(hidden, truth, valid)
            kld = kld + self._kld(*posterior, *prior, valid)
            posterior_loss = self.diffusion.loss(truth, self._sample_latent(*posterior), state[2], valid)
            prior_loss = self.diffusion.loss(truth, self._sample_latent(*prior), state[2], valid)
            weight = self.horizon_decay ** step
            pred_loss = pred_loss + weight * (0.2 * posterior_loss + 0.8 * prior_loss)
            active = valid.any().to(history)
            weight_sum = weight_sum + weight * active
            valid_steps = valid_steps + active
            if step + 1 < horizon:
                state = self._step(state, truth, valid, features)
        decoder_loss = pred_loss / weight_sum.clamp_min(1e-6)
        kld_loss = kld / valid_steps.clamp_min(1)
        loss = rec_weight * decoder_loss + kld_weight * kld_loss
        return LossOutput(loss, {"loss": loss.detach(), "kl": kld_loss.detach(), "decoder": decoder_loss.detach()})

    def _rollout(self, state, static, known, horizon, sample_shape, graph_stride=None):
        predictions, graphs = [], []
        for step in range(horizon):
            features = static + known[:, self.context_len + step]
            prior = self._prior(self._condition(state, features))
            prediction = self.diffusion.sample(
                sample_shape, self._sample_latent(*prior), state[2],
            )
            predictions.append(prediction)
            if step + 1 < horizon:
                state = self._step(
                    state, prediction, torch.ones_like(prediction, dtype=torch.bool), features,
                )
                if graph_stride is not None:
                    graphs.append(state[2][::graph_stride].clone())
            elif graph_stride is not None:
                selected = prediction[::graph_stride]
                final_state = self._step(
                    tuple(value[::graph_stride] for value in state), selected,
                    torch.ones_like(selected, dtype=torch.bool), features[::graph_stride],
                )
                graphs.append(final_state[2])
        return SampleOutput(
            torch.stack(predictions, dim=1),
            torch.stack(graphs, dim=1) if graph_stride is not None else None,
        )

    @torch.no_grad()
    def sample_many(self, history, horizon, adjacency, static_features=None,
                    historical_features=None, known_features=None, history_mask=None,
                    num_samples=100, sample_batch_size=None, return_graphs=False):
        if self.training:
            raise RuntimeError("Call model.eval() before sampling")
        if num_samples < 1 or (sample_batch_size is not None and sample_batch_size < 1):
            raise ValueError("Sample counts must be positive")
        history, mask, adjacency, static, historical, known = self._prepare(
            history, horizon, adjacency, static_features, historical_features,
            known_features, history_mask,
        )
        graphs = [] if return_graphs else None
        state = self._encode_history(history, mask, adjacency, static, historical, known, graphs)
        batch, _, nodes, channels = history.shape
        chunk_size = sample_batch_size or num_samples
        samples = []
        for start in range(0, num_samples, chunk_size):
            count = min(chunk_size, num_samples - start)
            expanded = tuple(value.repeat_interleave(count, dim=0) for value in state)
            result = self._rollout(
                expanded, static.repeat_interleave(count, dim=0),
                known.repeat_interleave(count, dim=0), horizon,
                (batch * count, nodes, channels),
                graph_stride=count if return_graphs and start == 0 else None,
            )
            samples.append(result.samples.reshape(batch, count, horizon, nodes, channels))
            if result.graphs is not None:
                graphs.extend(result.graphs.unbind(dim=1))
        return SampleOutput(
            torch.cat(samples, dim=1),
            torch.stack(graphs, dim=1) if return_graphs else None,
        )

    @torch.no_grad()
    def sample(self, history, horizon, adjacency, static_features=None,
               historical_features=None, known_features=None, history_mask=None):
        history, mask, adjacency, static, historical, known = self._prepare(
            history, horizon, adjacency, static_features, historical_features,
            known_features, history_mask,
        )
        state = self._encode_history(history, mask, adjacency, static, historical, known)
        return self._rollout(state, static, known, horizon, history[:, 0].shape)
