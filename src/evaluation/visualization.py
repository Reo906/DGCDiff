import math

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch


def _indices(indices, size, name):
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError(f"{name} must be a nonempty list of indices")
    if any(type(index) is not int or not 0 <= index < size for index in indices):
        raise ValueError(f"{name} must contain indices between 0 and {size - 1}")
    return list(dict.fromkeys(indices))


def plot_distribution(
    history,
    truth,
    samples,
    path,
    interval=0.9,
    node_indices=(0,),
    channel_indices=(0,),
):
    _, nodes, channels = history.shape
    node_indices = _indices(node_indices, nodes, "node_indices")
    channel_indices = _indices(channel_indices, channels, "channel_indices")

    pairs = [
        (node, channel)
        for node in node_indices
        for channel in channel_indices
    ]

    cols = min(2, len(pairs))
    rows = math.ceil(len(pairs) / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(7 * cols, 3.5 * rows),
        squeeze=False,
        layout="constrained",
    )

    tail = (1 - interval) / 2
    lower, upper = torch.quantile(
        samples,
        samples.new_tensor([tail, 1 - tail]),
        dim=0,
    )
    mean = samples.mean(dim=0)

    context_length = history.shape[0]
    past = np.arange(1, context_length + 1)
    future = np.arange(
        context_length + 1,
        context_length + truth.shape[0] + 1,
    )

    for ax, (node, channel) in zip(axes.flat, pairs):
        history_values = history[:, node, channel].numpy()
        mean_values = mean[:, node, channel].numpy()
        lower_values = lower[:, node, channel].numpy()
        upper_values = upper[:, node, channel].numpy()
        truth_values = truth[:, node, channel].numpy()

        ax.plot(
            past,
            history_values,
            color="0.3",
            label="History",
        )

        valid = np.flatnonzero(np.isfinite(history_values))
        plot_steps = future

        if valid.size:
            anchor = valid[-1]
            anchor_value = history_values[anchor]

            plot_steps = np.r_[past[anchor], future]
            mean_values = np.r_[anchor_value, mean_values]
            lower_values = np.r_[anchor_value, lower_values]
            upper_values = np.r_[anchor_value, upper_values]
            truth_values = np.r_[anchor_value, truth_values]

        ax.fill_between(
            plot_steps,
            lower_values,
            upper_values,
            color="tab:blue",
            alpha=0.2,
            label=f"{interval:.0%} prediction interval",
        )

        ax.plot(
            plot_steps,
            mean_values,
            color="tab:blue",
            label="Forecast mean",
        )

        ax.plot(
            plot_steps,
            truth_values,
            color="tab:orange",
            linestyle="--",
            label="Observed future",
        )

        ax.axvline(
            context_length,
            color="0.5",
            linestyle=":",
            linewidth=1,
        )

        ax.set(
            title=f"Node {node}, channel {channel}",
            xlabel="Time step",
            ylabel="Value",
        )

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="best")

    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)

    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_graph_evolution(graphs, path):
    total_steps = graphs.shape[0] - 1

    steps = np.unique(
        np.rint(np.linspace(0, total_steps, 5)).astype(int)
    )

    fig, axes = plt.subplots(
        1,
        len(steps),
        figsize=(3 * len(steps) + 0.5, 3.5),
        squeeze=False,
        layout="constrained",
    )

    for ax, step in zip(axes[0], steps):
        image = ax.imshow(
            graphs[step].numpy(),
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        ax.set(
            title="Step 0 (initial)" if step == 0 else f"Step {step}",
            xlabel="Source node",
        )

        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=6, integer=True)
        )
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=6, integer=True)
        )

    axes[0, 0].set_ylabel("Receiving node")

    fig.colorbar(
        image,
        ax=axes[0].tolist(),
        label="Edge weight",
        shrink=0.8,
    )

    fig.suptitle("Graph evolution (first forecast trajectory)")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)