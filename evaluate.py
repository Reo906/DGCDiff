import argparse
import csv
import json
import re
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_processing.normalization import Normalizer
from evaluation.metrics import compute_metrics
from training.checkpoints import load
from training.config import load_config
from training.core import ForecastBatch, RunningMetrics, build_loader, build_model, choose_device, seed_all


def evaluate(config, checkpoint_path=None):
    task = config["task"]
    settings = config["evaluation"]
    seed_all(int(settings.get("seed", config["experiment"]["seed"])))
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    state = load(checkpoint_path or settings["checkpoint"])
    model = build_model(state["model_spec"], device)
    if int(task["context_length"]) != model.context_len:
        raise ValueError("Evaluation context length must match the checkpoint")
    model.load_state_dict(state["model"])
    model.eval()
    normalizer = Normalizer.from_state_dict(state["normalization"])
    if "normalization" in config:
        requested = Normalizer(**config["normalization"])
        if (requested.mode, requested.eps) != (normalizer.mode, normalizer.eps):
            raise ValueError("Evaluation normalization must match the checkpoint")
    loader = build_loader(config["data"][settings.get("split", "test")])
    sample_count = int(settings.get("num_samples", 100))
    interval = float(settings.get("interval", 0.9))
    if sample_count < 1 or not 0 < interval < 1:
        raise ValueError("num_samples must be positive and interval must be in (0, 1)")
    output = Path(settings.get("output_dir", "runs/evaluation"))
    output.mkdir(parents=True, exist_ok=True)
    vis = settings.get("visualization") or {}
    num_windows = int(vis.get("num_windows", 0)) if vis.get("enabled", True) else 0
    if num_windows < 0:
        raise ValueError("visualization.num_windows must be nonnegative")
    plots = output / "plots"
    generated_plots = set()
    if num_windows:
        import matplotlib

        matplotlib.use("Agg")
        from evaluation.visualization import plot_distribution, plot_graph_evolution

        plots.mkdir(exist_ok=True)
    aggregate = RunningMetrics()
    rows = []
    with torch.inference_mode():
        for tensors in tqdm(loader, desc="Evaluate", leave=False):
            raw = ForecastBatch.from_dataset(tensors, device, task)
            batch, stats = normalizer.normalize(raw)
            result = model.predict_many(
                batch, num_samples=sample_count,
                sample_batch_size=settings.get("sample_batch_size"),
                return_graphs=len(rows) < num_windows,
            )
            predictions = normalizer.inverse(result.samples, stats).cpu()
            for index in range(raw.history.shape[0]):
                window = len(rows)
                truth = raw.target[index].cpu()
                mask = raw.target_mask[index].cpu()
                samples = predictions[index]
                scores = compute_metrics(samples, truth, mask=mask, interval=interval)
                aggregate.add(scores)
                if window < num_windows:
                    history = raw.history[index].cpu().masked_fill(~raw.history_mask[index].cpu(), float("nan"))
                    observed = truth.masked_fill(~mask, float("nan"))
                    prefix = f"window_{window:04d}"
                    prediction_path = plots / f"{prefix}_prediction.png"
                    graph_path = plots / f"{prefix}_graph_evolution.png"
                    plot_distribution(
                        history, observed, samples, prediction_path, interval,
                        vis.get("node_indices", [0]), vis.get("channel_indices", [0]),
                    )
                    plot_graph_evolution(
                        result.graphs[index].cpu(), graph_path,
                    )
                    generated_plots.update((prediction_path.name, graph_path.name))
                rows.append({"window_index": window, **scores})
    with (output / "per_window.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"n_windows": len(rows), "metrics": aggregate.result()}
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if plots.is_dir():
        pattern = r"window_\d+_(prediction|graph_evolution|graph_initial|graph_final|node_\d+_channel_\d+)\.png"
        for path in plots.iterdir():
            if path.is_file() and re.fullmatch(pattern, path.name) and path.name not in generated_plots:
                path.unlink()
    if num_windows:
        print(f"Saved {len(generated_plots)} plots to {plots}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    evaluate(load_config(args.config), checkpoint_path=args.checkpoint)
