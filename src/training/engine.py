import json
from copy import deepcopy
from pathlib import Path

from tqdm.auto import tqdm

from data_processing.normalization import Normalizer

from . import checkpoints
from .config import save_config
from .core import (
    ForecastBatch, build_loader, build_model, choose_device, construct,
    resolve_model_spec, seed_all,
)
from .loops import run_epoch


def run(config):
    config = deepcopy(config)
    seed = int(config["experiment"]["seed"])
    seed_all(seed)
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    task = config["task"]
    train_loader = build_loader(config["data"]["train"])
    val_loader = build_loader(config["data"]["validation"])
    first = ForecastBatch.from_dataset(next(iter(train_loader)), "cpu", task)
    model_spec = resolve_model_spec(config["model"], task, first)
    config["model"] = model_spec
    normalizer = Normalizer(**(config.get("normalization") or {}))
    config["normalization"] = {"mode": normalizer.mode, "eps": normalizer.eps}
    settings = config["checkpoint"]
    resume = checkpoints.load(settings["resume_from"]) if settings.get("resume_from") else None
    if resume is not None:
        if resume["model_spec"] != model_spec:
            raise ValueError("Model configuration differs from the resume checkpoint")
        restored = Normalizer.from_state_dict(resume["normalization"])
        if (restored.mode, restored.eps) != (normalizer.mode, normalizer.eps):
            raise ValueError("Normalization configuration differs from the resume checkpoint")
        normalizer = restored
    elif normalizer.mode == "global":
        normalizer.fit(
            ForecastBatch.from_dataset(tensors, "cpu", task)
            for tensors in tqdm(train_loader, desc="Fit normalization", leave=False)
        )
    seed_all(seed)
    model = build_model(model_spec, device)
    objective = dict(config.get("objective", {}).get("parameters") or {})
    output_dir = Path(settings.get("directory", "runs/default")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    optimizer = construct(config["optimizer"], params=model.parameters())
    scheduler = construct(config["scheduler"], optimizer=optimizer)
    start_epoch, best = (
        checkpoints.restore(resume, model, optimizer, scheduler)
        if resume is not None else (0, float("inf"))
    )
    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        results = {}
        for split, loader in (("train", train_loader), ("val", val_loader)):
            metrics = run_epoch(
                model, loader, device, task, normalizer, objective,
                optimizer=optimizer if split == "train" else None,
                gradient_clipping=config["training"].get("gradient_clipping", 1.0),
                description=f"{split} {epoch + 1}",
            )
            results.update({f"{split}/{key}": value for key, value in metrics.items()})
        current = results["val/loss"]
        improved = current < best
        if improved:
            best = current
        scheduler.step(current)
        summary = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"], **results}
        with (output_dir / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(summary) + "\n")
        print(json.dumps(summary))
        args = (model, optimizer, scheduler, epoch, best, model_spec, normalizer)
        checkpoints.save(output_dir / "latest.pth", *args)
        if improved:
            checkpoints.save(output_dir / "best.pth", *args)
    return output_dir
