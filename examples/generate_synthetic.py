from pathlib import Path

import numpy as np


def main():
    output = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    t, n = 56, 5

    coordinates = rng.uniform(0, 1, (n, 2)).astype(np.float32)
    phase = np.arange(t)[:, None] / 6 + coordinates[None, :, 0]
    values = np.stack((np.sin(phase), 3 * np.cos(phase)), axis=-1)
    values = (values + rng.normal(0, 0.1, values.shape)).astype(np.float32)
    values[4, 2, 0] = np.nan
    values[46, 1, 1] = 0
    mask = np.ones_like(values, dtype=bool)
    mask[48, 3, 0] = False

    arrays = {
        "values": values,
        "static": coordinates,
        "historical": rng.normal(size=(t, n, 1)).astype(np.float32),
        "known": np.stack((np.sin(np.arange(t) / 6), np.cos(np.arange(t) / 6)),
                          axis=-1).astype(np.float32),
        "mask": mask,
    }
    descriptions = {
        "values": "Two sinusoidal target variables with Gaussian noise",
        "static": "Two-dimensional spatial coordinates per node",
        "historical": "One random historical feature per node and time step",
        "known": "Two periodic temporal features shared across nodes",
        "mask": "Boolean observation validity mask",
    }
    print("\nSynthetic dataset")
    print("=" * 72)
    print(f"Time steps: {t}")
    print(f"Nodes: {n}")
    print(f"Missing observations: {(~np.isfinite(values) | ~mask).sum()}")
    print(f"Output directory: {output}")
    for name, array in arrays.items():
        path = output / f"{name}.npy"
        np.save(path, array)
        print(f"\n{path.name}\n  Shape: {array.shape}\n  Data type: {array.dtype}")
        print(f"  Description: {descriptions[name]}")
    print("\nInitial adjacency matrices are constructed by SyntheticDataset for each node set.")


if __name__ == "__main__":
    main()
