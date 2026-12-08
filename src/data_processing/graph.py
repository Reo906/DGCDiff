import numpy as np


def build_graph(num_nodes, method="identity", adjacency=None, coordinates=None,
                values=None, mask=None, k=8, sigma=None, threshold=0.0,
                self_loops=True):
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive")
    n = num_nodes
    if method == "provided":
        if adjacency is None:
            raise ValueError("A provided graph requires adjacency")
        graph = np.asarray(adjacency, dtype=np.float32).copy()
    elif method == "identity":
        graph = np.eye(n, dtype=np.float32)
    elif method == "fully_connected":
        graph = np.ones((n, n), dtype=np.float32)
    elif method in {"knn", "distance"}:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[0] != n or not np.isfinite(coordinates).all():
            raise ValueError("Coordinates must have shape (N, D) and be finite")
        distance = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
        if method == "knn":
            if k < 1:
                raise ValueError("k must be positive")
            np.fill_diagonal(distance, np.inf)
            nearest = np.argsort(distance, axis=1)[:, :min(k, n - 1)]
            graph = np.zeros((n, n), dtype=np.float32)
            graph[np.arange(n)[:, None], nearest] = 1
        else:
            positive = distance[distance > 0]
            scale = sigma if sigma is not None else (np.median(positive) if positive.size else 1.0)
            if scale <= 0:
                raise ValueError("sigma must be positive")
            graph = np.exp(-0.5 * (distance / scale) ** 2)
    elif method == "correlation":
        if values is None or mask is None:
            raise ValueError("Correlation graph requires training observations and masks")
        if values.shape != mask.shape or values.ndim != 3 or values.shape[1] != n:
            raise ValueError("Correlation observations must have shape (T, N, C)")
        count = mask.sum(axis=0, keepdims=True)
        mean = np.where(mask, values, 0).sum(axis=0, keepdims=True) / np.maximum(count, 1)
        centered = np.where(mask, values - mean, 0)
        std = np.sqrt((centered ** 2).sum(axis=0, keepdims=True))
        standardized = centered / np.maximum(std, 1e-8)
        vectors = standardized.transpose(1, 0, 2).reshape(n, -1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-8)
        graph = np.abs(vectors @ vectors.T)
    else:
        raise ValueError(f"Unknown graph method: {method}")
    if graph.shape != (n, n) or not np.isfinite(graph).all() or (graph < 0).any():
        raise ValueError("Graph must be a finite nonnegative (N, N) matrix")
    graph[graph < threshold] = 0
    if method != "provided":
        np.fill_diagonal(graph, 1 if self_loops else 0)
    elif not self_loops:
        np.fill_diagonal(graph, 0)
    return (graph / np.maximum(graph.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)
