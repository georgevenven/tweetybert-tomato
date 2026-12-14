"""Cluster one bird's frame embeddings or an existing UMAP with ToMATo."""
import argparse
from pathlib import Path

import numpy as np
from gudhi.clustering.tomato import Tomato
from scipy.spatial import cKDTree


def project(embeddings, *, dimensions=2, benchmark_sample=False):
    """Return UMAP coordinates and the original row number of each point."""
    from umap import UMAP

    if benchmark_sample:
        embeddings = embeddings[:111_000]
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or len(x) < 5 or not np.isfinite(x).all():
        raise ValueError("Expected a finite frames × features matrix with at least five frames.")
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    index = np.arange(len(x))
    if benchmark_sample:
        rng = np.random.default_rng(0)
        index = np.sort(rng.choice(len(x), min(len(x), 30_000), replace=False))
        x = x[index]

    mapper = UMAP(
        n_components=dimensions,
        n_neighbors=min(100, len(x) - 1),
        min_dist=0.0,
        metric="cosine",
        random_state=17,
        n_jobs=1,
        low_memory=True,
    )
    return mapper.fit_transform(x), index


def fit_tomato(coords, *, k=50, threshold=1.5):
    """Fit the density hierarchy. Change model.merge_threshold_ to recut it."""
    coords = np.asarray(coords)
    if coords.ndim != 2 or not 2 <= k <= len(coords):
        raise ValueError("Expected a coordinate matrix with at least k rows and k >= 2.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Use a finite, nonnegative merge threshold.")

    distances, neighbors = cKDTree(coords).query(coords, k=k)
    radius = np.sqrt(np.mean(distances**2, axis=1))
    density = -np.log(np.maximum(radius, 1e-8))
    model = Tomato(
        graph_type="manual",
        density_type="manual",
        symmetrize_graph=True,
        merge_threshold=threshold,
    )
    return model.fit(neighbors, weights=density)


def load_map(args):
    path = args.input
    if path.suffix == ".npy":
        x = np.load(path, mmap_mode="r")
    else:
        with np.load(path, allow_pickle=False) as data:
            if args.projected and "coordinates" in data:
                return data["coordinates"], data["frame_index"]
            key = "embedding_outputs" if args.projected else "predictions"
            if key not in data:
                raise ValueError(f"Missing {key!r} in {path}. Use --projected for an existing map.")
            x = data[key]
    if args.projected:
        return x, np.arange(len(x))
    return project(x, dimensions=args.dimensions or 2, benchmark_sample=args.benchmark_sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Frame matrix (.npy) or TweetyBERT export (.npz)")
    parser.add_argument("output", type=Path, help="New .npz file")
    parser.add_argument("--projected", action="store_true", help="Cluster an existing UMAP directly")
    parser.add_argument(
        "--benchmark-sample", action="store_true", help="Sample up to 30k of the first 111k frames"
    )
    parser.add_argument("--dimensions", type=int, choices=(2, 3), help="UMAP dimensions (default 2)")
    parser.add_argument("--k", type=int, default=50, help="Neighbors including self (default 50)")
    parser.add_argument("--threshold", type=float, default=1.5, help="Merge threshold (default 1.5)")
    args = parser.parse_args()
    if args.projected and (args.benchmark_sample or args.dimensions):
        parser.error("--benchmark-sample and --dimensions only apply when fitting UMAP.")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output path.")
    if args.input.suffix not in (".npy", ".npz"):
        parser.error("Expected a .npy matrix or a TweetyBERT .npz export.")

    coords, index = load_map(args)
    model = fit_tomato(coords, k=args.k, threshold=args.threshold)
    with args.output.open("xb") as out:
        np.savez_compressed(
            out,
            labels=model.labels_,
            coordinates=coords,
            frame_index=index,
            log_density=model.weights_,
            diagram=model.diagram_,
            k=args.k,
            threshold=args.threshold,
        )
    print(f"{len(index):,} frames, {model.n_clusters_} groups → {args.output}")


if __name__ == "__main__":
    main()
