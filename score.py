"""Compare cluster labels with human IDs and a fixed HDBSCAN baseline."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def scores(truth, labels):
    vocal = truth >= 0
    y, h = truth[vocal], labels[vocal]
    return (
        adjusted_mutual_info_score(y, h),
        adjusted_rand_score(y, h),
        len(np.unique(h[h >= 0])),
    )


def baseline(coords):
    return HDBSCAN(min_samples=20, min_cluster_size=max(2, len(coords) // 100)).fit_predict(coords)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="Output from tweetybert-tomato")
    parser.add_argument(
        "truth", type=Path, help="Frame IDs (.npy) or ground_truth_labels in an export (.npz)"
    )
    parser.add_argument(
        "--quiet-id", type=int, help="Additional label to exclude, e.g. 0 for some exports"
    )
    args = parser.parse_args()
    if args.truth.suffix == ".npz":
        with np.load(args.truth, allow_pickle=False) as archive:
            ids = archive["ground_truth_labels"]
    else:
        ids = np.load(args.truth, allow_pickle=False)
    if args.quiet_id is not None:
        ids = np.where(ids == args.quiet_id, -1, ids.astype(int))
    with np.load(args.result) as data:
        y = ids[data["frame_index"]]
        if y.ndim != 1 or not (y >= 0).any():
            parser.error("Provide a vector of frame IDs with at least one vocal frame.")
        print(f"{(y >= 0).sum():,} vocal frames, {len(np.unique(y[y >= 0]))} human types")
        print("Method      AMI    ARI    Vocal groups")
        for name, h in [("ToMATo", data["labels"]), ("HDBSCAN", baseline(data["coordinates"]))]:
            ami, ari, groups = scores(y, h)
            print(f"{name:9}   {ami:.3f}  {ari:.3f}  {groups}")


if __name__ == "__main__":
    main()
