"""Make synthetic frame embeddings and compare three cuts of a single density tree."""
import matplotlib.pyplot as plt
import numpy as np

from tweetybert_tomato import fit_tomato, project


def synthetic_frames():
    rng = np.random.default_rng(17)
    # Four noisy trajectories with a different position and shape for each type.
    center, cosine, sine = rng.normal(size=(3, 4, 196))
    ids = np.repeat(np.arange(4), 1200)
    t = np.linspace(0, 24 * np.pi, 1200, endpoint=False)
    angle = np.tile(t + 0.27 * np.sin(3 * t), 4)[:, None]
    x = center[ids] + cosine[ids] * np.cos(angle) + sine[ids] * np.sin(angle)
    return (x + rng.normal(scale=0.45, size=x.shape)).astype("f"), ids


def plot(coords, ids):
    model = fit_tomato(coords)
    keep = ids == 0
    colors = np.array(
        ["#176370", "#de6c35", "#704fb2", "#318f6f", "#bd4167", "#c89721", "#3e73cd", "#794b35"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    for ax, threshold in zip(axes, [0.15, 1.5, 2.5]):
        model.merge_threshold_ = threshold
        groups, labels = np.unique(model.labels_[keep], return_inverse=True)
        ax.scatter(*coords[keep].T, c=colors[labels % len(colors)], s=18, linewidths=0, alpha=0.85)
        ax.set_aspect("equal")
        ax.set_axis_off()
        noun = "group" if len(groups) == 1 else "groups"
        ax.set_title(
            f"Cutoff {threshold}   ·   {len(groups)} {noun}", color="#173247", weight=600, pad=10
        )
        ax.margins(0.08)
    fig.savefig("demo.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    x, ids = synthetic_frames()
    coords, _ = project(x)
    np.savez("demo.npz", predictions=x, embedding_outputs=coords, ground_truth_labels=ids)
    plot(coords, ids)
    print("Saved demo.npz and demo.png")
