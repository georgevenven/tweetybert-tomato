# TweetyBERT + ToMATo

Cluster one bird's [TweetyBERT](https://github.com/georgevenven/tweety_bert) frame embeddings or reuse an existing UMAP. [ToMATo](https://gudhi.inria.fr/python/latest/clustering.html) finds density peaks and merges them according to their prominence. You can change the cutoff without retraining TweetyBERT or refitting UMAP.

![One simulated type is split into eight, then three, then one group as the cutoff rises.](docs/thresholds.png)

Each panel shows the **same synthetic trajectory**. Color denotes cluster membership within a panel. A single sound can pass through multiple dense regions. Raising the cutoff merges some of those regions, but it can also merge distinct sounds. A change in cluster ID is not enough to identify a syllable boundary.

## Run the demo

Python 3.11 and a CPU are sufficient. The demo generates 4,800 synthetic frames with 196 features each. It requires no audio, model checkpoint or account.

```bash
git clone https://github.com/georgevenven/tweetybert-tomato.git
cd tweetybert-tomato
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt ".[demo]"
python demo.py
tweetybert-tomato demo.npz clusters.npz --projected
python score.py clusters.npz demo.npz
```

The first UMAP fit compiles numerical routines and can take a minute. Open `demo.png` to see one of the four simulated types. The scorer evaluates all four. Both files written by the demo are local to the current directory.

## Use your own bird

Pass a numeric matrix with one row per frame. Fit each bird separately. The default uses all rows, so start with `--benchmark-sample` for large recordings. Each command writes a new file.

```bash
# Start from a frames × features array.
tweetybert-tomato encoded_embeddings.npy full.npz

# Use the exact sampling rule from the 50-bird comparison.
tweetybert-tomato encoded_embeddings.npy sample.npz --benchmark-sample

# Start from an existing 2D or 3D map, one row per point.
tweetybert-tomato umap.npy mapped.npz --projected

# Increase the cutoff on the saved sample, preserving coordinates and frame indices.
tweetybert-tomato sample.npz merged.npz --projected --threshold 2.0
```

The [TweetyBERT exporter](https://github.com/georgevenven/tweety_bert/blob/TweetyBERT-Nov-Refactor/src/analysis.py) also saves `.npz` archives. Pass one directly to use `predictions`, or add `--projected` for `embedding_outputs`. Use `--dimensions 3` to fit a new 3D UMAP. For plain coordinates the input row numbers refer to the map you supplied.

The output contains `labels`, `coordinates`, `frame_index`, `log_density`, the finite peak and merge pairs in `diagram`, and the settings `k` and `threshold`. `labels[i]` belongs to input row `frame_index[i]`. Unsampled rows have no prediction. Numeric group IDs are local to a fit and can change when you merge groups.

### Explore a saved map in Python

```python
import numpy as np
from tweetybert_tomato import fit_tomato

with np.load("clusters.npz") as data:
    coords = data["coordinates"]
    frame_index = data["frame_index"]

model = fit_tomato(coords, k=50)
for cutoff in (1.0, 1.5, 2.0, 2.5):
    model.merge_threshold_ = cutoff
    print(cutoff, model.n_clusters_)
```

Read `model.labels_` after each cut. To start from raw features in Python, use `coords, frame_index = project(embeddings)` from the same module.

## What worked on real songs

The exploratory comparison used 1,497,837 frames from 50 birds, with separate 2D maps and equal weight per bird. Higher adjusted mutual information (AMI) means closer agreement with human frame labels.

| Birds | ToMATo, cutoff 1.5 | HDBSCAN |
|---|---:|---:|
| 36 zebra finches | **0.704** | 0.629 |
| 11 Bengalese finches | 0.769 | **0.773** |
| 3 canaries | 0.844 | **0.859** |
| All 50 | **0.727** | 0.674 |

Most of the improvement came from zebra finches. **Fragmentation remains a limitation.** At the default cutoff, ToMATo produced 18.2 vocal groups per bird for 8.7 labeled types. Inspect several cuts. In a follow-up on these same maps, raising the cutoff to 2.0 helped all three canaries and hurt 25 of 36 zebra finches. These observations need validation on new birds.

[Benchmark settings, scoring and limitations](docs/benchmark.md) · [Clustering code](tweetybert_tomato.py) · [Synthetic example](demo.py)

## How it works

1. Standardize each feature within a bird and fit cosine UMAP with 100 neighbors, minimum distance 0 and seed 17. Skip this step for projected inputs.
2. Find each point's 50 nearest neighbors in the map, including itself. Assign a density score equal to the negative natural log of the root mean square neighbor distance, floored at 1e-8 before taking the log.
3. Symmetrize the neighbor graph. GUDHI tracks connected components as the density level falls. A peak's prominence is the difference between its height and the level where its component joins a higher peak. Increasing `--threshold` merges less prominent peaks. Separate graph components stay separate. Change `--k` to change the neighborhood scale.

This is zero-dimensional persistence of density superlevel sets (H₀). The method does not require a loop or a cavity. See Chazal, Guibas, Oudot and Skraba, [Persistence-Based Clustering in Riemannian Manifolds](https://geometrica.saclay.inria.fr/data/Steve.Oudot/clustering/jacm_oudot.pdf), and the [GUDHI implementation](https://gudhi.inria.fr/python/latest/clustering.html).
