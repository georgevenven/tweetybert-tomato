# Frame clustering benchmark

The comparison starts from the last attention output of TweetyBERT, with 196 values per frame. The cache contains selected song excerpts, including quiet frames. Recordings can overlap with pretraining. This measures within-bird clustering on those excerpts. It does not measure raw audio detection, boundary accuracy or generalization to unseen birds. The repository includes a synthetic demo. The underlying recordings, weights, embeddings and annotations are not distributed here.

## Reproduce the procedure on a labeled bird

From the repository root, with the environment in the [README](../README.md) active, run the following commands.

```bash
tweetybert-tomato encoded_embeddings.npy sample.npz --benchmark-sample
python score.py sample.npz labels_downsampled.npy
tweetybert-tomato sample.npz coarser.npz --projected --threshold 2.0
python score.py coarser.npz labels_downsampled.npy
```

Supply one integer ID per **original** row, before sampling. Negative IDs denote quiet. If zero is also quiet in your data, add `--quiet-id 0`. You can substitute an export containing `ground_truth_labels` for the label vector. The scorer selects the original frame IDs using the saved indices.

- Take up to the first 111,000 frames and standardize each feature across that prefix. Floor the standard deviation at 1e-6. Select up to 30,000 rows without replacement with NumPy's default generator seeded at 0, then sort the indices.
- Project those rows with 2D UMAP using cosine distance, 100 neighbors, minimum distance 0, seed 17 and one worker. Both methods get the same coordinates.
- Fit ToMATo with k = 50 and cutoff 1.5. Fit scikit-learn HDBSCAN with minimum samples 20 and minimum cluster size equal to the frame count divided by 100 and rounded down.
- Exclude quiet only during scoring. HDBSCAN noise is a separate category for adjusted mutual information (AMI) and adjusted Rand index (ARI). Vocal group counts exclude noise and groups with no vocal frames. The command-line clustering summary counts **all** groups, including quiet-only groups.
- Repeat independently per bird. Average the bird scores without weighting by frame count.

## How the defaults were chosen

For each held-out bird and method, choose the setting with the highest average AMI on the other 49 birds. The same settings won in all 50 folds for both methods on these maps. The command-line defaults implement those fixed choices. Fitting a map and clustering it require no labels. Selecting defaults for the benchmark did use human labels.

| Method | Settings considered |
|---|---|
| ToMATo | k of 10, 25, 50 or 100 and cutoff of 0.5, 1, 1.5 or 2 |
| HDBSCAN | Minimum cluster size from dividing the sample count by 100, 200 or 400. Minimum samples of 5, 20 or the minimum cluster size |

Mean ARI was 0.660 for ToMATo and 0.585 for HDBSCAN. ToMATo had higher AMI on 34 of the 50 birds. The 3D comparison yielded 0.715 AMI for ToMATo and 0.651 for HDBSCAN, with settings selected separately. A different, smaller sampling recipe favored 3D. The dimensionality result depends on preprocessing and sampling.

## Inspecting the cutoff

These follow-up scores use the same 50 saved 2D maps with k fixed at 50. They illustrate the trade-off after examining the benchmark.

| Cutoff | Mean AMI | Mean ARI | Mean vocal groups |
|---:|---:|---:|---:|
| 1.5 | 0.727 | 0.660 | 18.18 |
| 2.0 | 0.679 | 0.599 | 11.20 |
| 2.5 | 0.625 | 0.528 | 7.56 |

At 2.0, mean canary AMI rose from 0.844 to 0.883 and mean zebra finch AMI fell from 0.704 to 0.628. Three canaries are a small sample. If you choose a cutoff with labeled data, reserve separate birds or recordings for evaluation.

## Numerical reproducibility

The reference run used Python 3.11 and the versions in [constraints.txt](../constraints.txt). Reusing the original 50 coordinate arrays reproduced both methods' AMI, ARI and vocal group counts. Refitting UMAP can change the layout even with the same seed and package versions. One canary gave 47 vocal groups in the original environment and 44 in a clean pip environment. Save the result archive and use `--projected` to compare cuts on a fixed map.
