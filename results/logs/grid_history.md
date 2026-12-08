# Tuning-grid history

Grids were widened when the first run put an optimum on a grid edge. All runs used only TRAIN (5-fold CV,
Macro-F1); no validation or test number was used to change a grid.

| Script | First grid's optimum (CV Macro-F1) | Edge hit | Change |
|---|---|---|---|
| q2 | LogisticRegression C=10, balanced (0.6793) | largest C | C grid extended to 100, 1000 |
| q2 | kNN k=5, uniform (0.6650) | smallest k | k grid extended to 1, 3, 9 |
| q2 | BernoulliNB alpha=0.01, 10 bins (0.6619) | smallest alpha, most bins | alpha to 1e-4, 1e-3; bins to 20 |
| q2 | GaussianNB var_smoothing=1e-3 (0.6774) | none | 1e-2 added between existing values |
| q4 | AdaBoost n=50, lr=0.1, balanced (0.6980) | smallest n and lr | n 10, 25; lr 0.02, 0.05 |
| q4 | RandomForest max_features=sqrt, depth 16, balanced (0.7104) | smallest max_features | max_features 0.1 |

After widening (final run, `q4.log`):

- AdaBoost: best n=10, lr=0.5, balanced (0.6980), again on the n edge, but with exactly the same CV Macro-F1 as the
  first grid's n=50, lr=0.1: the score is on a plateau, so the grid was not widened further.
- RandomForest: best max_features=0.1 (0.7138), the smallest grid value. The tree-correlation study in
  `q4_rf_tree_correlation` also fits a forest with 1 column per split, which scores lower on validation
  (0.7105 vs 0.7130), so a smaller value does not help.
- GradientBoosting: best n=100, lr=0.1 (0.6912), the smallest n in the grid. Not widened: the staged curves
  (`q4_boosting_stages`) at lr=0.1 score lower at 10 and 50 stages than at 100 on the training rows (0.683, 0.686
  vs 0.695); this training-row curve, not validation, was the reason.
- DecisionTree: best ccp_alpha=0, the lower bound of the parameter (no pruning), tied with 1e-4 (both 0.7113);
  depth and leaf size, which are interior, do the regularising.
- RandomForest (Q4) and the Q3 forest: best min_samples_leaf=1, the smallest legal value, so there is nothing to
  widen downwards.

- BernoulliNB (rerun after the review fixes): best alpha=10, 20 bins (0.6637), on both edges, but nearly flat: across
  the alphas the score varies by at most 0.0019 for a given bin count (at most 0.0002 at 3, 10 and 20 bins; 0.0019
  at 5 bins), well below the fold sd of about 0.010, and 10 -> 20 bins adds only 0.0016, so the grid was not widened.
- GaussianNB: after the review, the grid gained a second dimension (with / without the one-hot indicators).

The q2 first-run log was overwritten by the rerun; its optima above were read from that run's output.
The q4 first-grid log is kept as `q4_first_grid.log`.
