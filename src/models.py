"""Model builders and tuning grids shared by Q2, Q4 and Q5, so a frozen configuration can be rebuilt exactly."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from common import CATEGORICAL, NUMERIC, SEED, make_preprocessor

SELECTION_METRIC = "f1_macro"


class RandomOversampler(ClassifierMixin, BaseEstimator):  # mixin first, or sklearn does not see a classifier
    """Wraps a classifier and randomly duplicates minority-class rows of the data it is fitted on.

    Because the resampling happens inside fit(), it only ever touches training rows (the training fold in CV);
    validation and test rows are never resampled."""

    def __init__(self, estimator=None, random_state: int = SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            if n < counts.max():
                idx.append(rng.choice(np.flatnonzero(y == c), counts.max() - n, replace=True))
        idx = np.concatenate(idx)
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class BalancedFit(ClassifierMixin, BaseEstimator):  # mixin first, or sklearn does not see a classifier
    """Fits a Pipeline whose last step is 'clf' with 'balanced' sample weights computed from the labels it is
    fitted on (training rows only). Used for estimators without a class_weight argument (AdaBoost, GB)."""

    def __init__(self, estimator=None, balanced: bool = True):
        self.estimator = estimator
        self.balanced = balanced

    def fit(self, X, y):
        sw = compute_sample_weight("balanced", y) if self.balanced else None
        self.estimator_ = clone(self.estimator).fit(X, y, clf__sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def tree_preprocessor() -> ColumnTransformer:
    """Trees split on thresholds, so they need neither scaling nor one-hot encoding: median imputation (with a
    missing indicator for pdays) and ordinal codes keep one column per original feature, which keeps feature
    importances readable. Categories unseen in training become -1."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
    ], verbose_feature_names_out=False)


def decision_tree(criterion="gini", max_depth=None, min_samples_leaf=1, ccp_alpha=0.0,
                  class_weight=None) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                                    min_samples_leaf=min_samples_leaf, ccp_alpha=ccp_alpha,
                                                    class_weight=class_weight, random_state=SEED))])


def random_forest(n_estimators=200, max_depth=None, max_features="sqrt", class_weight=None,
                  min_samples_leaf=1, n_jobs=1) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                                    max_features=max_features, class_weight=class_weight,
                                                    min_samples_leaf=min_samples_leaf, random_state=SEED,
                                                    n_jobs=n_jobs))])


def adaboost(n_estimators=100, learning_rate=1.0, balanced=False):
    pipe = Pipeline([("prep", tree_preprocessor()),
                     ("clf", AdaBoostClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                                random_state=SEED))])
    return BalancedFit(pipe, balanced=True) if balanced else pipe


def gradient_boosting(n_estimators=100, learning_rate=0.1, max_depth=3, balanced=False):
    pipe = Pipeline([("prep", tree_preprocessor()),
                     ("clf", GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                                        max_depth=max_depth, random_state=SEED))])
    return BalancedFit(pipe, balanced=True) if balanced else pipe


def binned_preprocessor(n_bins: int) -> ColumnTransformer:
    """Representation for Bernoulli NB: numeric features are quantile-binned (bin edges learnt on training rows)
    and every feature becomes a set of binary indicators."""
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf"))])
    return ColumnTransformer([("num", num, NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])


def dummy() -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))])


def logreg(C: float = 1.0, class_weight=None) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))])


def bernoulli_nb(alpha: float = 1.0, n_bins: int = 5) -> Pipeline:
    return Pipeline([("prep", binned_preprocessor(n_bins)), ("clf", BernoulliNB(alpha=alpha))])


def gaussian_nb(var_smoothing: float = 1e-9, with_onehot: bool = True) -> Pipeline:
    """Gaussian NB on scaled numeric features, with or without the one-hot categorical indicators (a controlled
    representation choice: a Gaussian likelihood is a poor fit for 0/1 indicators)."""
    prep = make_preprocessor() if with_onehot else make_preprocessor(categorical=[])
    return Pipeline([("prep", prep), ("clf", GaussianNB(var_smoothing=var_smoothing))])


def knn(n_neighbors: int = 15, weights: str = "uniform") -> Pipeline:
    return Pipeline([("prep", make_preprocessor()),
                     ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights))])


# Tuning grids (Q2b). Every non-dummy model has at least two tuned hyperparameters.
GRIDS = {
    # A first run put several optima on a grid edge (C=10, k=5, alpha=0.01, n_bins=10), so the grids were
    # widened until each optimum is interior or the metric is flat (results/logs/grid_history.md).
    "LogisticRegression": (logreg, {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
                                    "class_weight": [None, "balanced"]}),
    "BernoulliNB": (bernoulli_nb, {"alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0], "n_bins": [3, 5, 10, 20]}),
    "GaussianNB": (gaussian_nb, {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1], "with_onehot": [True, False]}),
    "kNN": (knn, {"n_neighbors": [1, 3, 5, 9, 15, 31, 51, 101], "weights": ["uniform", "distance"]}),
}

BUILDERS = {"Dummy": dummy, "LogisticRegression": logreg, "BernoulliNB": bernoulli_nb, "GaussianNB": gaussian_nb,
            "kNN": knn, "DecisionTree": decision_tree, "RandomForest": random_forest, "AdaBoost": adaboost,
            "GradientBoosting": gradient_boosting}

# Tuning grids (Q4). n_estimators for RF is studied separately on validation (more trees do not overfit).
TREE_GRIDS = {
    "DecisionTree": {"criterion": ["gini", "entropy"], "max_depth": [3, 5, 8, 12, None],
                     "min_samples_leaf": [1, 10, 50, 200], "ccp_alpha": [0.0, 1e-4, 1e-3],
                     "class_weight": [None, "balanced"]},
    # The first Q4 run put the RF optimum at the smallest max_features and the AdaBoost optimum at the smallest
    # n_estimators and learning rate, so those grids were widened downwards (results/logs/grid_history.md).
    "RandomForest": {"n_estimators": [100], "max_depth": [8, 16, None], "max_features": [0.1, "sqrt", 0.5, 1.0],
                     "min_samples_leaf": [1, 10], "class_weight": [None, "balanced"]},
    "AdaBoost": {"n_estimators": [10, 25, 50, 100, 200, 400], "learning_rate": [0.02, 0.05, 0.1, 0.5, 1.0],
                 "balanced": [False, True]},
    "GradientBoosting": {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3],
                         "balanced": [False, True]},
}
