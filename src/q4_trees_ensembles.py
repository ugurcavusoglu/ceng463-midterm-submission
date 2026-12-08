"""Q4: Decision Tree, Random Forest, AdaBoost and Gradient Boosting, with the Q2 non-tree model of best TRAIN CV
Macro-F1 as a reference. Same protocol as Q2: 5-fold stratified CV on TRAIN (Macro-F1) for tuning, VALIDATION for curves,
comparison, timing and permutation importance. No test rows.

Run from the project root:  .venv/bin/python src/q4_trees_ensembles.py
"""
from __future__ import annotations

import itertools
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import plot_tree
from threadpoolctl import threadpool_limits

from common import CATEGORICAL, FIGURES, NUMERIC, RESULTS, SEED, TABLES, load_bank, save_table, train_val
from models import BUILDERS, TREE_GRIDS, adaboost, decision_tree, gradient_boosting, random_forest

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
N_JOBS = 5
ECON = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def macro_f1(y, pred):
    """Macro-F1 of hard labels. Every label in this study comes from predict (the most probable class), the same
    rule the CV scorers use, so tuning, curves, comparison and importance agree on ties."""
    return f1_score(y, pred, average="macro")


def tune(X, y) -> pd.DataFrame:
    rows = []
    for family, grid in TREE_GRIDS.items():
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values))
            res = cross_validate(BUILDERS[family](**params), X, y, cv=CV, scoring=SCORING, n_jobs=N_JOBS,
                                 return_train_score=True, error_score="raise")
            row = {"model": family, "params": json.dumps(params)}
            for k in SCORING:
                row[f"cv_{k}"] = res[f"test_{k}"].mean()
                row[f"cv_{k}_sd"] = res[f"test_{k}"].std()
            row["train_macro_f1"] = res["train_macro_f1"].mean()
            row["fit_time_s"] = res["fit_time"].mean()
            rows.append(row)
            print(f"{family:17s} {params} cvF1={row['cv_macro_f1']:.4f} trainF1={row['train_macro_f1']:.4f}",
                  flush=True)
    return pd.DataFrame(rows)


def leaf_paths(tree, names: list[str]) -> pd.DataFrame:
    """Every root-to-leaf rule of a fitted sklearn tree with its training support and class-1 share."""
    t = tree.tree_
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            value = t.value[node][0]
            share = value[1] / value.sum()
            rows.append({"leaf": node, "rule": " AND ".join(conds) or "(root)", "n_train": int(t.n_node_samples[node]),
                         "weighted_share_yes": share, "predicted": "yes" if share > 0.5 else "no"})  # = argmax
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.6g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.6g}"])

    walk(0, [])
    return pd.DataFrame(rows)


def unwrap(model):
    """Return the fitted Pipeline inside a BalancedFit wrapper, or the model itself."""
    return getattr(model, "estimator_", model)


def main() -> None:
    df = load_bank()
    (X_tr, y_tr), (X_va, y_va) = train_val(df)

    # a) tuning with the Q2 protocol
    tuning = tune(X_tr, y_tr)
    tuning.to_csv(TABLES / "q4_tuning_full.csv", index=False)
    best = tuning.loc[tuning.groupby("model")["cv_macro_f1"].idxmax()].set_index("model")
    finals = {m: (m, json.loads(best.loc[m, "params"])) for m in TREE_GRIDS}
    q2 = json.loads((RESULTS / "q2_final_params.json").read_text())
    q2_tune = pd.read_csv(TABLES / "q2_tuning_full.csv")
    q2_best = {m: q2_tune[q2_tune.model == q2[m][0]]["cv_macro_f1"].max() for m in ("LogisticRegression",
                                                                                     "NaiveBayes", "kNN")}
    ref = max(q2_best, key=q2_best.get)
    finals[f"Reference: {ref}"] = tuple(q2[ref])
    (RESULTS / "q4_final_params.json").write_text(json.dumps(finals, indent=2) + "\n")
    save_table(best.reset_index()[["model", "params", "cv_macro_f1", "cv_macro_f1_sd", "train_macro_f1",
                                   "cv_roc_auc", "fit_time_s"]],
               "q4_best_per_family", "Best configuration per tree family (5-fold stratified CV on TRAIN, "
                                     "selected by mean Macro-F1); train_macro_f1 is the mean training-fold score.")

    # b) single tree: Gini vs entropy, depth curve, a small readable tree
    dt = tuning[tuning.model == "DecisionTree"].copy()
    dt["criterion"] = dt["params"].map(lambda p: json.loads(p)["criterion"])
    crit = dt.loc[dt.groupby("criterion")["cv_macro_f1"].idxmax(), ["criterion", "params", "cv_macro_f1",
                                                                      "cv_macro_f1_sd", "train_macro_f1"]]
    save_table(crit, "q4_dt_gini_vs_entropy", "Best decision tree per split criterion (CV on TRAIN).")
    dt_p = dict(finals["DecisionTree"][1])
    depth_rows = []
    for depth in list(range(1, 21)) + [None]:
        m = decision_tree(**{**dt_p, "max_depth": depth}).fit(X_tr, y_tr)
        depth_rows.append({"max_depth": depth or 0, "train": macro_f1(y_tr, m.predict(X_tr)),
                           "validation": macro_f1(y_va, m.predict(X_va)),
                           "leaves": m[-1].get_n_leaves()})
    depth_df = pd.DataFrame(depth_rows)
    depth_df.to_csv(TABLES / "q4_dt_depth_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    d = depth_df[depth_df.max_depth > 0]
    ax.plot(d.max_depth, d.train, marker="o", ms=3, label="train")
    ax.plot(d.max_depth, d.validation, marker="o", ms=3, label="validation")
    ax.set_xlabel("max_depth (other hyperparameters at their tuned values)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Decision tree complexity curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_dt_depth_curve.pdf")
    plt.close(fig)

    small = decision_tree(criterion=dt_p["criterion"], max_depth=3, min_samples_leaf=50,
                          class_weight=dt_p["class_weight"]).fit(X_tr, y_tr)
    names = list(small[0].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(small[-1], feature_names=names, class_names=["no", "yes"], filled=True, impurity=False,
              proportion=True, rounded=True, fontsize=7, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_small_tree.pdf")
    plt.close(fig)
    paths = leaf_paths(small[-1], names)
    cat_maps = {c: list(cats) for c, cats in zip(CATEGORICAL, small[0].named_transformers_["cat"].categories_)}
    (RESULTS / "q4_small_tree_category_codes.json").write_text(json.dumps(cat_maps, indent=2) + "\n")
    save_table(paths, "q4_small_tree_paths", "All decision paths of the depth-3 tree (TRAIN support; "
                                             "share computed with the tree's class weights). Category codes are "
                                             "in results/q4_small_tree_category_codes.json.")

    # c) Random Forest: number of trees, depth and max_features; train vs validation; tree correlation
    rf_p = dict(finals["RandomForest"][1])
    n_rows = []
    for n in [10, 25, 50, 100, 200, 400, 800]:
        m = random_forest(**{**rf_p, "n_estimators": n, "n_jobs": -1}).fit(X_tr, y_tr)
        n_rows.append({"n_estimators": n, "train": macro_f1(y_tr, m.predict(X_tr)),
                       "validation": macro_f1(y_va, m.predict(X_va)),
                       "val_roc_auc": roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])})
    rf_n = pd.DataFrame(n_rows)
    save_table(rf_n, "q4_rf_n_estimators", "Random forest: number of trees (other hyperparameters tuned).")
    rf = tuning[tuning.model == "RandomForest"].copy()
    for k in ("max_depth", "max_features", "min_samples_leaf", "class_weight"):
        rf[k] = rf["params"].map(lambda p, k=k: str(json.loads(p)[k]))
    rf_tab = rf[["max_depth", "max_features", "min_samples_leaf", "class_weight", "train_macro_f1",
                 "cv_macro_f1", "cv_macro_f1_sd"]].sort_values("cv_macro_f1", ascending=False)
    rf_tab["gap"] = rf_tab["train_macro_f1"] - rf_tab["cv_macro_f1"]
    save_table(rf_tab, "q4_rf_grid", "Random forest grid (100 trees): mean training-fold vs CV Macro-F1.")

    corr_rows = []
    # 21 columns reach the trees (20 features + the pdays missing indicator)
    for mf, label in [(1, "1 column"), (0.1, "0.1 (2 columns)"), ("sqrt", "sqrt (4 columns)"),
                      (0.5, "0.5 (10 columns)"), (1.0, "1.0 (all 21 = plain bagging)")]:
        m = random_forest(**{**rf_p, "n_estimators": 100, "max_features": mf, "n_jobs": -1}).fit(X_tr, y_tr)
        Z_va = m[0].transform(X_va)
        per_tree = np.array([t.predict_proba(Z_va)[:, 1] for t in m[-1].estimators_])
        c = np.corrcoef(per_tree)
        corr_rows.append({"max_features": label,
                          "mean_pairwise_tree_corr": c[np.triu_indices_from(c, 1)].mean(),
                          "mean_single_tree_macro_f1": np.mean([macro_f1(y_va, t.predict(Z_va))
                                                                for t in m[-1].estimators_]),
                          "forest_macro_f1": macro_f1(y_va, m.predict(X_va)),
                          "forest_roc_auc": roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])})
    save_table(pd.DataFrame(corr_rows), "q4_rf_tree_correlation",
               "Random forest (100 trees) on VALIDATION: mean pairwise correlation of the trees' predicted "
               "probabilities vs max_features. max_features=1.0 is plain bagging.")

    # d) boosting: number of estimators x learning rate, staged validation curves
    stage_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, family, builder, lrs in [(axes[0], "AdaBoost", adaboost, [0.1, 0.5, 1.0]),
                                     (axes[1], "GradientBoosting", gradient_boosting, [0.05, 0.1, 0.2])]:
        p = dict(finals[family][1])
        for lr in lrs:
            m = unwrap(builder(**{**p, "n_estimators": 500, "learning_rate": lr}).fit(X_tr, y_tr))
            Z_tr, Z_va = m[0].transform(X_tr), m[0].transform(X_va)
            tr_curve = [macro_f1(y_tr, s) for s in m[-1].staged_predict(Z_tr)]
            va_curve = [macro_f1(y_va, s) for s in m[-1].staged_predict(Z_va)]
            line, = ax.plot(range(1, len(va_curve) + 1), va_curve, label=f"val, lr={lr}")
            ax.plot(range(1, len(tr_curve) + 1), tr_curve, ls=":", color=line.get_color(), label=f"train, lr={lr}")
            for n in (10, 50, 100, 200, 300, 500):
                if n <= len(va_curve):
                    stage_rows.append({"model": family, "learning_rate": lr, "n_estimators": n,
                                       "train": tr_curve[n - 1], "validation": va_curve[n - 1]})
        ax.set_title(f"{family} (balanced={p['balanced']})")
        ax.set_xlabel("number of estimators")
        ax.legend(fontsize=7)
    rfx = rf_n.set_index("n_estimators")["validation"]
    axes[0].set_ylabel("Macro-F1")
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_boosting_staged_curves.pdf")
    plt.close(fig)
    save_table(pd.DataFrame(stage_rows), "q4_boosting_stages", "Boosting: Macro-F1 after n estimators, per "
                                                                "learning rate (staged predictions).")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(rfx.index, rfx.values, marker="o", label="RF validation")
    ax.plot(rf_n.n_estimators, rf_n.train, marker="o", ls=":", label="RF train")
    ax.set_xscale("log")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("Macro-F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_rf_n_estimators.pdf")
    plt.close(fig)

    # e) comparison on VALIDATION with timing
    fitted, comp = {}, []
    for name, (family, params) in finals.items():
        kw = {**params, "n_jobs": 1} if family == "RandomForest" else params
        with threadpool_limits(limits=1):  # every library on one thread, so the times are comparable
            t0 = time.perf_counter()
            m = BUILDERS[family](**kw).fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            m.predict(X_va)
            pred_s = time.perf_counter() - t0
        pred = m.predict(X_va)  # labels under the default thread setting, as everywhere else
        proba = m.predict_proba(X_va)[:, 1]
        fitted[name] = m
        comp.append({"model": name, "accuracy": accuracy_score(y_va, pred),
                     "macro_f1": macro_f1(y_va, pred), "roc_auc": roc_auc_score(y_va, proba),
                     "pr_auc": average_precision_score(y_va, proba), "train_s (1 core)": fit_s,
                     "predict_ms_per_1k": pred_s / len(X_va) * 1e6})
    save_table(pd.DataFrame(comp), "q4_comparison", "Tree models vs the Q2 reference (the Q2 model with the best "
                                                    "TRAIN CV Macro-F1) on VALIDATION "
                                                    "(labels from predict). Times: one run on a single thread of "
                                                    "an Apple M2 Pro.")

    # Feature importance: built-in impurity importance vs permutation importance on VALIDATION
    imp_tabs = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    for ax, name in zip(axes.ravel(), ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting"]):
        pipe = unwrap(fitted[name])
        names = list(pipe[0].get_feature_names_out())
        builtin = pd.Series(pipe[-1].feature_importances_, index=names)
        perm = permutation_importance(fitted[name], X_va, y_va, scoring="f1_macro", n_repeats=10,
                                      random_state=SEED, n_jobs=N_JOBS)
        perm_s = pd.Series(perm.importances_mean, index=X_va.columns)
        perm_sd = pd.Series(perm.importances_std, index=X_va.columns)
        # pdays and its missing indicator are one raw column for permutation purposes
        builtin_raw = builtin.drop("missingindicator_pdays", errors="ignore")
        builtin_raw["pdays"] += builtin.get("missingindicator_pdays", 0.0)
        t = pd.DataFrame({"impurity": builtin_raw, "permutation_val": perm_s, "permutation_sd": perm_sd})
        t["impurity_rank"] = t["impurity"].rank(ascending=False).astype(int)
        t["permutation_rank"] = t["permutation_val"].rank(ascending=False).astype(int)
        t = t.sort_values("impurity", ascending=False)
        t.insert(0, "model", name)
        imp_tabs.append(t.reset_index(names="feature"))
        top = t.head(12)
        yy = np.arange(len(top))
        ax.barh(yy - 0.2, top["impurity"] / top["impurity"].max(), 0.4, label="impurity (scaled to max)")
        ax.barh(yy + 0.2, top["permutation_val"] / max(top["permutation_val"].max(), 1e-12), 0.4,
                xerr=top["permutation_sd"] / max(top["permutation_val"].max(), 1e-12),
                label="permutation on validation (scaled)")
        ax.set_yticks(yy, top.index)
        ax.invert_yaxis()
        ax.set_title(name)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "q4_feature_importance.pdf")
    plt.close(fig)
    save_table(pd.concat(imp_tabs), "q4_feature_importance", "Impurity-based vs permutation importance "
                                                             "(VALIDATION, Macro-F1 drop, 10 repeats).")

    # Misleading case 1: correlated predictors share the credit. Permute the five economic indicators one at a
    # time and then jointly (same row permutation for all five), for the tuned RF.
    rng = np.random.default_rng(SEED)
    rf_model = fitted["RandomForest"]
    base = macro_f1(y_va, rf_model.predict(X_va))
    drops_single, drops_joint = {c: [] for c in ECON}, []
    for _ in range(10):
        perm = rng.permutation(len(X_va))
        for c in ECON:
            Xp = X_va.copy()
            Xp[c] = X_va[c].to_numpy()[perm]
            drops_single[c].append(base - macro_f1(y_va, rf_model.predict(Xp)))
        Xp = X_va.copy()
        Xp[ECON] = X_va[ECON].to_numpy()[perm]
        drops_joint.append(base - macro_f1(y_va, rf_model.predict(Xp)))
    grp = pd.DataFrame([{"permuted": c, "macro_f1_drop": np.mean(v), "sd": np.std(v)} for c, v in
                        drops_single.items()] + [{"permuted": "all five jointly", "macro_f1_drop": np.mean(
        drops_joint), "sd": np.std(drops_joint)}])
    save_table(grp, "q4_importance_correlated_group", "Random forest on VALIDATION: Macro-F1 drop when each "
                                                      "economic indicator is permuted alone vs all five jointly "
                                                      "(10 repeats).")

    # Misleading case 2: impurity importance credits a pure-noise continuous column. The tuned RF (same
    # hyperparameters, same preprocessing incl. the pdays missing indicator) is refitted with one extra uniform
    # random column; TRAIN and VALIDATION get independent draws. Repeated for 5 independent noise draws.
    prep_n = lambda: ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUMERIC + ["random_noise"]),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        verbose_feature_names_out=False)
    draws, first_table = [], None
    for draw in range(5):
        Xn_tr, Xn_va = X_tr.copy(), X_va.copy()
        Xn_tr["random_noise"] = rng.uniform(size=len(Xn_tr))
        Xn_va["random_noise"] = rng.uniform(size=len(Xn_va))
        rfn = Pipeline([("prep", prep_n()), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1, **rf_p))])
        rfn.fit(Xn_tr, y_tr)
        imp = pd.Series(rfn[-1].feature_importances_, index=rfn[0].get_feature_names_out())
        imp["pdays"] += imp.pop("missingindicator_pdays")  # one raw column, as in the permutation
        pn = permutation_importance(rfn, Xn_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED + draw,
                                    n_jobs=N_JOBS)
        pn_s = pd.Series(pn.importances_mean, index=Xn_va.columns).reindex(imp.index)
        pn_sd = pd.Series(pn.importances_std, index=Xn_va.columns).reindex(imp.index)
        draws.append({"draw": draw, "noise_impurity": imp["random_noise"],
                      "noise_impurity_rank": int(imp.rank(ascending=False)["random_noise"]),
                      "noise_permutation": pn_s["random_noise"], "noise_permutation_sd": pn_sd["random_noise"],
                      "noise_permutation_rank": int(pn_s.rank(ascending=False)["random_noise"]),
                      "n_features": len(imp)})
        if first_table is None:
            first_table = pd.DataFrame({"impurity": imp, "impurity_rank": imp.rank(ascending=False).astype(int),
                                        "permutation_val": pn_s, "permutation_sd": pn_sd,
                                        "permutation_rank": pn_s.rank(ascending=False).astype(int)})
    save_table(first_table.sort_values("impurity", ascending=False).reset_index(names="feature"),
               "q4_importance_noise_column", "Tuned random forest refitted with one added pure-noise column (draw "
                                             "0): impurity importance (TRAIN) vs permutation importance "
                                             "(VALIDATION, 10 repeats, sd across repeats).")
    save_table(pd.DataFrame(draws), "q4_importance_noise_draws", "The noise column over 5 independent noise draws: "
                                                                 "its impurity importance and rank vs its "
                                                                 "permutation importance and rank (of 21 "
                                                                 "features).")

    summary = {"finals": finals, "reference_model": ref, "small_tree_leaves": int(len(paths))}
    (RESULTS / "q4_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for n in ["q4_best_per_family", "q4_dt_gini_vs_entropy", "q4_small_tree_paths", "q4_rf_n_estimators",
              "q4_rf_tree_correlation", "q4_boosting_stages", "q4_comparison", "q4_importance_correlated_group",
              "q4_importance_noise_column", "q4_importance_noise_draws"]:
        print(f"\n== {n}\n" + pd.read_csv(TABLES / f"{n}.csv").round(4).to_string(index=False))
    print("\n== q4_feature_importance (top 8 per model)")
    fi = pd.read_csv(TABLES / "q4_feature_importance.csv")
    print(fi.groupby("model").head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
