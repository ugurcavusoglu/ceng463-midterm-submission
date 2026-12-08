"""Q5 a-d: repeated-CV comparison of the finalized candidates, a missing-data robustness study on VALIDATION,
a paired bootstrap confidence interval, and a weighted multi-criteria selection with weight sensitivity.
Freezes the selection in results/q5_frozen_selection.json. The test set is evaluated only by final_test.py.

Run from the project root (after q2 and q4):  .venv/bin/python src/q5_model_selection.py
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from threadpoolctl import threadpool_limits

from common import CATEGORICAL, FIGURES, RESULTS, SEED, TABLES, get_splits, load_bank, save_table, train_val, xy
from models import BUILDERS

# ----------------------------------------------------------------------------------------------- configuration
# Multi-criteria weights (sum to 1). Every criterion is min-max normalised over the candidates so that 1 = best.
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15, "simplicity": 0.10}
# Ordinal rubric scores (1 = worst, 5 = best), fixed before looking at any result:
#   interpretability: can a reader follow how a single prediction is made?
#   simplicity: implementation effort, number of hyperparameters, preprocessing it depends on.
RUBRIC = {
    "LogisticRegression": {"interpretability": 5, "simplicity": 5},
    "NaiveBayes": {"interpretability": 4, "simplicity": 5},
    "kNN": {"interpretability": 2, "simplicity": 4},
    "DecisionTree": {"interpretability": 4, "simplicity": 4},
    "RandomForest": {"interpretability": 2, "simplicity": 3},
    "AdaBoost": {"interpretability": 2, "simplicity": 3},
    "GradientBoosting": {"interpretability": 1, "simplicity": 2},
}
SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.5]  # share of feature cells made missing
ROBUSTNESS_AT = 0.3                      # severity used for the robustness criterion
N_MASKS = 5
N_BOOT = 2000
N_BLOCKS = 50    # time-ordered blocks for the block-bootstrap sensitivity
N_TIMING = 5     # repeated single-thread timings per model
# -------------------------------------------------------------------------------------------------------------

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


def candidates() -> dict[str, tuple[str, dict]]:
    q2 = json.loads((RESULTS / "q2_final_params.json").read_text())
    q4 = json.loads((RESULTS / "q4_final_params.json").read_text())
    out = {k: tuple(q2[k]) for k in ("LogisticRegression", "NaiveBayes", "kNN")}
    out.update({k: tuple(q4[k]) for k in ("DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting")})
    return out


def build(family: str, params: dict):
    if family == "RandomForest":
        params = {**params, "n_jobs": 1}
    return BUILDERS[family](**params)


def corrupt(X: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """MCAR missingness: each feature cell is blanked with probability `rate`. Categorical cells become the
    dataset's own missing marker 'unknown'; numeric cells become NaN (imputed by each model's pipeline)."""
    Xc = X.copy()
    mask = rng.random(X.shape) < rate
    for j, col in enumerate(X.columns):
        m = mask[:, j]
        if col in CATEGORICAL:
            Xc.loc[m, col] = "unknown"
        else:
            Xc.loc[m, col] = np.nan
    return Xc


def macro_f1(y, pred) -> float:
    return f1_score(y, pred, average="macro")


def main() -> None:
    df = load_bank()
    (X_tr, y_tr), (X_va, y_va) = train_val(df)
    cands = candidates()
    summary = {"candidates": cands, "weights": WEIGHTS, "rubric": RUBRIC}

    # a) repeated stratified CV on TRAIN
    fold_scores, cv_rows = {}, []
    for name, (fam, p) in cands.items():
        res = cross_validate(build(fam, p), X_tr, y_tr, cv=CV, scoring={"macro_f1": "f1_macro",
                                                                         "accuracy": "accuracy"},
                             n_jobs=5, error_score="raise")
        fold_scores[name] = res["test_macro_f1"]
        cv_rows.append({"model": name, "cv_macro_f1_mean": res["test_macro_f1"].mean(),
                        "cv_macro_f1_sd": res["test_macro_f1"].std(ddof=1),
                        "cv_macro_f1_min": res["test_macro_f1"].min(),
                        "cv_macro_f1_max": res["test_macro_f1"].max(),
                        "cv_accuracy_mean": res["test_accuracy"].mean(),
                        "cv_accuracy_sd": res["test_accuracy"].std(ddof=1)})
        print(f"CV {name}: {res['test_macro_f1'].mean():.4f}", flush=True)
    cv = pd.DataFrame(cv_rows).sort_values("cv_macro_f1_mean", ascending=False)
    save_table(cv, "q5_cv_comparison", "Finalized candidates: 5-fold stratified CV repeated 3 times on TRAIN "
                                       "(15 folds, same folds for every model; sd across these overlapping folds, "
                                       "ddof = 1). The same TRAIN rows were used to choose the hyperparameters, so "
                                       "these means can be optimistic; the VALIDATION columns of later tables are "
                                       "the independent comparison.")
    pd.DataFrame(fold_scores).to_csv(TABLES / "q5_cv_fold_scores.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    order = cv["model"].tolist()
    ax.boxplot([fold_scores[m] for m in order], tick_labels=order)
    ax.set_ylabel("Macro-F1 per fold")
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Repeated 5-fold CV on TRAIN (15 folds)")
    fig.tight_layout()
    fig.savefig(FIGURES / "q5_cv_boxplot.pdf")
    plt.close(fig)

    # Fit every candidate on TRAIN. Cost: one thread for every library, median of N_TIMING repeated fits and
    # predictions, so a single noisy measurement cannot move the selection.
    fitted, cost_rows, val_pred = {}, [], {}
    with threadpool_limits(limits=1):
        for name, (fam, p) in cands.items():
            fit_t, pred_t = [], []
            for _ in range(N_TIMING):
                t0 = time.perf_counter()
                m = build(fam, p).fit(X_tr, y_tr)
                fit_t.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                pred = m.predict(X_va)
                pred_t.append(time.perf_counter() - t0)
            fitted[name] = m
            cost_rows.append({"model": name, "train_s": float(np.median(fit_t)),
                              "predict_ms_per_1k": float(np.median(pred_t)) / len(X_va) * 1e6})
    # The labels themselves come from the default thread setting, as in robustness and the final test: kNN breaks
    # exact distance ties differently under a one-thread limit, which changed six validation labels.
    for row in cost_rows:
        val_pred[row["model"]] = fitted[row["model"]].predict(X_va)
        row["val_macro_f1"] = macro_f1(y_va, val_pred[row["model"]])
    cost = pd.DataFrame(cost_rows)
    save_table(cost, "q5_cost", f"Single-thread cost (median of {N_TIMING} runs) and VALIDATION Macro-F1 of the "
                                "candidates fitted on TRAIN.")

    # b) robustness: identical corrupted validation copies for every model
    rob_rows = []
    for sev in SEVERITIES:
        for rep in range(N_MASKS if sev > 0 else 1):
            rng = np.random.default_rng([SEED, rep, int(sev * 100)])
            Xc = corrupt(X_va, sev, rng) if sev > 0 else X_va
            for name, m in fitted.items():
                rob_rows.append({"model": name, "severity": sev, "mask": rep, "macro_f1": macro_f1(y_va, m.predict(Xc))})
    rob = pd.DataFrame(rob_rows)
    rob_agg = rob.groupby(["model", "severity"])["macro_f1"].agg(["mean", "std"]).reset_index()
    wide = rob_agg.pivot(index="model", columns="severity", values="mean")
    wide.columns = [f"missing_{int(c * 100)}pct" for c in wide.columns]
    wide["drop_at_30pct"] = wide["missing_0pct"] - wide["missing_30pct"]
    save_table(wide.reset_index(), "q5_robustness", f"VALIDATION Macro-F1 under MCAR missing feature cells "
                                                    f"(mean of {N_MASKS} random masks per nonzero share, one clean pass at 0%; "
                                                    f"masks identical across models).")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in rob_agg.groupby("model"):
        ax.errorbar(g["severity"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o", ms=4, capsize=2,
                    label=name)
    ax.set_xlabel("feature cells set to missing (%)")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_title("Robustness to missing features")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "q5_robustness.pdf")
    plt.close(fig)

    # c) paired bootstrap CI of the Macro-F1 difference: best CV model vs the best linear/probabilistic model
    a = cv.iloc[0]["model"]
    b = max(["LogisticRegression", "NaiveBayes"], key=lambda n: cv.set_index("model").loc[n, "cv_macro_f1_mean"])
    if a == b:
        b = cv.iloc[1]["model"]
    rng = np.random.default_rng(SEED)
    yv = y_va.to_numpy()
    n = len(yv)
    observed = macro_f1(yv, val_pred[a]) - macro_f1(yv, val_pred[b])
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        diffs[i] = macro_f1(yv[idx], val_pred[a][idx]) - macro_f1(yv[idx], val_pred[b][idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Sensitivity: contacts close in time may be dependent, so resample whole blocks of consecutive validation
    # rows (file order = contact-date order) instead of single rows.
    blocks = np.array_split(np.arange(n), N_BLOCKS)  # validation rows are stored in file order
    bdiffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, N_BLOCKS, N_BLOCKS)])
        bdiffs[i] = macro_f1(yv[idx], val_pred[a][idx]) - macro_f1(yv[idx], val_pred[b][idx])
    blo, bhi = np.percentile(bdiffs, [2.5, 97.5])
    boot_rows = [
        {"model_A": a, "model_B": b, "observed_diff": observed, "ci95_low": float(lo), "ci95_high": float(hi),
         "share_resamples_diff_le_0": float((diffs <= 0).mean()), "sampling_unit": "validation row",
         "resamples": N_BOOT},
        {"model_A": a, "model_B": b, "observed_diff": observed, "ci95_low": float(blo), "ci95_high": float(bhi),
         "share_resamples_diff_le_0": float((bdiffs <= 0).mean()),
         "sampling_unit": f"block of ~{n // N_BLOCKS} consecutive validation rows (time order), {N_BLOCKS} blocks",
         "resamples": N_BOOT}]
    boot = boot_rows[0]
    save_table(pd.DataFrame(boot_rows), "q5_paired_bootstrap", "Paired bootstrap of the VALIDATION Macro-F1 "
                                                               "difference (A minus B; labels from predict). "
                                                               "Row 1: rows resampled; row 2 (sensitivity): "
                                                               "time-ordered blocks resampled.")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(diffs, bins=50, color="#4c72b0")
    for v in (lo, hi):
        ax.axvline(v, color="black", ls="--", lw=1)
    ax.axvline(0, color="red", lw=1)
    ax.set_xlabel(f"Macro-F1({a}) - Macro-F1({b})")
    ax.set_title(f"Paired bootstrap, {N_BOOT} resamples, 95% CI [{lo:.4f}, {hi:.4f}]")
    fig.tight_layout()
    fig.savefig(FIGURES / "q5_bootstrap_diff.pdf")
    plt.close(fig)
    summary["bootstrap"] = boot_rows

    # Temporal sensitivity (development rows only, TEST untouched): the random split mixes contact periods, so the
    # TRAIN + VALIDATION rows are put in file (= contact-date) order, the candidates are fitted on the earliest 75%
    # and scored on the latest 25%, with the frozen hyperparameters.
    s = get_splits(df)
    dev = np.array(sorted(s["train"] + s["val"]))
    cut = int(len(dev) * 0.75)
    X_old, y_old = xy(df, dev[:cut].tolist())
    X_new, y_new = xy(df, dev[cut:].tolist())
    temp_rows = []
    for name, (fam, p) in cands.items():
        pred_new = build(fam, p).fit(X_old, y_old).predict(X_new)
        temp_rows.append({"model": name, "random_split_val_macro_f1": macro_f1(y_va, val_pred[name]),
                          "later_period_macro_f1": macro_f1(y_new, pred_new),
                          "later_period_predicted_yes_rate": float(np.mean(pred_new))})
    # Reference: the majority-class rule ("no" for everyone) on the same later rows.
    temp_rows.append({"model": "Dummy (all no)", "random_split_val_macro_f1": macro_f1(y_va, np.zeros(len(y_va))),
                      "later_period_macro_f1": macro_f1(y_new, np.zeros(len(y_new))),
                      "later_period_predicted_yes_rate": 0.0})
    temp = pd.DataFrame(temp_rows).sort_values("later_period_macro_f1", ascending=False)
    summary["temporal_sensitivity"] = {"fit_rows": int(cut), "eval_rows": int(len(dev) - cut),
                                       "fit_positive_rate": float(y_old.mean()),
                                       "eval_positive_rate": float(y_new.mean())}
    save_table(temp, "q5_temporal_sensitivity", "Sensitivity to temporal drift (development rows only): fitted on "
                                                f"the earliest 75% of TRAIN + VALIDATION in file order "
                                                f"({cut:,} rows, positive rate {y_old.mean():.3f}), scored on the "
                                                f"latest 25% ({len(dev) - cut:,} rows, positive rate "
                                                f"{y_new.mean():.3f}). In the later rows euribor3m and nr.employed lie "
                                                "at or below the lowest values of the earlier rows.")

    # d) multi-criteria table
    mc = cv.set_index("model")[["cv_macro_f1_mean"]].rename(columns={"cv_macro_f1_mean": "performance_raw"})
    mc["robustness_raw"] = wide["missing_30pct"]
    mc["cost_raw_train_s"] = cost.set_index("model")["train_s"]
    mc["cost_raw_predict_ms_per_1k"] = cost.set_index("model")["predict_ms_per_1k"]
    mc["interpretability_raw"] = [RUBRIC[m]["interpretability"] for m in mc.index]
    mc["simplicity_raw"] = [RUBRIC[m]["simplicity"] for m in mc.index]

    def norm(s: pd.Series, higher_better=True) -> pd.Series:
        r = (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 1
        return r if higher_better else 1 - r

    # cost: log of (train seconds + seconds to score 1k rows), lower is better
    total_cost = np.log10(mc["cost_raw_train_s"] + mc["cost_raw_predict_ms_per_1k"] / 1000)
    scores = pd.DataFrame({"performance": norm(mc["performance_raw"]), "robustness": norm(mc["robustness_raw"]),
                           "interpretability": norm(mc["interpretability_raw"]), "cost": norm(total_cost, False),
                           "simplicity": norm(mc["simplicity_raw"])})

    def weighted(w: dict) -> pd.Series:
        return sum(scores[k] * v for k, v in w.items())

    mc_table = pd.concat([mc, scores.add_suffix("_score")], axis=1)
    mc_table["weighted_total"] = weighted(WEIGHTS)
    mc_table = mc_table.sort_values("weighted_total", ascending=False)
    selected = mc_table.index[0]
    save_table(mc_table.reset_index(names="model"), "q5_multicriteria", "Multi-criteria selection: raw values, "
                                                                        "min-max scores (1 = best) and weighted "
                                                                        f"total (weights {WEIGHTS}).")
    # sensitivity 1: one weight at a time x0.5 and x1.5, then renormalised
    sens = []
    for k in WEIGHTS:
        for f in (0.5, 1.5, 0.0):
            w = dict(WEIGHTS)
            w[k] *= f
            tot = sum(w.values())
            w = {kk: v / tot for kk, v in w.items()}
            t = weighted(w).sort_values(ascending=False)
            sens.append({"changed_weight": k, "factor": f, "winner": t.index[0], "runner_up": t.index[1],
                         "margin": t.iloc[0] - t.iloc[1]})
    save_table(pd.DataFrame(sens), "q5_weight_sensitivity", "One-at-a-time weight changes (x0.5, x1.5, x0 = "
                                                            "criterion removed), renormalised.")
    # sensitivity 2: random weights from a flat Dirichlet
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(WEIGHTS)), 10_000)
    S = scores[list(WEIGHTS)].to_numpy() @ W.T
    wins = pd.Series(scores.index[S.argmax(0)]).value_counts(normalize=True)
    win_tab = wins.rename_axis("model").reset_index(name="share_of_wins")
    save_table(win_tab, "q5_dirichlet_wins", "Share of 10,000 random weight vectors (flat Dirichlet) under which "
                                             "each model has the highest weighted total.")

    frozen = {"selection_rule": "highest weighted total under WEIGHTS on the multi-criteria table",
              "selected": selected, "candidates": cands, "weights": WEIGHTS,
              "label_rule": "each model's predict() (no tuned threshold)"}
    (RESULTS / "q5_frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    summary.update({"selected": selected, "dirichlet_wins": wins.round(4).to_dict()})
    (RESULTS / "q5_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    for nme in ["q5_cv_comparison", "q5_cost", "q5_robustness", "q5_paired_bootstrap", "q5_temporal_sensitivity",
                "q5_multicriteria",
                "q5_weight_sensitivity", "q5_dirichlet_wins"]:
        print(f"\n== {nme}\n" + pd.read_csv(TABLES / f"{nme}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
