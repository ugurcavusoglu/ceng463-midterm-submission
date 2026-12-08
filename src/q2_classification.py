"""Q2: Logistic Regression, Naive Bayes (Bernoulli on binned one-hot, Gaussian on scaled one-hot), k-NN and a
majority-class dummy. Tuning by 5-fold stratified CV on TRAIN (selection metric: Macro-F1), evaluation on
VALIDATION, class-imbalance interventions, threshold analysis and validation error analysis. No test rows.

Run from the project root:  .venv/bin/python src/q2_classification.py
"""
from __future__ import annotations

import itertools
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from common import FIGURES, RESULTS, SEED, TARGET, get_splits, load_bank, save_table, train_val
from models import BUILDERS, GRIDS, RandomOversampler

warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
N_JOBS = 4


def tune(X, y) -> pd.DataFrame:
    rows = []
    for family, (builder, grid) in GRIDS.items():
        keys = list(grid)
        for values in itertools.product(*grid.values()):
            params = dict(zip(keys, values))
            res = cross_validate(builder(**params), X, y, cv=CV, scoring=SCORING, n_jobs=N_JOBS,
                                 error_score="raise")
            row = {"model": family, "params": json.dumps(params)}
            for k in SCORING:
                row[f"cv_{k}"] = res[f"test_{k}"].mean()
                row[f"cv_{k}_sd"] = res[f"test_{k}"].std()
            row["fit_time_s"] = res["fit_time"].mean()
            rows.append(row)
            print(f"{family:20s} {params} macroF1={row['cv_macro_f1']:.4f}", flush=True)
    return pd.DataFrame(rows)


def evaluate(model, X_val, y_val, threshold: float | None = None) -> dict:
    """Hard labels come from model.predict (the same rule the CV scorers use) unless an explicit threshold is
    being studied, in which case p(yes) >= threshold."""
    proba = model.predict_proba(X_val)[:, 1]
    pred = model.predict(X_val) if threshold is None else (proba >= threshold).astype(int)
    rep = classification_report(y_val, pred, output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(y_val, pred), "macro_f1": f1_score(y_val, pred, average="macro"),
            "roc_auc": roc_auc_score(y_val, proba), "pr_auc": average_precision_score(y_val, proba),
            "precision_no": rep["0"]["precision"], "recall_no": rep["0"]["recall"], "f1_no": rep["0"]["f1-score"],
            "precision_yes": rep["1"]["precision"], "recall_yes": rep["1"]["recall"],
            "f1_yes": rep["1"]["f1-score"], "proba": proba, "pred": pred}


def error_category(row: pd.Series, regime_cut: float) -> str:
    fn = row["true"] == 1
    if not fn and row["poutcome"] == "success":
        return "FP: previous campaign succeeded, client declined"
    if not fn and row["nr.employed"] < regime_cut:
        return "FP: contact in low-employment period (high base rate)"
    # Found by inspecting the residual FP bucket: mostly April, cellular, euribor3m about 1.4.
    if not fn and row["euribor3m"] < 2 and row["contact"] == "cellular":
        return "FP: cellular contact in low-interest period (euribor3m < 2)"
    if not fn:
        return "FP: other"
    if row["contacted_before"] == 0 and row["nr.employed"] >= regime_cut:
        return "FN: pdays=999 (no previous-campaign contact day) in high-employment period"
    if row["contacted_before"] == 0:
        return "FN: pdays=999 (no previous-campaign contact day) in low-employment period"
    return "FN: previous-campaign contact day recorded"


def main() -> None:
    df = load_bank()
    (X_tr, y_tr), (X_va, y_va) = train_val(df)

    # b) tuning on TRAIN with one shared CV protocol
    tuning = tune(X_tr, y_tr)
    tuning.to_csv(RESULTS / "tables" / "q2_tuning_full.csv", index=False)
    best = tuning.loc[tuning.groupby("model")["cv_macro_f1"].idxmax()].set_index("model")
    nb_family = best.loc[["BernoulliNB", "GaussianNB"], "cv_macro_f1"].idxmax()
    finals = {"Dummy": ("Dummy", {}),
              "LogisticRegression": ("LogisticRegression", json.loads(best.loc["LogisticRegression", "params"])),
              "NaiveBayes": (nb_family, json.loads(best.loc[nb_family, "params"])),
              "kNN": ("kNN", json.loads(best.loc["kNN", "params"]))}
    (RESULTS / "q2_final_params.json").write_text(json.dumps(finals, indent=2) + "\n")
    show = best.reset_index()[["model", "params", "cv_macro_f1", "cv_macro_f1_sd", "cv_accuracy", "cv_roc_auc",
                               "cv_pr_auc", "fit_time_s"]]
    save_table(show, "q2_best_per_family", "Best configuration per model family (5-fold stratified CV on TRAIN, "
                                           "selected by mean Macro-F1).")

    # c) finalized candidates: refit on TRAIN, evaluate on VALIDATION
    fitted, evals, rows = {}, {}, []
    for name, (family, params) in finals.items():
        t0 = time.perf_counter()
        m = BUILDERS[family](**params).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        e = evaluate(m, X_va, y_va)
        pred_s = time.perf_counter() - t0
        fitted[name], evals[name] = m, e
        rows.append({"model": name, "config": f"{family} {params}" if params else family,
                     **{k: v for k, v in e.items() if k not in ("proba", "pred")},
                     "fit_s": fit_s, "predict_s": pred_s})
    val_table = pd.DataFrame(rows)
    save_table(val_table.drop(columns=["config"]), "q2_validation_metrics",
               "Finalized Q2 candidates on the VALIDATION split (labels from predict, i.e. the most probable "
               "class). Per-class columns: no = 0, yes = 1. pr_auc = average precision.")
    val_table.to_csv(RESULTS / "tables" / "q2_validation_metrics_with_config.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, (name, e) in zip(axes, evals.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_va, e["pred"]), display_labels=["no", "yes"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_confusion_matrices.pdf")
    plt.close(fig)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for name, e in evals.items():
        RocCurveDisplay.from_predictions(y_va, e["proba"], name=name, ax=a1)
        PrecisionRecallDisplay.from_predictions(y_va, e["proba"], name=name, ax=a2)
    a2.axhline(y_va.mean(), color="grey", ls=":", lw=1)
    a1.set_title("ROC (validation)")
    a2.set_title("Precision-recall (validation)")
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_roc_pr_curves.pdf")
    plt.close(fig)

    # d) class imbalance: controlled interventions, same hyperparameters otherwise, evaluated on VALIDATION
    lr_params = dict(finals["LogisticRegression"][1])
    imb_rows = []
    for label, model in [
        ("LR, no class weights", BUILDERS["LogisticRegression"](**{**lr_params, "class_weight": None})),
        ("LR, class_weight=balanced", BUILDERS["LogisticRegression"](**{**lr_params, "class_weight": "balanced"})),
        ("NB, original training data", BUILDERS[finals["NaiveBayes"][0]](**finals["NaiveBayes"][1])),
        ("NB, training-only random oversampling",
         RandomOversampler(BUILDERS[finals["NaiveBayes"][0]](**finals["NaiveBayes"][1]))),
        ("kNN, original training data", BUILDERS["kNN"](**finals["kNN"][1])),
        ("kNN, training-only random oversampling", RandomOversampler(BUILDERS["kNN"](**finals["kNN"][1]))),
    ]:
        e = evaluate(model.fit(X_tr, y_tr), X_va, y_va)
        cm = confusion_matrix(y_va, e["pred"])
        imb_rows.append({"setting": label, "accuracy": e["accuracy"], "macro_f1": e["macro_f1"],
                         "recall_no": e["recall_no"], "recall_yes": e["recall_yes"],
                         "precision_yes": e["precision_yes"], "FN": int(cm[1, 0]), "FP": int(cm[0, 1])})
    save_table(pd.DataFrame(imb_rows), "q2_imbalance", "Class-imbalance interventions (fitted on TRAIN, "
                                                       "evaluated on VALIDATION, labels from predict).")

    # Decision threshold: chosen on out-of-fold TRAIN probabilities only, then applied to VALIDATION.
    lr_plain = BUILDERS["LogisticRegression"](**{**lr_params, "class_weight": None})
    oof = cross_val_predict(lr_plain, X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=N_JOBS)[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    oof_f1 = [f1_score(y_tr, (oof >= t).astype(int), average="macro") for t in grid]
    t_star = float(grid[int(np.argmax(oof_f1))])
    lr_fit = lr_plain.fit(X_tr, y_tr)
    e_t = evaluate(lr_fit, X_va, y_va, threshold=t_star)
    e_05 = evaluate(lr_fit, X_va, y_va, threshold=0.5)
    thr = pd.DataFrame([{"setting": "LR (no weights), threshold 0.5", "threshold": 0.5,
                         **{k: e_05[k] for k in ("accuracy", "macro_f1", "recall_yes", "precision_yes")}},
                        {"setting": "LR (no weights), threshold tuned on TRAIN OOF", "threshold": t_star,
                         **{k: e_t[k] for k in ("accuracy", "macro_f1", "recall_yes", "precision_yes")}}])
    save_table(thr, "q2_threshold", "Decision-threshold choice for logistic regression: threshold picked on "
                                    "out-of-fold TRAIN probabilities, reported on VALIDATION.")
    val_f1 = [f1_score(y_va, (e_05["proba"] >= t).astype(int), average="macro") for t in grid]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(grid, oof_f1, label="TRAIN out-of-fold")
    ax.plot(grid, val_f1, label="VALIDATION", ls="--")
    ax.axvline(t_star, color="black", lw=1, ls=":", label=f"chosen t = {t_star:.2f}")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("Macro-F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_threshold_curve.pdf")
    plt.close(fig)

    # e) error analysis on VALIDATION for the finalized candidate with the best CV Macro-F1
    cand = max(["LogisticRegression", "NaiveBayes", "kNN"],
               key=lambda n: best.loc[finals[n][0], "cv_macro_f1"])
    e = evals[cand]
    va = df.iloc[get_splits(df)["val"]].copy()
    va["true"], va["pred"], va["p_yes"] = y_va.to_numpy(), e["pred"], e["proba"]
    tr = df.iloc[get_splits(df)["train"]]
    rate_by_emp = tr.groupby("nr.employed")[TARGET].mean()
    regime_cut = float(rate_by_emp[rate_by_emp > 2 * tr[TARGET].mean()].index.max()) + 0.05
    va["regime"] = np.where(va["nr.employed"] < regime_cut, "low employment", "high employment")
    wrong = va[va["true"] != va["pred"]].copy()
    wrong["category"] = wrong.apply(error_category, axis=1, regime_cut=regime_cut)
    cats = wrong["category"].value_counts().rename_axis("category").reset_index(name="count")
    cats["share_of_errors"] = cats["count"] / len(wrong)
    save_table(cats, "q2_error_categories", f"Error categories of {cand} on VALIDATION "
                                            f"({len(wrong)} errors). Regime cut: nr.employed < {regime_cut:.2f}.")
    seg_rows = []
    for col in ["regime", "poutcome", "contact", "contacted_before"]:
        for level, g in va.groupby(col):
            seg_rows.append({"segment": f"{col}={level}", "n": len(g), "positive_rate": g["true"].mean(),
                             "error_rate": (g["true"] != g["pred"]).mean(),
                             "recall_yes": ((g["pred"] == 1) & (g["true"] == 1)).sum() / max(1, (g["true"] == 1).sum())})
    save_table(pd.DataFrame(seg_rows), "q2_error_segments", f"Validation error rate and recall of the positive "
                                                            f"class per segment ({cand}).")
    cols = ["true", "p_yes", "category", "age", "job", "contact", "month", "campaign", "contacted_before",
            "poutcome", "nr.employed", "euribor3m"]
    examples = pd.concat([wrong[wrong["true"] == 1].nsmallest(6, "p_yes"),
                          wrong[wrong["true"] == 0].nlargest(6, "p_yes")])[cols]
    save_table(examples.reset_index(names="row"), "q2_error_examples",
               f"The six most confident false negatives and the six most confident false positives of "
                    f"{cand} on VALIDATION (ranked within each error type).")

    summary = {"finals": finals, "error_analysis_model": cand, "n_val_errors": int(len(wrong)),
               "threshold_oof": t_star, "regime_cut_nr_employed": regime_cut}
    (RESULTS / "q2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for name in ["q2_best_per_family", "q2_validation_metrics", "q2_imbalance", "q2_threshold",
                 "q2_error_categories", "q2_error_segments", "q2_error_examples"]:
        print(f"\n== {name}\n" + pd.read_csv(RESULTS / "tables" / f"{name}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
