"""Q1: dataset audit, split design, stratified vs random sampling, leakage-safe pipeline and a controlled
leakage demonstration. Uses training and validation rows only; the test rows are never read here.

Run from the project root:  .venv/bin/python src/q1_data_prep.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from common import (CATEGORICAL, FIGURES, LEAKY_FEATURE, NUMERIC, RESULTS, SEED, TARGET, get_splits, load_bank,
                    load_bank_raw, make_preprocessor, save_table)

SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------- a) audit
def audit(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in raw.columns:
        s = raw[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "feature": col,
            "type": "numeric" if numeric else "categorical",
            "n_unique": s.nunique(),
            "NaN": int(s.isna().sum()),
            "unknown": int((s == "unknown").sum()) if not numeric else 0,
            "sentinel_999": int((s == 999).sum()) if col == "pdays" else 0,
            "min": s.min() if numeric else "",
            "max": s.max() if numeric else "",
            "top_level_share": round(s.value_counts(normalize=True).iloc[0], 3),
        })
    return pd.DataFrame(rows)


def outlier_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["age", "campaign", "previous", "duration", "cons.conf.idx", "euribor3m"]:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        rows.append({"feature": col, "q1": q1, "q3": q3, "iqr_outliers": n_out, "share": n_out / len(s)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- b) stratified vs random
def split_deviation(y: np.ndarray, stratify: bool, seed: int) -> dict[str, float]:
    idx = np.arange(len(y))
    strat = y if stratify else None
    tv, te = train_test_split(idx, test_size=0.2, stratify=strat, random_state=seed)
    tr, va = train_test_split(tv, test_size=0.25, stratify=y[tv] if stratify else None, random_state=seed)
    p = y.mean()
    return {name: abs(y[part].mean() - p) * 100 for name, part in (("train", tr), ("val", va), ("test", te))}


def sampling_study(y: np.ndarray, n_seeds: int = 500) -> pd.DataFrame:
    """Absolute deviation (percentage points) of each split's positive rate from the full-data rate."""
    rows = []
    for size_label, yy in (("full data", y), ("subsample n=200", None)):
        for seed in range(n_seeds):
            if yy is None:
                rng = np.random.default_rng(seed)
                ys = y[rng.choice(len(y), 200, replace=False)]
            else:
                ys = yy
            for strat in (True, False):
                d = split_deviation(ys, strat, seed)
                rows.append({"setting": size_label, "sampling": "stratified" if strat else "random", "seed": seed,
                             **d, "max_dev": max(d.values())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- d) leakage demonstration
def lr() -> LogisticRegression:
    return LogisticRegression(max_iter=3000)


def cv_summary(name: str, validity: str, estimator, X, y) -> dict:
    res = cross_validate(estimator, X, y, cv=CV, scoring=SCORING, error_score="raise")
    out = {"procedure": name, "validity": validity}
    for k in SCORING:
        out[f"cv_{k}"] = res[f"test_{k}"].mean()
        out[f"cv_{k}_sd"] = res[f"test_{k}"].std()
    return out


def val_scores(fitted, X_val, y_val) -> dict:
    proba = fitted.predict_proba(X_val)[:, 1]
    pred = fitted.predict(X_val)
    return {"val_macro_f1": f1_score(y_val, pred, average="macro"), "val_roc_auc": roc_auc_score(y_val, proba),
            "val_pr_auc": average_precision_score(y_val, proba)}


def leakage_demo(df: pd.DataFrame, splits: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats = NUMERIC + CATEGORICAL
    tr, va = df.iloc[splits["train"]], df.iloc[splits["val"]]
    X_tr, y_tr, X_va, y_va = tr[feats], tr[TARGET], va[feats], va[TARGET]
    rows = []

    # V0: valid reference. All preprocessing is refitted inside each CV training fold.
    valid = Pipeline([("prep", make_preprocessor()), ("clf", lr())])
    r = cv_summary("V0 valid pipeline", "valid", valid, X_tr, y_tr)
    r.update(val_scores(valid.fit(X_tr, y_tr), X_va, y_va))
    rows.append(r)

    # L1 INVALID: imputer/scaler/encoder fitted once on train + validation rows, then CV on the transformed
    # training matrix and evaluation on the transformed validation matrix.
    prep_all = make_preprocessor().fit(pd.concat([X_tr, X_va]))
    Z_tr, Z_va = prep_all.transform(X_tr), prep_all.transform(X_va)
    r = cv_summary("L1 INVALID: preprocessing fitted on TRAIN + VALIDATION", "INVALID", lr(), Z_tr, y_tr)
    r.update(val_scores(lr().fit(Z_tr, y_tr), Z_va, y_va))
    rows.append(r)

    # L2 INVALID: post-outcome predictor. 'duration' is only known after the call, i.e. after the outcome.
    feats_leak = feats + [LEAKY_FEATURE]
    leak = Pipeline([("prep", make_preprocessor(numeric=NUMERIC + [LEAKY_FEATURE])), ("clf", lr())])
    r = cv_summary("L2 INVALID: post-outcome feature 'duration'", "INVALID", leak, tr[feats_leak], y_tr)
    r.update(val_scores(leak.fit(tr[feats_leak], y_tr), va[feats_leak], y_va))
    rows.append(r)
    table = pd.DataFrame(rows)

    # L3 INVALID: feature selection on all rows in a p >> n setting. 200 training rows keep their real labels,
    # but the 5,000 features are pure Gaussian noise, so no real signal exists (true ROC-AUC = 0.5).
    # Repeated over 20 independent draws (row subsample + noise matrix) because one draw is very noisy.
    rng = np.random.default_rng(SEED)
    per_rep = {"valid": [], "INVALID": []}
    for _ in range(20):
        sub = rng.choice(len(y_tr), 200, replace=False)
        y_sub = y_tr.to_numpy()[sub]
        noise = rng.standard_normal((200, 5000))
        sel_inside = Pipeline([("select", SelectKBest(f_classif, k=20)), ("clf", lr())])
        per_rep["valid"].append(cv_summary("", "valid", sel_inside, noise, y_sub))
        selected = SelectKBest(f_classif, k=20).fit(noise, y_sub).transform(noise)
        per_rep["INVALID"].append(cv_summary("", "INVALID", lr(), selected, y_sub))
    noise_rows = []
    names = {"valid": "L3 valid: selection inside each fold (noise only)",
             "INVALID": "L3 INVALID: selection on all 200 rows (noise only)"}
    for validity, reps in per_rep.items():
        rep = pd.DataFrame(reps)
        row = {"procedure": names[validity], "validity": validity, "repeats": len(rep)}
        for k in SCORING:
            row[f"cv_{k}"] = rep[f"cv_{k}"].mean()
            row[f"cv_{k}_sd"] = rep[f"cv_{k}"].std()  # sd of the CV mean across the 20 draws
        noise_rows.append(row)
    return table, pd.DataFrame(noise_rows)


# ---------------------------------------------------------------- e) protocol diagram
def protocol_diagram(sizes: dict[str, int]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec="black", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))

    box(0.1, 4.6, 2.2, 1.0, "Raw UCI file\n41,188 rows\n(semicolon CSV)", "#eeeeee")
    box(2.8, 4.6, 2.4, 1.0, "Stateless cleaning\ndrop 12 duplicates\npdays 999 -> NaN + flag\ndrop 'duration'",
        "#eeeeee")
    box(5.7, 4.6, 2.0, 1.0, f"Stratified split\nseed {SEED}", "#eeeeee")
    arrow(2.3, 5.1, 2.8, 5.1)
    arrow(5.2, 5.1, 5.7, 5.1)
    box(0.3, 2.4, 2.6, 1.2, f"TRAIN (60%)\n{sizes['train']:,} rows\nfit preprocessing\n+ models", "#d6e9f8")
    box(3.7, 2.4, 2.6, 1.2, f"VALIDATION (20%)\n{sizes['val']:,} rows\ntuning, error analysis,\nrobustness", "#fff2cc")
    box(7.1, 2.4, 2.6, 1.2, f"TEST (20%)\n{sizes['test']:,} rows\nlocked until Q5e", "#f8d7d7")
    for x in (1.6, 5.0, 8.4):
        arrow(6.7, 4.6, x, 3.6)
    box(0.3, 0.4, 2.6, 1.3, "5-fold stratified CV\ninside TRAIN:\nimpute/scale/encode\nrefit per fold", "#d6e9f8")
    box(3.7, 0.4, 2.6, 1.3, "Freeze hyperparameters\nand selection rule\n(no test metrics)", "#fff2cc")
    box(7.1, 0.4, 2.6, 1.3, "One final evaluation\nof all frozen\ncandidates", "#f8d7d7")
    arrow(1.6, 2.4, 1.6, 1.7)
    arrow(5.0, 2.4, 5.0, 1.7)
    arrow(6.3, 1.05, 7.1, 1.05)
    arrow(8.4, 2.4, 8.4, 1.7)
    ax.set_title("Experimental protocol for the classification study (Q1, Q2, Q4, Q5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_protocol_diagram.pdf")
    fig.savefig(FIGURES / "q1_protocol_diagram.png", dpi=160)
    plt.close(fig)


def main() -> None:
    raw = load_bank_raw()
    df = load_bank()
    summary: dict = {"raw_rows": len(raw), "raw_columns": raw.shape[1], "exact_duplicates": int(raw.duplicated().sum()),
                     "rows_after_dedup": len(df), "positive_rate": float(df[TARGET].mean())}

    # a) audit
    save_table(audit(raw), "q1_audit", "Dataset audit of bank-additional-full.csv (raw file).")
    save_table(outlier_counts(raw), "q1_outliers", "IQR rule (1.5 x IQR) outlier counts for selected numeric "
                                                    "features.")
    cls = raw["y"].value_counts().rename_axis("class").reset_index(name="count")
    cls["share"] = cls["count"] / cls["count"].sum()
    save_table(cls, "q1_class_distribution", "Class distribution of the target y (raw file).")
    num_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
    corr = raw[num_cols].corr()
    high = [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(num_cols) for b in num_cols[i + 1:]
            if abs(corr.loc[a, b]) >= 0.8]
    save_table(pd.DataFrame(high, columns=["feature_a", "feature_b", "pearson_r"]), "q1_high_correlations",
               "Numeric feature pairs with |r| >= 0.8 (raw file).")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)), num_cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(num_cols)), num_cols, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation of numeric features")
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_numeric_correlation.pdf")
    plt.close(fig)
    # b) split and sampling study
    splits = get_splits(df)
    sizes = {k: len(v) for k, v in splits.items()}
    summary["split_sizes"] = sizes
    summary["split_positive_rate"] = {k: float(df[TARGET].iloc[v].mean()) for k, v in splits.items()}
    rare = df[df["default"] == "yes"].index
    summary["default_yes_rows_per_split"] = {k: int(np.isin(rare, v).sum()) for k, v in splits.items()}

    # Temporal drift, from TRAIN rows only: the file is ordered by contact date (May 2008 - Nov 2010), so the
    # TRAIN row positions are cut into ten equal groups in file order and the positive rate is shown per group.
    tr_pos = np.array(splits["train"])
    chunks = np.array_split(tr_pos, 10)
    rate = [df[TARGET].iloc[c].mean() for c in chunks]
    summary["train_positive_rate_by_row_order_decile"] = [round(float(r), 4) for r in rate]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(range(1, 11), np.array(rate) * 100, color="#4c72b0")
    ax.axhline(df[TARGET].iloc[tr_pos].mean() * 100, color="black", ls="--", lw=1, label="TRAIN overall")
    ax.set_xlabel("Tenth of the TRAIN rows in file order (file is sorted by contact date)")
    ax.set_ylabel("Positive rate (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_positive_rate_by_order.pdf")
    plt.close(fig)

    # Identical model inputs across splits (inputs only: no label and no 'duration'; no test label is read).
    keys = pd.util.hash_pandas_object(df[NUMERIC + CATEGORICAL], index=False).to_numpy()
    train_keys = set(keys[splits["train"]])
    summary["rows_sharing_an_input_vector_with_train"] = {
        k: int(np.isin(keys[splits[k]], list(train_keys)).sum()) for k in ("val", "test")}
    summary["distinct_input_vectors"] = int(len(set(keys)))

    study = sampling_study(df[TARGET].to_numpy())
    agg = (study.groupby(["setting", "sampling"])["max_dev"]
           .agg(mean="mean", p95=lambda s: s.quantile(0.95), worst="max").reset_index())
    save_table(agg, "q1_sampling_deviation", "Largest absolute deviation (percentage points) of a split's "
                                             "positive rate from the positive rate of the data being split (the "
                                             "full data, or each 200-row subsample), over 500 seeds.")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, setting in zip(axes, ["full data", "subsample n=200"]):
        part = study[study.setting == setting]
        ax.boxplot([part[part.sampling == s]["max_dev"] for s in ("stratified", "random")],
                   tick_labels=["stratified", "random"])
        ax.set_title(setting)
        ax.set_ylabel("max |split rate - rate of data split| (pp)")
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_sampling_deviation.pdf")
    plt.close(fig)

    # d) leakage demonstration
    table, noise = leakage_demo(df, splits)
    save_table(table, "q1_leakage_demo", "Controlled leakage demonstration (logistic regression). cv_* columns: "
                                         "5-fold stratified CV on TRAIN (sd across folds); val_* columns: fitted on "
                                         "TRAIN, scored on VALIDATION. L1 fits its preprocessing on TRAIN + "
                                         "VALIDATION. INVALID rows are deliberately wrong and shown only to "
                                         "illustrate leakage. pr_auc = average precision.")
    save_table(noise, "q1_leakage_noise", "Feature selection on all rows vs inside folds, with pure-noise "
                                          "features (no real signal exists): mean over 20 independent draws of the "
                                          "5-fold CV mean; sd across the 20 draws.")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    allrows = pd.concat([table, noise])
    ax.barh(allrows["procedure"], allrows["cv_roc_auc"], xerr=allrows["cv_roc_auc_sd"],
            color=["#c44e52" if v == "INVALID" else "#55a868" for v in allrows["validity"]])
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlabel("5-fold CV ROC-AUC (V0-L2: mean +/- sd across folds; L3: mean +/- sd across 20 draws)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_leakage_demo.pdf")
    plt.close(fig)

    # e) protocol diagram
    protocol_diagram(sizes)
    (RESULTS / "q1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(agg.to_string(index=False))
    print(table.round(4).to_string(index=False))
    print(noise.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
