"""Q3: numerical regression on Ames House Prices (OpenML 42165). Dummy, OLS, Ridge, Lasso, Decision Tree and
Random Forest regressors; complexity and learning curves; Ridge/Lasso regularisation paths; correlated
predictors; validation metrics and residual analysis. The test rows are read only by final_test.py.

Models are fitted on log1p(SalePrice) (the price is right-skewed) through TransformedTargetRegressor, so every
prediction comes back in US dollars. Selection metric: RMSE of log prices (relative error) from 5-fold CV on
TRAIN. MAE / RMSE are reported in dollars, R^2 on the dollar scale.

Run from the project root:  .venv/bin/python src/q3_regression.py
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import FIGURES, RESULTS, SEED, TABLES, save_table, validate_splits, verified_raw

warnings.filterwarnings("ignore", category=ConvergenceWarning)
TARGET = "SalePrice"
SPLITS = RESULTS / "splits_ames.json"
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
N_JOBS = 4


def rmse_log(y, p):
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.clip(p, 0, None))) ** 2)))


def rmse_log_direct(fitted_ttr, X, y) -> float:
    """RMSE of log price from the regressor's own log-scale output, without the expm1 round trip (which
    overflows for wildly extrapolating high-degree polynomials)."""
    return float(np.sqrt(np.mean((np.log1p(y) - fitted_ttr.regressor_.predict(X)) ** 2)))


SCORING = {"rmse_log": make_scorer(rmse_log, greater_is_better=False),
           "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def load_ames() -> pd.DataFrame:
    df = pd.read_csv(verified_raw("ames_openml_42165.csv")).drop(columns=["Id"])
    df["MSSubClass"] = df["MSSubClass"].astype(str)  # a dwelling-type code, not a quantity
    return df


def feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in df.columns if c != TARGET and not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in df.columns if c != TARGET and c not in cat]
    return num, cat


def get_splits(df: pd.DataFrame) -> dict[str, list[int]]:
    """60/20/20, stratified on price quintiles so each split spans the whole price range."""
    if SPLITS.exists():
        s = json.loads(SPLITS.read_text())
        validate_splits(s, len(df))
        return s
    idx = np.arange(len(df))
    bins = pd.qcut(df[TARGET], 5, labels=False)
    tv, te = train_test_split(idx, test_size=0.2, stratify=bins, random_state=SEED)
    tr, va = train_test_split(tv, test_size=0.25, stratify=bins.iloc[tv], random_state=SEED)
    s = {"train": sorted(tr.tolist()), "val": sorted(va.tolist()), "test": sorted(te.tolist())}
    validate_splits(s, len(df))
    SPLITS.write_text(json.dumps(s))
    return s


def preprocessor(num: list[str], cat: list[str], scale: bool = True) -> ColumnTransformer:
    """Numeric: median imputation + missing indicators (+ standardisation for linear models).
    Categorical: NaN becomes its own 'None' level (in Ames NaN mostly means 'no garage/basement/pool'),
    one-hot with levels seen fewer than 10 times in training merged into an 'infrequent' column; a level never
    seen in training goes to that column when the feature has one, otherwise it is encoded as all zeros.
    Columns that are entirely missing in a training fold are kept (as the constant 'None')."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None",
                                                  keep_empty_features=True)),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                                  sparse_output=False))])
    return ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)])


def model(reg, num, cat, scale=True):
    return TransformedTargetRegressor(regressor=Pipeline([("prep", preprocessor(num, cat, scale)), ("reg", reg)]),
                                      func=np.log1p, inverse_func=np.expm1)


def cv_row(name, est, X, y, extra=None) -> dict:
    res = cross_validate(est, X, y, cv=CV, scoring=SCORING, n_jobs=N_JOBS, return_train_score=True,
                         error_score="raise")
    return {"model": name, **(extra or {}), "cv_rmse_log": -res["test_rmse_log"].mean(),
            "cv_rmse_log_sd": res["test_rmse_log"].std(), "train_rmse_log": -res["train_rmse_log"].mean(),
            "cv_rmse_usd": -res["test_rmse"].mean(), "cv_mae_usd": -res["test_mae"].mean(),
            "cv_r2": res["test_r2"].mean()}


def scores(y, p) -> dict:
    return {"MAE_usd": mean_absolute_error(y, p), "RMSE_usd": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p), "RMSE_log": rmse_log(y, p)}


def main() -> None:
    df = load_ames()
    num, cat = feature_types(df)
    s = get_splits(df)
    tr, va = df.iloc[s["train"]], df.iloc[s["val"]]
    X_tr, y_tr, X_va, y_va = tr.drop(columns=TARGET), tr[TARGET], va.drop(columns=TARGET), va[TARGET]
    summary = {"rows": len(df), "numeric_features": len(num), "categorical_features": len(cat),
               "split_sizes": {k: len(v) for k, v in s.items()}}

    # a) audit. Missingness uses only the inputs of the full file; everything that involves SalePrice (target
    # distribution, target correlations, the outlier plot) uses TRAIN rows only, so no held-out price is seen.
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    none_means_absent = {"PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", "GarageFinish",
                         "GarageQual", "GarageCond", "GarageYrBlt", "BsmtExposure", "BsmtFinType2", "BsmtFinType1",
                         "BsmtCond", "BsmtQual", "MasVnrType"}
    save_table(pd.DataFrame({"feature": miss.index, "missing": miss.values, "share": miss.values / len(df),
                             "meaning": ["feature absent (per data documentation)" if c in none_means_absent
                                         else "value not recorded" for c in miss.index]}),
               "q3_missing", "Ames: features with missing values (inputs of the full file, 1,460 rows; "
                             "SalePrice has none).")
    y = y_tr
    summary["target_train"] = {"mean": float(y.mean()), "median": float(y.median()), "min": float(y.min()),
                               "max": float(y.max()), "skew": float(y.skew()),
                               "skew_log1p": float(np.log1p(y).skew())}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.hist(y / 1000, bins=50, color="#4c72b0")
    a1.set_xlabel("SalePrice (k$)")
    a1.set_title(f"raw, skew = {y.skew():.2f}")
    a2.hist(np.log1p(y), bins=50, color="#55a868")
    a2.set_xlabel("log1p(SalePrice)")
    a2.set_title(f"log1p, skew = {np.log1p(y).skew():.2f}")
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_target_distribution.pdf")
    plt.close(fig)
    corr = tr[num + [TARGET]].corr()
    top_t = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).head(10)
    save_table(pd.DataFrame({"feature": top_t.index, "abs_r_with_SalePrice": top_t.values}),
               "q3_target_correlations", "Ames: numeric features most correlated with SalePrice (Pearson, TRAIN "
                                         "rows).")
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if abs(corr.loc[a, b]) >= 0.8]
    save_table(pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]), "q3_high_correlations",
               "Ames: numeric predictor pairs with |r| >= 0.8 (TRAIN rows).")
    # Houses above 4,000 sq ft (flagged as unusual sales in the data documentation): prices from TRAIN only;
    # for the held-out splits only the count of such inputs is recorded.
    big = tr[tr["GrLivArea"] > 4000][["GrLivArea", "SalePrice", "SaleCondition", "OverallQual"]]
    summary["grlivarea_over_4000_train"] = big.reset_index(names="row").to_dict(orient="records")
    summary["grlivarea_over_4000_count"] = {k: int((df.iloc[v]["GrLivArea"] > 4000).sum()) for k, v in s.items()}
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(tr["GrLivArea"], y / 1000, s=6, alpha=0.5)
    ax.scatter(big["GrLivArea"], big["SalePrice"] / 1000, s=30, color="red", label="GrLivArea > 4000")
    ax.set_xlabel("GrLivArea (sq ft)")
    ax.set_ylabel("SalePrice (k$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_outliers_grlivarea.pdf")
    plt.close(fig)

    # b) + d) models; Ridge / Lasso strength chosen by 5-fold CV on TRAIN
    rows = [cv_row("Dummy (mean of log price)", model(DummyRegressor(), num, cat), X_tr, y_tr),
            cv_row("OLS", model(LinearRegression(), num, cat), X_tr, y_tr)]
    alphas_r = np.logspace(-2, 4, 25)
    alphas_l = np.logspace(-5, 0, 21)
    path = []
    for a in alphas_r:
        path.append(cv_row("Ridge", model(Ridge(alpha=a), num, cat), X_tr, y_tr, {"alpha": a}))
    for a in alphas_l:
        path.append(cv_row("Lasso", model(Lasso(alpha=a, max_iter=50000), num, cat), X_tr, y_tr, {"alpha": a}))
    path = pd.DataFrame(path)
    path.to_csv(TABLES / "q3_alpha_path.csv", index=False)
    best_alpha = {m: float(path.loc[path[path.model == m]["cv_rmse_log"].idxmin(), "alpha"]) for m in
                  ("Ridge", "Lasso")}
    rows += [path.loc[path[path.model == m]["cv_rmse_log"].idxmin()].to_dict() for m in ("Ridge", "Lasso")]
    dt_rows = [cv_row("DecisionTree", model(DecisionTreeRegressor(max_depth=d, min_samples_leaf=msl,
                                                                  random_state=SEED), num, cat, scale=False),
                      X_tr, y_tr, {"max_depth": d, "min_samples_leaf": msl})
               for d in [3, 5, 8, 12, None] for msl in [1, 5, 20]]
    rf_rows = [cv_row("RandomForest", model(RandomForestRegressor(n_estimators=300, max_features=mf,
                                                                  min_samples_leaf=msl, random_state=SEED,
                                                                  n_jobs=1), num, cat, scale=False),
                      X_tr, y_tr, {"max_features": mf, "min_samples_leaf": msl})
               for mf in [0.2, 0.33, 0.5, 1.0] for msl in [1, 3]]
    pd.DataFrame(dt_rows + rf_rows).to_csv(TABLES / "q3_tree_grids.csv", index=False)
    best_dt = min(dt_rows, key=lambda r: r["cv_rmse_log"])
    best_rf = min(rf_rows, key=lambda r: r["cv_rmse_log"])
    rows += [best_dt, best_rf]
    cvtab = pd.DataFrame(rows)
    def show(v):
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    cvtab["config"] = cvtab.apply(lambda r: ", ".join(f"{k}={show(r[k])}" for k in (
        "alpha", "max_depth", "min_samples_leaf", "max_features") if k in r and pd.notna(r[k])), axis=1)
    save_table(cvtab[["model", "config", "train_rmse_log", "cv_rmse_log", "cv_rmse_log_sd", "cv_rmse_usd",
                      "cv_mae_usd", "cv_r2"]], "q3_cv_results",
               "Ames: 5-fold CV on TRAIN (selection by CV RMSE of log price; dollar metrics on the original scale).")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, m in zip(axes, ("Ridge", "Lasso")):
        p = path[path.model == m]
        ax.plot(p.alpha, p.cv_rmse_log, marker="o", ms=3, label="CV")
        ax.plot(p.alpha, p.train_rmse_log, marker="o", ms=3, ls=":", label="train folds")
        ax.fill_between(p.alpha, p.cv_rmse_log - p.cv_rmse_log_sd, p.cv_rmse_log + p.cv_rmse_log_sd, alpha=0.2)
        ax.axvline(best_alpha[m], color="black", lw=1, ls="--", label=f"chosen alpha = {best_alpha[m]:.3g}")
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("RMSE (log price)")
        ax.set_title(m)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_alpha_cv_curves.pdf")
    plt.close(fig)

    # d) coefficient paths, sparsity and correlated predictors (fitted on TRAIN, standardised features)
    def fitted_coefs(reg):
        m = model(reg, num, cat).fit(X_tr, y_tr)
        pipe = m.regressor_
        return pd.Series(pipe[-1].coef_, index=pipe[0].get_feature_names_out())

    coef_paths = {m: [] for m in ("Ridge", "Lasso")}
    for a in alphas_r:
        coef_paths["Ridge"].append(fitted_coefs(Ridge(alpha=a)))
    for a in alphas_l:
        coef_paths["Lasso"].append(fitted_coefs(Lasso(alpha=a, max_iter=50000)))
    nnz = pd.DataFrame({"alpha": alphas_l, "nonzero_coefficients": [int((c.abs() > 1e-10).sum())
                                                                     for c in coef_paths["Lasso"]]})
    nnz.to_csv(TABLES / "q3_lasso_sparsity.csv", index=False)
    watch = ["num__GrLivArea", "num__TotRmsAbvGrd", "num__GarageCars", "num__GarageArea", "num__TotalBsmtSF",
             "num__1stFlrSF", "num__OverallQual", "num__YearBuilt"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, m, al in [(axes[0], "Ridge", alphas_r), (axes[1], "Lasso", alphas_l)]:
        C = pd.DataFrame(coef_paths[m])
        for f in watch:
            ax.plot(al, C[f], label=f.replace("num__", ""))
        ax.axvline(best_alpha[m], color="black", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("coefficient (log price per 1 sd)")
        ax.set_title(f"{m} coefficient paths")
    axes[0].legend(fontsize=6)
    axes[2].plot(nnz.alpha, nnz.nonzero_coefficients, marker="o", ms=3)
    axes[2].axvline(best_alpha["Lasso"], color="black", lw=1, ls="--")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("alpha")
    axes[2].set_ylabel("non-zero coefficients")
    axes[2].set_title(f"Lasso sparsity (of {len(coef_paths['Lasso'][0])} features)")
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_coefficient_paths.pdf")
    plt.close(fig)

    # Coefficient stability under bootstrap resampling of TRAIN for correlated pairs: OLS vs Ridge vs Lasso
    rng = np.random.default_rng(SEED)
    regs = {"OLS": lambda: LinearRegression(), "Ridge": lambda: Ridge(alpha=best_alpha["Ridge"]),
            "Lasso": lambda: Lasso(alpha=best_alpha["Lasso"], max_iter=50000)}
    boot = {k: [] for k in regs}
    for _ in range(50):
        b = rng.integers(0, len(X_tr), len(X_tr))
        for k, make in regs.items():
            m = model(make(), num, cat).fit(X_tr.iloc[b], y_tr.iloc[b])
            boot[k].append(pd.Series(m.regressor_[-1].coef_, index=m.regressor_[0].get_feature_names_out()))
    stab = []
    for f in watch:
        row = {"feature": f.replace("num__", "")}
        for k in regs:
            vals = pd.DataFrame(boot[k])[f]
            row[f"{k}_mean"] = vals.mean()
            row[f"{k}_sd"] = vals.std()
            if k == "Lasso":
                row["Lasso_zero_share"] = float((vals.abs() < 1e-10).mean())
        stab.append(row)
    save_table(pd.DataFrame(stab), "q3_coef_stability", "Coefficients (log price per 1 sd of the feature) over "
                                                        "50 bootstrap resamples of TRAIN: mean and sd. "
                                                        "Correlated pairs: GrLivArea/TotRmsAbvGrd, "
                                                        "GarageCars/GarageArea, TotalBsmtSF/1stFlrSF.",
               floatfmt="{:.4f}")
    summary["lasso_nonzero_at_best_alpha"] = int(
        nnz.loc[(nnz.alpha - best_alpha["Lasso"]).abs().idxmin(), "nonzero_coefficients"])
    summary["n_features_after_encoding"] = int(len(coef_paths["Lasso"][0]))

    # c) under- and overfitting: tree depth, polynomial degree, learning curves (TRAIN vs VALIDATION)
    depth_rows = []
    for d in range(1, 21):
        m = model(DecisionTreeRegressor(max_depth=d, random_state=SEED), num, cat, scale=False).fit(X_tr, y_tr)
        depth_rows.append({"max_depth": d, "train": rmse_log_direct(m, X_tr, y_tr),
                           "validation": rmse_log_direct(m, X_va, y_va)})
    poly_feats = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "YearBuilt", "FullBath"]
    poly_rows = []
    for deg in range(1, 6):
        reg = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                        ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
                        ("scale2", StandardScaler()), ("ols", LinearRegression())])
        m = TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)
        m.fit(X_tr[poly_feats], y_tr)
        poly_rows.append({"degree": deg, "n_terms": int(m.regressor_["poly"].n_output_features_),
                          "train": rmse_log_direct(m, X_tr[poly_feats], y_tr),
                          "validation": rmse_log_direct(m, X_va[poly_feats], y_va)})
    save_table(pd.DataFrame(depth_rows), "q3_depth_curve", "Ames decision tree: RMSE (log price) vs depth.")
    save_table(pd.DataFrame(poly_rows), "q3_poly_curve", "Ames OLS on six strong numeric features: RMSE (log "
                                                         "price) vs polynomial degree.")
    sizes = np.linspace(0.1, 1.0, 8)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    d = pd.DataFrame(depth_rows)
    axes[0].plot(d.max_depth, d.train, marker="o", ms=3, label="train")
    axes[0].plot(d.max_depth, d.validation, marker="o", ms=3, label="validation")
    axes[0].set_xlabel("tree max_depth")
    axes[0].set_title("Complexity: decision tree depth")
    pdf = pd.DataFrame(poly_rows)
    axes[1].plot(pdf.degree, pdf.train, marker="o", label="train")
    axes[1].plot(pdf.degree, pdf.validation, marker="o", label="validation")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("polynomial degree (6 features, OLS)")
    axes[1].set_title("Complexity: polynomial degree")
    for name, est, ls in [("Ridge", model(Ridge(alpha=best_alpha["Ridge"]), num, cat), "-"),
                          ("DecisionTree depth 20", model(DecisionTreeRegressor(max_depth=20, random_state=SEED),
                                                          num, cat, scale=False), "--")]:
        n, trs, vas = learning_curve(est, X_tr, y_tr, cv=CV, train_sizes=sizes, n_jobs=N_JOBS,
                                     scoring=SCORING["rmse_log"])
        line, = axes[2].plot(n, -vas.mean(1), ls=ls, marker="o", ms=3, label=f"{name}: CV")
        axes[2].plot(n, -trs.mean(1), ls=ls, marker="x", ms=3, color=line.get_color(), alpha=0.6,
                     label=f"{name}: train")
    axes[2].set_xlabel("training rows")
    axes[2].set_title("Learning curves (5-fold CV in TRAIN)")
    for ax in axes:
        ax.set_ylabel("RMSE (log price)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_complexity_learning_curves.pdf")
    plt.close(fig)

    # e) finalized models: refit on TRAIN, evaluate on VALIDATION, residual analysis
    finals = {"Dummy": model(DummyRegressor(), num, cat), "OLS": model(LinearRegression(), num, cat),
              "Ridge": model(Ridge(alpha=best_alpha["Ridge"]), num, cat),
              "Lasso": model(Lasso(alpha=best_alpha["Lasso"], max_iter=50000), num, cat),
              "DecisionTree": model(DecisionTreeRegressor(max_depth=best_dt["max_depth"],
                                                          min_samples_leaf=best_dt["min_samples_leaf"],
                                                          random_state=SEED), num, cat, scale=False),
              "RandomForest": model(RandomForestRegressor(n_estimators=300, max_features=best_rf["max_features"],
                                                          min_samples_leaf=best_rf["min_samples_leaf"],
                                                          random_state=SEED, n_jobs=-1), num, cat, scale=False)}
    val_rows, preds = [], {}
    for name, m in finals.items():
        m.fit(X_tr, y_tr)
        preds[name] = m.predict(X_va)
        val_rows.append({"model": name, **scores(y_va, preds[name])})
    val = pd.DataFrame(val_rows)
    save_table(val, "q3_validation_metrics", "Ames VALIDATION metrics (MAE and RMSE in US dollars, R^2 on the "
                                             "dollar scale, RMSE_log on log1p prices).", floatfmt="{:,.3f}")
    # Sensitivity analysis only (the main results above keep every row): the same fitted models scored on the
    # validation rows without houses above 4,000 sq ft, which the data's author flags as unusual sales.
    keep = (X_va["GrLivArea"] <= 4000).to_numpy()
    summary["validation_rows_over_4000_sqft"] = int((~keep).sum())
    sens = pd.DataFrame([{"model": n, **scores(y_va[keep], p[keep])} for n, p in preds.items()])
    save_table(sens, "q3_validation_metrics_sensitivity", "Sensitivity analysis: VALIDATION metrics of the same "
                                                          "models without houses above 4,000 sq ft "
                                                          f"({int((~keep).sum())} row).", floatfmt="{:,.3f}")
    frozen = {"Ridge_alpha": best_alpha["Ridge"], "Lasso_alpha": best_alpha["Lasso"],
              "DecisionTree": {k: best_dt[k] for k in ("max_depth", "min_samples_leaf")},
              "RandomForest": {k: best_rf[k] for k in ("max_features", "min_samples_leaf")}}
    (RESULTS / "q3_final_params.json").write_text(json.dumps(frozen, indent=2, default=str) + "\n")
    best_name = val.loc[val[val.model != "Dummy"]["RMSE_log"].idxmin(), "model"]
    best_cv_name = cvtab.loc[cvtab["cv_rmse_log"].idxmin(), "model"]
    summary["best_by_cv"] = best_cv_name
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, name in enumerate(dict.fromkeys([best_cv_name, "RandomForest"])):
        p = preds[name]
        ax = axes[0, col]
        ax.scatter(y_va / 1000, p / 1000, s=8, alpha=0.6)
        lim = [0, max(y_va.max(), p.max()) / 1000 * 1.05]
        ax.plot(lim, lim, color="black", lw=1)
        ax.set_xlabel("actual (k$)")
        ax.set_ylabel("predicted (k$)")
        ax.set_title(f"{name}: predicted vs actual (validation)")
        ax = axes[1, col]
        ax.scatter(p / 1000, (y_va - p) / 1000, s=8, alpha=0.6)
        ax.axhline(0, color="black", lw=1)
        ax.set_xlabel("predicted (k$)")
        ax.set_ylabel("residual = actual - predicted (k$)")
        ax.set_title(f"{name}: residuals vs predictions")
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_pred_vs_actual_residuals.pdf")
    plt.close(fig)
    res = va.copy()
    res["predicted"] = preds[best_cv_name]
    res["residual"] = res[TARGET] - res["predicted"]
    res["abs_log_residual"] = (np.log1p(res[TARGET]) - np.log1p(res["predicted"])).abs()
    top = res.nlargest(8, "abs_log_residual")[["SalePrice", "predicted", "residual", "abs_log_residual",
                                               "GrLivArea", "OverallQual", "OverallCond", "YearBuilt",
                                               "Neighborhood", "SaleCondition", "MSZoning", "LotArea"]]
    save_table(top.reset_index(names="row"), "q3_large_residuals", f"Eight largest VALIDATION residuals of "
                                                                   f"{best_cv_name} (by absolute log residual).",
               floatfmt="{:,.2f}")
    sc = res.groupby("SaleCondition").agg(n=("residual", "size"), mean_residual=("residual", "mean"),
                                          mean_abs_log_residual=("abs_log_residual", "mean")).reset_index()
    save_table(sc, "q3_residuals_by_salecondition", f"{best_cv_name} VALIDATION residuals by SaleCondition.",
               floatfmt="{:,.3f}")
    q = pd.qcut(res["predicted"], 5)
    band = res.groupby(q, observed=True).agg(n=("residual", "size"), mean_residual=("residual", "mean"),
                                             sd_residual=("residual", "std")).reset_index()
    band["predicted_band"] = band["predicted"].astype(str)
    save_table(band.drop(columns="predicted")[["predicted_band", "n", "mean_residual", "sd_residual"]],
               "q3_residuals_by_band", f"{best_cv_name} VALIDATION residual mean and spread per predicted-price "
                                       f"quintile (dollars).", floatfmt="{:,.0f}")

    summary.update({"best_alpha": best_alpha, "best_dt": {k: best_dt[k] for k in ("max_depth", "min_samples_leaf")},
                    "best_rf": {k: best_rf[k] for k in ("max_features", "min_samples_leaf")},
                    "best_on_validation": best_name})
    (RESULTS / "q3_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    for n in ["q3_missing", "q3_target_correlations", "q3_high_correlations", "q3_cv_results", "q3_coef_stability",
              "q3_depth_curve", "q3_poly_curve", "q3_validation_metrics", "q3_validation_metrics_sensitivity",
              "q3_large_residuals",
              "q3_residuals_by_salecondition", "q3_residuals_by_band"]:
        print(f"\n== {n}\n" + pd.read_csv(TABLES / f"{n}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
