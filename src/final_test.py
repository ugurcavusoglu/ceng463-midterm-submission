"""Q5e (and the Q3 counterpart): the single final evaluation on the untouched TEST rows.

Hyperparameters and the selection rule are frozen in results/q2_final_params.json, q4_final_params.json,
q5_frozen_selection.json and q3_final_params.json. Before any TEST row is read, a preflight checks that every frozen
input exists, that each candidate equals its Q2/Q4 tuned configuration, that the selected model is the highest
weighted total of the Q5 table, that the Q3 parameters are complete, that the package versions match
results/environment.json, and that both splits are valid. The script then creates results/final_test_lock.json
exclusively (only one first run can proceed) with the SHA-256 of the frozen files, the Q5 decision tables, the split
files, the raw data, the environment record and every src/*.py file. After all outputs are written it publishes
results/final_test_done.json atomically, adding the SHA-256 of each output.

TEST is scored only once. When results/final_test_done.json exists, the script only verifies that no frozen input
or output has changed and prints the saved tables; it never scores TEST again. A lock without a done record means
an interrupted first run and is refused.

Each frozen candidate (plus the Q2 majority-class Dummy as a reference) is refitted on TRAIN + VALIDATION with its
frozen hyperparameters and scored once on TEST. Labels come from the model's own predict() (the same rule used
on validation); probabilities are used only for ROC-AUC and average precision.

Run from the project root (last step):  .venv/bin/python src/final_test.py
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeRegressor

import q3_regression as q3
from common import FIGURES, RAW, RESULTS, ROOT, SEED, SPLITS_FILE, TABLES, get_splits, load_bank, save_table, xy
from models import BUILDERS

FROZEN = ([RESULTS / "q2_final_params.json", RESULTS / "q4_final_params.json", RESULTS / "q5_frozen_selection.json",
           RESULTS / "q3_final_params.json", TABLES / "q5_multicriteria.csv", TABLES / "q5_cost.csv",
           SPLITS_FILE, q3.SPLITS, RAW / "MANIFEST.json", RAW / "bank-additional-full.csv",
           RAW / "ames_openml_42165.csv", RESULTS / "environment.json"]
          + sorted((ROOT / "src").glob("*.py")))
LOCK = RESULTS / "final_test_lock.json"
SUMMARY = RESULTS / "final_test_summary.json"
DONE = RESULTS / "final_test_done.json"
N_BOOT = 2000


def sha256(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p) -> str:
    return str(p.relative_to(ROOT))


OUTPUT_NAMES = ["final_test_classification", "final_test_selected_ci", "final_test_regression"]
OUTPUTS = ([SUMMARY] + [TABLES / f"{n}.{ext}" for n in OUTPUT_NAMES for ext in ("csv", "tex")]
           + [FIGURES / "final_test_confusion_selected.pdf"])


def preflight() -> None:
    """Checks every frozen input before any TEST row is read; nothing is locked if this fails."""
    def refuse(why: str):
        sys.exit(f"REFUSED before opening TEST: {why}")
    missing = [rel(p) for p in FROZEN if not p.is_file()]
    if missing:
        refuse(f"missing frozen inputs: {', '.join(missing)}")
    frozen = json.loads((RESULTS / "q5_frozen_selection.json").read_text())
    q2 = json.loads((RESULTS / "q2_final_params.json").read_text())
    q4 = json.loads((RESULTS / "q4_final_params.json").read_text())
    q3p = json.loads((RESULTS / "q3_final_params.json").read_text())
    tuned = {**q2, **q4}
    for name, cfg in frozen["candidates"].items():
        if cfg[0] not in BUILDERS or tuned.get(name) != cfg:
            refuse(f"candidate {name} does not match its Q2/Q4 tuned configuration.")
    if q2.get("Dummy", [None])[0] not in BUILDERS:
        refuse("the Q2 Dummy configuration is missing.")
    mc = pd.read_csv(TABLES / "q5_multicriteria.csv").set_index("model")
    if set(frozen["candidates"]) != set(mc.index) or mc["weighted_total"].idxmax() != frozen["selected"]:
        refuse("the selected model is not the highest weighted total of q5_multicriteria.csv.")
    if not ({"Ridge_alpha", "Lasso_alpha"} <= q3p.keys() and {"max_depth", "min_samples_leaf"} <= q3p["DecisionTree"].keys()
            and {"max_features", "min_samples_leaf"} <= q3p["RandomForest"].keys()):
        refuse("q3_final_params.json is incomplete.")
    env = json.loads((RESULTS / "environment.json").read_text())
    live = {"Python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__}
    diff = [f"{k} {env.get(k)} -> {v}" for k, v in live.items() if env.get(k) != v]
    if diff:
        refuse(f"the environment differs from results/environment.json: {', '.join(diff)}")
    get_splits(load_bank())          # validates the Bank split (disjoint, complete, in range) on the verified data
    q3.get_splits(q3.load_ames())    # validates the Ames split
    print(f"Preflight passed: {len(FROZEN)} frozen inputs; candidates Dummy + {list(frozen['candidates'])}; "
          f"selected {frozen['selected']}.")


def verify_done() -> None:
    """The TEST set has already been evaluated: verify the saved record and outputs, never score TEST again."""
    done = json.loads(DONE.read_text())
    hashes = {rel(p): sha256(p) for p in FROZEN}
    problems = sorted(k for k in hashes.keys() | done["frozen_sha256"].keys()
                      if hashes.get(k) != done["frozen_sha256"].get(k))
    if set(done["outputs_sha256"]) != {rel(p) for p in OUTPUTS}:
        problems.append("the list of recorded outputs")
    problems += sorted(k for k, v in done["outputs_sha256"].items()
                       if not (ROOT / k).is_file() or sha256(ROOT / k) != v)
    if problems:
        sys.exit(f"REFUSED: files changed after the single TEST evaluation of {done['first_run_utc']}: "
                 f"{', '.join(problems)}. The test evaluation is final.")
    print(f"TEST was evaluated once on {done['first_run_utc']}; all frozen inputs and outputs are unchanged. "
          "Not scoring TEST again.")


def claim_lock() -> dict:
    """Creates the lock exclusively, so only one first run can proceed."""
    record = {"first_run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "frozen_sha256": {rel(p): sha256(p) for p in FROZEN}}
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit("REFUSED: results/final_test_lock.json exists without results/final_test_done.json, so a first "
                 "run started and did not complete (or is still running). Inspect it manually.")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    return record


def mark_done(record: dict) -> None:
    """Publishes the completion record atomically (write a temporary file, then rename)."""
    done = {**record, "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "outputs_sha256": {rel(p): sha256(p) for p in OUTPUTS}}
    tmp = DONE.with_suffix(".tmp")
    tmp.write_text(json.dumps(done, indent=2) + "\n")
    os.replace(tmp, DONE)


def records(table: pd.DataFrame) -> list[dict]:
    """Full-precision rows for the JSON summary; a missing value becomes null (strict JSON has no NaN)."""
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for r in table.to_dict(orient="records")]


def classification() -> tuple[dict, dict, np.ndarray]:
    df = load_bank()
    s = get_splits(df)
    X_fit, y_fit = xy(df, s["train"] + s["val"])
    X_te, y_te = xy(df, s["test"])
    frozen = json.loads((RESULTS / "q5_frozen_selection.json").read_text())
    q2 = json.loads((RESULTS / "q2_final_params.json").read_text())
    candidates = {"Dummy": q2["Dummy"], **frozen["candidates"]}
    val = pd.read_csv(TABLES / "q5_multicriteria.csv").set_index("model")
    rows, preds = [], {}
    for name, (fam, p) in candidates.items():
        m = BUILDERS[fam](**p).fit(X_fit, y_fit)
        proba = m.predict_proba(X_te)[:, 1]
        pred = m.predict(X_te)
        preds[name] = pred
        rows.append({"model": name, "selected": "yes" if name == frozen["selected"] else "",
                     "repeated_cv_macro_f1 (TRAIN)": val.loc[name, "performance_raw"] if name in val.index else np.nan,
                     "test_accuracy": accuracy_score(y_te, pred), "test_macro_f1": f1_score(y_te, pred, average="macro"),
                     "test_roc_auc": roc_auc_score(y_te, proba), "test_pr_auc": average_precision_score(y_te, proba),
                     "test_recall_yes": recall_score(y_te, pred), "test_recall_no": recall_score(y_te, pred, pos_label=0)})
    table = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    sel = frozen["selected"]
    rng = np.random.default_rng(SEED)
    yt = y_te.to_numpy()
    boots = [f1_score(yt[i], preds[sel][i], average="macro") for i in
             (rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT))]
    ci = {"model": sel, "test_macro_f1": f1_score(yt, preds[sel], average="macro"),
          "ci95_low": float(np.percentile(boots, 2.5)), "ci95_high": float(np.percentile(boots, 97.5)),
          "resamples": N_BOOT, "sampling_unit": "test example (row)"}
    tables = {"final_test_classification": (table, "Final, single TEST evaluation of the frozen classification "
                                                   "candidates and the majority-class Dummy reference (refitted on "
                                                   "TRAIN + VALIDATION). Labels from each model's predict; ROC-AUC "
                                                   "and pr_auc (average precision) from predicted probabilities. "
                                                   "repeated_cv_macro_f1 is the Q5 criterion on TRAIN (Dummy was "
                                                   "not a Q5 candidate).", {}),
              "final_test_selected_ci": (pd.DataFrame([ci]), "Bootstrap 95% CI of the selected model's TEST "
                                                             f"Macro-F1 ({N_BOOT} row resamples).", {})}
    summary = {"selected": sel, "ci": ci, "table": records(table)}
    return summary, tables, confusion_matrix(yt, preds[sel])


def regression() -> tuple[dict, dict]:
    df = q3.load_ames()
    num, cat = q3.feature_types(df)
    s = q3.get_splits(df)
    fit = df.iloc[s["train"] + s["val"]]
    te = df.iloc[s["test"]]
    X_fit, y_fit = fit.drop(columns=q3.TARGET), fit[q3.TARGET]
    X_te, y_te = te.drop(columns=q3.TARGET), te[q3.TARGET]
    fp = json.loads((RESULTS / "q3_final_params.json").read_text())
    dt, rf = fp["DecisionTree"], fp["RandomForest"]
    as_int = lambda v: None if v in (None, "None") or (isinstance(v, float) and np.isnan(v)) else int(v)
    models = {
        "Dummy": q3.model(DummyRegressor(), num, cat),
        "OLS": q3.model(LinearRegression(), num, cat),
        "Ridge": q3.model(Ridge(alpha=fp["Ridge_alpha"]), num, cat),
        "Lasso": q3.model(Lasso(alpha=fp["Lasso_alpha"], max_iter=50000), num, cat),
        "DecisionTree": q3.model(DecisionTreeRegressor(max_depth=as_int(dt["max_depth"]),
                                                       min_samples_leaf=as_int(dt["min_samples_leaf"]),
                                                       random_state=SEED), num, cat, scale=False),
        "RandomForest": q3.model(RandomForestRegressor(n_estimators=300, max_features=float(rf["max_features"]),
                                                       min_samples_leaf=as_int(rf["min_samples_leaf"]),
                                                       random_state=SEED, n_jobs=-1), num, cat, scale=False),
    }
    keep = (X_te["GrLivArea"] <= 4000).to_numpy()
    rows = []
    for name, m in models.items():
        p = m.fit(X_fit, y_fit).predict(X_te)
        rows.append({"model": name, **q3.scores(y_te, p),
                     **{f"{k} (<=4000 sq ft)": v for k, v in q3.scores(y_te[keep], p[keep]).items()
                        if k in ("RMSE_usd", "R2")}})
    table = pd.DataFrame(rows)
    tables = {"final_test_regression": (table, "Final, single TEST evaluation of the frozen Q3 models (refitted on "
                                               "TRAIN + VALIDATION). Last two columns: without houses above 4,000 "
                                               f"sq ft ({int((~keep).sum())} test rows).", {"floatfmt": "{:,.3f}"})}
    summary = {"test_rows_over_4000_sqft": int((~keep).sum()), "table": records(table)}
    return summary, tables


def write_outputs(tables: dict, cm: np.ndarray, selected: str) -> None:
    for name, (df, caption, kw) in tables.items():
        save_table(df, name, caption, **kw)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"TEST: {selected}")
    fig.tight_layout()
    fig.savefig(FIGURES / "final_test_confusion_selected.pdf")
    plt.close(fig)


def main() -> None:
    if DONE.exists():
        verify_done()
        for name in OUTPUT_NAMES:
            print(f"\n== {name}\n" + pd.read_csv(TABLES / f"{name}.csv").round(4).to_string(index=False))
        return
    preflight()
    record = claim_lock()
    cls, cls_tables, cm = classification()
    reg, reg_tables = regression()
    text = json.dumps({"classification": cls, "regression": reg}, indent=2, allow_nan=False) + "\n"
    tables = {**cls_tables, **reg_tables}
    write_outputs(tables, cm, cls["selected"])
    SUMMARY.write_text(text)
    mark_done(record)
    print("Single TEST evaluation complete: outputs written and recorded in results/final_test_done.json.")
    for name, (df, _, _) in tables.items():
        print(f"\n== {name}\n" + df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
