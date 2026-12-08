"""Shared data loading, fixed split and leakage-safe preprocessing for the classification study (Q1, Q2, Q4, Q5).

Every transformation that learns a statistic (imputation medians, scaling, one-hot vocabularies) lives inside an
sklearn Pipeline, so it is fitted on the training rows only (or on the training fold inside cross-validation).
The only steps applied before the split are row-wise and stateless: duplicate removal and the pdays sentinel recode.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
SPLITS_FILE = RESULTS / "splits_bank.json"

SEED = 463
TARGET = "y"
# Known only after the call has ended; UCI's own notes say to drop it for a realistic model.
LEAKY_FEATURE = "duration"
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week",
               "poutcome"]
NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m",
           "nr.employed", "contacted_before"]

for _d in (TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)


def verified_raw(name: str) -> Path:
    """Path of a raw data file after checking its SHA-256 against data/raw/MANIFEST.json (dataset identity)."""
    path = RAW / name
    manifest = json.loads((RAW / "MANIFEST.json").read_text())
    expected = next(v["sha256"] for v in manifest.values() if v["file"].endswith(name))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"{name}: SHA-256 {actual} does not match the manifest ({expected})")
    return path


def load_bank_raw() -> pd.DataFrame:
    """The file exactly as UCI ships it (semicolon separated)."""
    return pd.read_csv(verified_raw("bank-additional-full.csv"), sep=";")


def clean_bank(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise steps that are safe before splitting.

    - exact duplicate rows are dropped (a duplicate pair split across train and test would leak);
    - pdays == 999 is the file's marker for "no previous-campaign contact day recorded": it becomes NaN plus a
      binary indicator, so the sentinel is not read as a real 999-day gap by distance- or scale-based models;
    - the target becomes 0/1 (1 = subscribed a term deposit).
    """
    out = df.drop_duplicates().reset_index(drop=True).copy()
    out["contacted_before"] = (out["pdays"] != 999).astype(int)
    out["pdays"] = out["pdays"].where(out["pdays"] != 999, np.nan)
    out[TARGET] = (out[TARGET] == "yes").astype(int)
    return out


def load_bank() -> pd.DataFrame:
    return clean_bank(load_bank_raw())


def make_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, list[int]]:
    """Stratified 60/20/20 train/validation/test split of row positions."""
    idx = np.arange(len(df))
    train_val, test = train_test_split(idx, test_size=0.20, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, stratify=df[TARGET].iloc[train_val],
                                  random_state=seed)
    return {"train": sorted(train.tolist()), "val": sorted(val.tolist()), "test": sorted(test.tolist())}


def validate_splits(splits: dict[str, list[int]], n_rows: int) -> None:
    """A saved split must be disjoint, cover every row exactly once and stay within the data."""
    parts = [set(splits[k]) for k in ("train", "val", "test")]
    if any(len(p) != len(splits[k]) for p, k in zip(parts, ("train", "val", "test"))):
        raise RuntimeError("a split contains repeated row positions")
    if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
        raise RuntimeError("splits overlap")
    if set().union(*parts) != set(range(n_rows)):
        raise RuntimeError("splits do not cover the data exactly")


def get_splits(df: pd.DataFrame) -> dict[str, list[int]]:
    """Create the split once and reuse the saved row positions in every later script. The raw file is checked
    against its SHA-256 on load, so the positions always refer to the same rows."""
    if SPLITS_FILE.exists():
        splits = json.loads(SPLITS_FILE.read_text())
        validate_splits(splits, len(df))
        return splits
    splits = make_splits(df)
    validate_splits(splits, len(df))
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_FILE.write_text(json.dumps(splits))
    return splits


def xy(df: pd.DataFrame, rows: list[int], features: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    features = features or (NUMERIC + CATEGORICAL)
    part = df.iloc[rows]
    return part[features], part[TARGET]


def train_val(df: pd.DataFrame):
    """Training and validation data only. The test rows are loaded by final_test.py and nowhere else."""
    s = get_splits(df)
    return xy(df, s["train"]), xy(df, s["val"])


def make_preprocessor(scale: bool = True, numeric: list[str] | None = None,
                      categorical: list[str] | None = None) -> ColumnTransformer:
    """Numeric: median imputation with missing-indicator columns, then optional standardisation.
    Categorical: one-hot encoding; 'unknown' stays its own level (it is informative here) and categories
    unseen during fitting are encoded as all zeros instead of raising an error."""
    numeric = NUMERIC if numeric is None else numeric
    categorical = CATEGORICAL if categorical is None else categorical
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, floatfmt: str = "{:.3f}",
             index: bool = False) -> None:
    """Minimal booktabs table writer (no jinja2 dependency)."""
    d = df.reset_index() if index else df

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    def esc(s) -> str:
        out = []
        for ch in str(s):
            out.append({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_", "%": r"\%", "&": r"\&",
                        "#": r"\#", "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                        '"': "", "<": r"\textless{}", ">": r"\textgreater{}"}.get(ch, ch))
        return "".join(out)

    lines = [r"\begin{table}[ht]", r"\centering", r"\small", r"\begin{adjustbox}{max width=\linewidth}",
             r"\begin{tabular}{" + "l" * 1 + "r" * (d.shape[1] - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in d.columns) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(esc(fmt(v)) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", rf"\caption{{{esc(caption)}}}",
              rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def save_table(df: pd.DataFrame, name: str, caption: str, **kw) -> None:
    df.to_csv(TABLES / f"{name}.csv", index=kw.get("index", False))
    to_latex(df, TABLES / f"{name}.tex", caption, f"tab:{name}", **kw)
