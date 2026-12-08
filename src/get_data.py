"""Download the two datasets used in the study and record their SHA-256 checksums.

Classification: UCI Bank Marketing (id 222), file bank-additional-full.csv.
Regression:     Ames House Prices (OpenML data id 42165).

Run from the project root:  .venv/bin/python src/get_data.py
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_bank() -> Path:
    out = RAW / "bank-additional-full.csv"
    if out.exists():
        return out
    tmp = RAW / "uci_zip"
    tmp.mkdir(parents=True, exist_ok=True)
    outer = tmp / "bank_marketing.zip"
    if not outer.exists():
        urllib.request.urlretrieve(UCI_URL, outer)
    with zipfile.ZipFile(outer) as z:
        z.extract("bank-additional.zip", tmp)
    with zipfile.ZipFile(tmp / "bank-additional.zip") as z:
        out.write_bytes(z.read("bank-additional/bank-additional-full.csv"))
    return out


def get_ames() -> Path:
    out = RAW / "ames_openml_42165.csv"
    if out.exists():
        return out
    ds = fetch_openml(data_id=42165, as_frame=True, data_home=str(RAW / "openml_cache"), parser="auto")
    ds.frame.to_csv(out, index=False)
    return out


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    files = {"bank": get_bank(), "ames": get_ames()}
    manifest = {k: {"file": str(p.relative_to(ROOT)), "sha256": sha256(p)} for k, p in files.items()}
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
