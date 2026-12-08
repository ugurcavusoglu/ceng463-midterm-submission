"""Record the hardware/software environment used for every result (results/environment.json and a LaTeX table).

Run from the project root:  .venv/bin/python src/environment.py
"""
from __future__ import annotations

import json
import os
import platform
import subprocess

import matplotlib
import numpy
import pandas
import scipy
import sklearn

from common import RESULTS, save_table


def sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "n/a"


def main() -> None:
    mem = sysctl("hw.memsize")
    env = {
        "OS": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "CPU": sysctl("machdep.cpu.brand_string"),
        "CPU cores (logical)": str(os.cpu_count()),
        "RAM (GB)": f"{int(mem) / 2**30:.0f}" if mem.isdigit() else "n/a",
        "GPU": "not used",
        "Python": platform.python_version(),
        "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "Random seed": "463 (splits, CV folds, models, resampling, corruption masks)",
    }
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    save_table(pandas.DataFrame(list(env.items()), columns=["item", "value"]), "environment",
               "Hardware and software environment of every reported run.")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
