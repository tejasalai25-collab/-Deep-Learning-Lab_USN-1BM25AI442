"""Build a program's notebook from its script and execute it top-to-bottom with nbconvert.

The executed notebook (with real outputs) is written back in place, so the committed
notebook always shows the outputs of the run that produced the saved figures and metrics.

Usage:  python tools/run_program.py 1            (demo mode, default)
        DL_RUN_MODE=smoke python tools/run_program.py 1
"""
from __future__ import annotations

import glob
import os
import sys
import time

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_notebooks import script_to_notebook  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def program_dir(num: int) -> str:
    matches = glob.glob(os.path.join(ROOT, f"Program_{num:02d}_*"))
    if not matches:
        raise SystemExit(f"No folder for program {num}")
    return matches[0]


# Programs whose notebook lives in a sub-folder (Program 3 follows its own required layout).
NOTEBOOK_OVERRIDES = {3: os.path.join("notebooks", "Program_3_Residual_CNN_Transfer_Learning.ipynb")}


def run(num: int, timeout: int = -1) -> str:
    pdir = program_dir(num)
    py = os.path.join(pdir, f"program_{num:02d}.py")
    nb_path = os.path.join(pdir, NOTEBOOK_OVERRIDES.get(num, f"Program_{num:02d}.ipynb"))
    with open(py, encoding="utf-8") as f:
        nb = script_to_notebook(f.read())
    t0 = time.time()
    # DL_KERNEL selects the Jupyter kernel used for execution (e.g. a separate TensorFlow kernel);
    # the saved notebook keeps the generic "python3" kernelspec so it opens anywhere (Colab).
    ep = ExecutePreprocessor(timeout=timeout, kernel_name=os.environ.get("DL_KERNEL", "python3"))
    try:
        ep.preprocess(nb, {"metadata": {"path": os.path.dirname(nb_path)}})
    finally:
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbformat.write(nb, nb_path)
    print(f"executed {nb_path} in {time.time() - t0:.1f}s")
    return nb_path


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(int(n))
