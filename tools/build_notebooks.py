"""Convert a percent-format Python script (``# %%`` cells) into a Jupyter notebook.

Each program's ``program_XX.py`` is the single source of truth. This tool turns it into
``Program_XX.ipynb`` so the script and the notebook can never drift apart.

Cell markers:
    # %%                         -> code cell
    # %% tags=["shot:name"]      -> code cell with tags (used to select screenshot regions)
    # %% [markdown]              -> markdown cell (leading "# " stripped from each line)

Usage:  python tools/build_notebooks.py Program_01_Gradient_Descent_Optimizers/program_01.py Program_01.ipynb
"""
from __future__ import annotations

import json
import re
import sys

import nbformat

MARK = re.compile(r"^# %%(?P<md> \[markdown\])?(?: tags=(?P<tags>\[.*\]))?\s*$")


def script_to_notebook(src: str):
    cells, kind, tags, buf = [], None, [], []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind is None or not text.strip():
            return
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines()]
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        else:
            cell = nbformat.v4.new_code_cell(text)
            if tags:
                cell.metadata["tags"] = tags
            cells.append(cell)

    for line in src.splitlines():
        m = MARK.match(line)
        if m:
            flush()
            kind = "markdown" if m.group("md") else "code"
            tags = json.loads(m.group("tags")) if m.group("tags") else []
            buf = []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main(py_path: str, nb_path: str):
    with open(py_path, encoding="utf-8") as f:
        nb = script_to_notebook(f.read())
    nbformat.write(nb, nb_path)
    print(f"built {nb_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
