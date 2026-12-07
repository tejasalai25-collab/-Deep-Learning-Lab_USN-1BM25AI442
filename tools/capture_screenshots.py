"""Capture screenshots of the *executed* notebook cells of a program.

For every code cell tagged ``shot:<name>`` in ``Program_XX.ipynb`` the cell (code + its real
outputs, exactly as stored by the nbconvert execution) is rendered to HTML with nbconvert's
JupyterLab template and photographed by a headless Microsoft Edge / Google Chrome browser.
The result is saved as ``Program_XX_*/screenshots/<name>.png``. Nothing is drawn or typed by
hand: the screenshots show the genuine notebook outputs.

Optionally, ``--log path.txt`` also renders a captured console log of a script run
(``python program_XX.py > log.txt``) as ``program_XX_script_console.png``.

Usage: python tools/capture_screenshots.py 1 [--log logs/program_01_smoke.txt]
"""
from __future__ import annotations

import argparse
import glob
import html
import os
import subprocess
import tempfile

import nbformat
import numpy as np
from nbconvert import HTMLExporter
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            # Windows Edge reached from WSL2
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "/mnt/c/Program Files/Microsoft/Edge/Application/msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]


def _for_browser(path: str, exe: str) -> str:
    """Convert a WSL path to a Windows path when a Windows browser is driven from WSL."""
    if exe.startswith("/mnt/") and exe.endswith(".exe"):
        return subprocess.run(["wslpath", "-w", path], capture_output=True, text=True, check=True).stdout.strip()
    return path
EXTRA_CSS = """
<style>
body { background: #ffffff !important; margin: 0; padding: 12px 18px; }
.jp-Notebook { padding: 0 !important; }
.jp-OutputArea-output pre { font-size: 12.5px; line-height: 1.35; }
.shot-caption { font: 600 14px 'Segoe UI', sans-serif; color: #191919; padding: 6px 0 10px 4px;
                border-bottom: 1px solid #e7e7e7; margin-bottom: 8px; }
</style>
"""


def browser() -> str:
    for b in BROWSERS:
        if os.path.exists(b):
            return b
    raise SystemExit("No Edge/Chrome executable found for headless screenshots")


def crop_white(path: str, pad: int = 16) -> None:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    nonwhite = np.where((a < 245).any(axis=2))
    if len(nonwhite[0]) == 0:
        return
    bottom = min(a.shape[0], nonwhite[0].max() + pad)
    right = min(a.shape[1], nonwhite[1].max() + pad)
    im.crop((0, 0, right, bottom)).save(path, optimize=True)


def shoot_html(html_text: str, out_png: str, width: int = 1400, height: int = 7000) -> None:
    exe = browser()
    tmp_dir = os.path.join(ROOT, "tmp")          # inside the repo (git-ignored) so a Windows browser can read it
    os.makedirs(tmp_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8", dir=tmp_dir) as f:
        f.write(html_text)
        tmp = f.name
    out_png = os.path.abspath(out_png)
    try:
        url = "file:///" + _for_browser(tmp, exe).replace("\\", "/")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=1", f"--window-size={width},{height}",
                        "--virtual-time-budget=8000", f"--screenshot={_for_browser(out_png, exe)}", url],
                       check=True, capture_output=True, timeout=180)
    finally:
        os.remove(tmp)
    if not os.path.exists(out_png):
        raise RuntimeError(f"browser did not write {out_png}")
    crop_white(out_png)


def program_dir(num: int) -> str:
    return glob.glob(os.path.join(ROOT, f"Program_{num:02d}_*"))[0]


def capture(num: int, log: str | None = None) -> list[str]:
    pdir = program_dir(num)
    from run_program import NOTEBOOK_OVERRIDES  # same notebook location as the runner
    nb_rel = NOTEBOOK_OVERRIDES.get(num, f"Program_{num:02d}.ipynb")
    nb = nbformat.read(os.path.join(pdir, nb_rel), as_version=4)
    shot_dir = os.path.join(pdir, "screenshots")
    os.makedirs(shot_dir, exist_ok=True)
    exporter = HTMLExporter(template_name="lab")
    saved = []
    for cell in nb.cells:
        tags = [t for t in cell.get("metadata", {}).get("tags", []) if t.startswith("shot:")]
        for tag in tags:
            name = tag.split(":", 1)[1]
            if not name.startswith("program_"):
                name = f"program_{num:02d}_{name}"
            mini = nbformat.v4.new_notebook(cells=[cell], metadata=nb.metadata)
            body, _ = exporter.from_notebook_node(mini)
            caption = (f'<div class="shot-caption">{os.path.basename(nb_rel)} &mdash; executed cell '
                       f'[{cell.get("execution_count")}] &mdash; {name}</div>')
            body = body.replace("</head>", EXTRA_CSS + "</head>").replace("<body", "<body", 1)
            body = body.replace('<main>', '<main>' + caption, 1) if '<main>' in body else caption + body
            out = os.path.join(shot_dir, f"{name}.png")
            shoot_html(body, out)
            saved.append(out)
            print(f"[screenshot] {os.path.relpath(out, ROOT)}")
    if log:
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        page = ("<html><head><meta charset='utf-8'>" + EXTRA_CSS + "</head><body>"
                f"<div class='shot-caption'>Console output of <code>{html.escape(os.path.basename(log))}</code></div>"
                "<pre style=\"font: 12.5px Consolas, 'Courier New', monospace; background:#f7f7f7; padding:12px;"
                " border:1px solid #e7e7e7; white-space:pre-wrap;\">" + html.escape(text) + "</pre></body></html>")
        out = os.path.join(shot_dir, f"program_{num:02d}_script_console.png")
        shoot_html(page, out, width=1300)
        saved.append(out)
        print(f"[screenshot] {os.path.relpath(out, ROOT)}")
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("program", type=int)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    capture(a.program, a.log)
