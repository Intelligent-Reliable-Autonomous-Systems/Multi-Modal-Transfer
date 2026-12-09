#!/usr/bin/env python3
"""Drive the GUI through a full session and save a screenshot of each window.

The website images in docs/static/images/gui/ were made with this script.
It opens the real GUI on the current X display, clicks through it, and
captures each window with ImageMagick's `import`.

Usage (from anywhere, in the mmtransfer environment):
    python gui/driver.py
    python gui/driver.py --out docs/static/images/gui --run FoundationDMC/All/All/All/All/param_mtl__1781913957

Requires: an X display, ImageMagick (`import`), and the GUI's dependencies.

Workarounds it applies, without changing the repository:
  * The model configs read parameter files from _data/_configs/, which only
    exists as dmc-mtl/_configs_models/. The script builds a temporary working
    directory that mirrors gui/ with symlinks and supplies _data/_configs.
  * launch_window._config_argument resolves symlinks, so it is patched to use
    a plain relative path inside that temporary directory.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path

GUI = Path(__file__).resolve().parent
REPO = GUI.parent

DEFAULT_RUN = "FoundationDMC/All/All/All/All/param_mtl__1781913957"
HISTORY_YEARS = ("2017-2018", "2018-2019", "2019-2020", "2021-2022")
DISPLAY_ROOT = "Multi-Modal-Transfer/gui/_trained_models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(GUI / "_screenshots"), help="Folder for the PNG files.")
    parser.add_argument("--run", default=DEFAULT_RUN, help="Model run, relative to _trained_models.")
    parser.add_argument("--checkpoint", default="rnn_model_best.pt")
    parser.add_argument("--region", default="WA")
    parser.add_argument("--station", default="Roza2")
    parser.add_argument("--site", default="Prosser")
    parser.add_argument("--cultivar", default="Riesling")
    parser.add_argument("--year", default="2022-2023", help="Weather season, taken from the target's region.")
    parser.add_argument(
        "--extra-path",
        action="append",
        default=[],
        help="Extra folder to put on sys.path, e.g. one holding a missing dependency like sympy.",
    )
    return parser.parse_args()


def build_workdir() -> Path:
    """Temporary folder that looks like gui/ and has _data/_configs."""
    work = Path(tempfile.mkdtemp(prefix="mmt_gui_driver_"))
    (work / "_trained_models").symlink_to(GUI / "_trained_models")
    data = work / "_data"
    data.mkdir()
    for entry in (GUI / "_data").iterdir():
        (data / entry.name).symlink_to(entry)
    if not (data / "_configs").exists():
        (data / "_configs").symlink_to(REPO / "dmc-mtl" / "_configs_models")
    return work


def main() -> None:
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(GUI / "mm_transfer"), str(GUI / "model_engine"), *args.extra_path]

    work = build_workdir()
    os.chdir(work)

    import mm_transfer.gui.launch_window as lw
    from mm_transfer.gui.browser import ModelBrowser

    lw._config_argument = lambda d: os.path.relpath(str(d), os.getcwd())

    root = work / "_trained_models"
    run = root / args.run
    if not (run / args.checkpoint).is_file():
        sys.exit(f"Checkpoint not found: {run / args.checkpoint}")

    b = ModelBrowser(root)
    state: dict = {}

    def later(ms: int, fn) -> None:
        b.after(ms, fn)

    def shot(win: tk.Misc, name: str) -> None:
        win.update()
        win.update_idletasks()
        path = out / f"{name}.png"
        subprocess.run(["import", "-window", win.wm_frame(), str(path)], check=False)
        print("saved", path, flush=True)

    def find(widget: tk.Misc, kind: type):
        for child in widget.winfo_children():
            if isinstance(child, kind):
                return child
            hit = find(child, kind)
            if hit is not None:
                return hit
        return None

    def hide_temp_path(widget: tk.Misc) -> None:
        for child in widget.winfo_children():
            if isinstance(child, tk.Label) and str(work) in str(child.cget("text")):
                child.configure(text=DISPLAY_ROOT)
            hide_temp_path(child)

    def step_browser() -> None:
        parent = run
        while parent != root:
            parent = parent.parent
            b._expanded.add(parent)
        b._activate(b._nodes[run], toggle=False)
        b._select_checkpoint(run / args.checkpoint)
        hide_temp_path(b)
        later(800, lambda: (shot(b, "01_model_browser"), later(200, step_open)))

    def step_open() -> None:
        b._open_launch()
        later(500, wait_for_model)

    def wait_for_model() -> None:
        w = b._launch_win
        if w.model is None:
            status = w.status.cget("text") if w.status.winfo_exists() else ""
            if "could not be loaded" in status:
                print(status)
                finish(1)
                return
            later(500, wait_for_model)
            return
        state["w"] = w
        w.target_region = w._set_options(w.target_region_box, w._asset_names("region"), args.region)
        w.target_station = w._set_options(w.target_station_box, w._asset_names("station"), args.station)
        w.target_site = w._set_options(w.target_site_box, w._asset_names("site"), args.site)
        w.target_cultivar = w._set_options(w.target_cultivar_box, w._asset_names("cultivar"), args.cultivar)
        w._set_options(w.source_region_box, w._asset_order(list(w.seasons), "region"), args.region)
        w._on_source_region()
        w._set_options(w.source_year_box, sorted(w._source_years()), args.year)
        w._apply_source()
        w._set_mode("direct")
        later(800, lambda: (shot(w, "02_select_direct"), later(200, step_text)))

    def step_text() -> None:
        w = state["w"]
        w._set_mode("text")
        later(800, lambda: (shot(w, "03_select_text"), later(200, step_history)))

    def step_history() -> None:
        w = state["w"]
        w._set_mode("adapt")
        for year in HISTORY_YEARS:
            if year in w._history_vars:
                w._history_vars[year].set(True)
        w._capture_mode_state()
        w.update_idletasks()
        canvas = find(w.mode_panel, tk.Canvas)
        if canvas is not None:
            canvas.yview_moveto(0.66)  # bring the checked years into view
        later(
            800,
            lambda: (
                shot(w, "04_select_history"),
                later(200, lambda: predict("06_prediction_history", step_predict_direct)),
            ),
        )

    def step_predict_direct() -> None:
        state["w"]._set_mode("direct")
        predict("05_prediction_direct", step_predict_text)

    def step_predict_text() -> None:
        state["w"]._set_mode("text")
        predict("07_prediction_text", lambda: finish(0))

    def predict(name: str, next_step) -> None:
        w = state["w"]
        w._make_prediction()

        def poll() -> None:
            view = w._prediction_view
            if w._predicting or view is None or not view.winfo_exists() or state.get("last") is view:
                message = w.predict_status.cget("text")
                if not w._predicting and message and message != state.get("message"):
                    state["message"] = message
                    print("status:", message)
                later(500, poll)
                return
            state["last"] = view
            later(1500, lambda: (shot(view, name), view.withdraw(), later(300, next_step)))

        later(500, poll)

    def finish(code: int) -> None:
        shutil.rmtree(work, ignore_errors=True)
        print("done", flush=True)
        os._exit(code)

    later(500, step_browser)
    b.mainloop()


if __name__ == "__main__":
    main()
