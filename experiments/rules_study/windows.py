"""Turn session CSVs into a table of windows with the raw rule inputs.

Reuses ``cheatdetect`` loading and cleaning, and the same event-count
windowing as the feature pipeline (50 events, step 25, label = at least
half of the events flagged as cheating).
"""

import numpy as np
import pandas as pd

from cheatdetect.data.cleaning import clean_session_data
from cheatdetect.data.loader import load_single_session

from .config import CHEATING_THRESHOLD, CHUNK_SIZE, STEP_SIZE
from .split import assign_files

WINDOW_COLUMNS = [
    "subject", "group", "source", "session", "window_idx", "t_start",
    "n_copy", "n_paste", "n_blur", "n_focus", "n_tab_switch",
    "max_gap", "cheat_ratio", "label",
]  # fmt: skip


def window_session(
    df_clean: pd.DataFrame,
    chunk_size: int = CHUNK_SIZE,
    step_size: int = STEP_SIZE,
    cheating_threshold: float = CHEATING_THRESHOLD,
) -> pd.DataFrame:
    """Window one cleaned session; returns raw rule inputs, labels, no identity."""
    n = len(df_clean)
    if n < chunk_size:
        return pd.DataFrame()

    t = df_clean["Time (seconds)"].to_numpy(dtype=float)
    gaps = np.diff(t)  # gap[i] = t[i+1] - t[i]
    flags = {
        "n_copy": df_clean["is_copy"].to_numpy(),
        "n_paste": df_clean["is_paste"].to_numpy(),
        "n_blur": df_clean["is_blur"].to_numpy(),
        "n_focus": df_clean["is_focus"].to_numpy(),
        "n_tab_switch": df_clean["is_tab_switch"].to_numpy(),
        "cheat_ratio": df_clean["Is Cheating"].to_numpy(dtype=float),
    }

    rows = []
    for idx, start in enumerate(range(0, n - chunk_size + 1, step_size)):
        end = start + chunk_size
        row = {"window_idx": idx, "t_start": t[start]}
        for name, arr in flags.items():
            row[name] = arr[start:end].mean() if name == "cheat_ratio" else int(arr[start:end].sum())
        # gaps strictly between events inside the window
        row["max_gap"] = float(gaps[start : end - 1].max())
        rows.append(row)

    out = pd.DataFrame(rows)
    out["label"] = out["cheat_ratio"] >= cheating_threshold
    return out


def build_window_table(groups: tuple[str, ...] = ("val", "test")) -> pd.DataFrame:
    """Window every session of the requested groups into one table."""
    parts = []
    for f in assign_files():
        if f["group"] not in groups:
            continue
        raw = load_single_session(f["path"])
        if raw.empty:
            continue
        w = window_session(clean_session_data(raw))
        if w.empty:
            continue
        w["subject"] = f["subject"]
        w["group"] = f["group"]
        w["source"] = f["source"]
        w["session"] = f["path"].stem
        parts.append(w)
    return pd.concat(parts, ignore_index=True)[WINDOW_COLUMNS]
