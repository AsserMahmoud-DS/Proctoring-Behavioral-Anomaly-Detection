"""The three rules, as boolean functions over the window table."""

import pandas as pd

RULE_NAMES = ("copy_paste", "focus_loss", "gap")


def copy_paste(w: pd.DataFrame) -> pd.Series:
    """Window contains at least one copy or paste event."""
    return (w["n_copy"] + w["n_paste"]) > 0


def focus_loss(w: pd.DataFrame) -> pd.Series:
    """Window contains a blur, focus or tab-switch event."""
    return (w["n_blur"] + w["n_focus"] + w["n_tab_switch"]) > 0


def gap(w: pd.DataFrame, tau: float) -> pd.Series:
    """Largest inter-event gap inside the window exceeds ``tau`` seconds."""
    return w["max_gap"] > tau


def fit_gap_tau(w: pd.DataFrame, percentile: float) -> float:
    """tau = ``percentile`` of max_gap over *normal-source* windows only."""
    normal = w[w["source"] == "normal"]
    if normal.empty:
        raise ValueError("No normal windows to fit the gap threshold")
    return float(normal["max_gap"].quantile(percentile / 100.0))


def apply_rules(w: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Boolean columns for each rule, indexed like ``w``."""
    return pd.DataFrame(
        {
            "copy_paste": copy_paste(w),
            "focus_loss": focus_loss(w),
            "gap": gap(w, tau),
        },
        index=w.index,
    )
