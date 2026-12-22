"""Metrics, rule-combination, dominance and bootstrap helpers (pure functions)."""

from itertools import combinations

import numpy as np
import pandas as pd

from .rules import RULE_NAMES


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    y = np.asarray(y, bool)
    pred = np.asarray(pred, bool)
    return {
        "tp": int((y & pred).sum()),
        "fp": int((~y & pred).sum()),
        "fn": int((y & ~pred).sum()),
        "tn": int((~y & ~pred).sum()),
    }


def metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict[str, float]:
    def div(a, b):
        return float(a / b) if b else float("nan")

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    f1 = div(2 * precision * recall, precision + recall) if tp else (0.0 if (tp + fp + fn) else float("nan"))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": div(fp, fp + tn),
        "flag_rate": div(tp + fp, tp + fp + fn + tn),
    }


def rule_combinations() -> dict[str, tuple[str, ...]]:
    """All non-empty subsets of the rules, named ``a+b``."""
    out = {}
    for k in range(1, len(RULE_NAMES) + 1):
        for combo in combinations(RULE_NAMES, k):
            out["+".join(combo)] = combo
    return out


def combo_prediction(flags: pd.DataFrame, combo: tuple[str, ...]) -> np.ndarray:
    return flags[list(combo)].any(axis=1).to_numpy()


def evaluate_combinations(w: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Pooled metrics for every rule subset (union of the rules in it)."""
    y = w["label"].to_numpy()
    rows = []
    for name, combo in rule_combinations().items():
        c = confusion(y, combo_prediction(flags, combo))
        rows.append({"rules": name, "n_rules": len(combo), **c, **metrics_from_counts(**c)})
    return pd.DataFrame(rows)


def per_subject(w: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Per-subject confusion and metrics for each single rule and the union."""
    y = w["label"].to_numpy()
    cols = {**{r: (r,) for r in RULE_NAMES}, "union": RULE_NAMES}
    rows = []
    for subj, idx in w.groupby("subject").indices.items():
        for name, combo in cols.items():
            pred = combo_prediction(flags, combo)
            c = confusion(y[idx], pred[idx])
            rows.append({"subject": subj, "rules": name, **c, **metrics_from_counts(**c)})
    return pd.DataFrame(rows)


def dominance(w: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Per rule: what it adds to the union, and how much it catches alone."""
    y = w["label"].to_numpy()
    pos = flags[y]
    n_pos = max(len(pos), 1)
    union = combo_prediction(flags, RULE_NAMES)
    u = metrics_from_counts(**confusion(y, union))
    rows = []
    for r in RULE_NAMES:
        others = tuple(x for x in RULE_NAMES if x != r)
        wo = metrics_from_counts(**confusion(y, combo_prediction(flags, others)))
        only_r = pos[r] & ~pos[list(others)].any(axis=1)
        rows.append(
            {
                "rule": r,
                "recall_alone": metrics_from_counts(**confusion(y, flags[r].to_numpy()))["recall"],
                "positives_caught_only_by_rule": int(only_r.sum()),
                "share_of_positives_only_this_rule": only_r.sum() / n_pos,
                "delta_recall_when_added": u["recall"] - wo["recall"],
                "delta_f1_when_added": u["f1"] - wo["f1"],
                "delta_fpr_when_added": u["fpr"] - wo["fpr"],
            }
        )
    return pd.DataFrame(rows)


def positive_overlap(w: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Count cheating windows by the exact set of rules that fire on them."""
    pos = flags[w["label"].to_numpy()]
    pattern = pos.apply(lambda r: "+".join(n for n in RULE_NAMES if r[n]) or "none", axis=1)
    out = pattern.value_counts().rename_axis("fired").reset_index(name="positive_windows")
    out["share"] = out["positive_windows"] / max(len(pos), 1)
    return out


def implicit_subset(w: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Gap rule restricted to windows without any explicit copy/paste/focus event.

    Removes the label-circularity risk: copy/paste/focus events may be close to
    how the labels were produced, so this asks what the gap rule does without them.
    """
    mask = ~(flags["copy_paste"] | flags["focus_loss"]).to_numpy()
    y = w["label"].to_numpy()[mask]
    c = confusion(y, flags["gap"].to_numpy()[mask])
    return pd.DataFrame([{ "windows": int(mask.sum()), "positives": int(y.sum()), **c, **metrics_from_counts(**c)}])


def bootstrap_by_subject(
    w: pd.DataFrame, flags: pd.DataFrame, n_boot: int, seed: int
) -> pd.DataFrame:
    """95% CI of pooled metrics from resampling *subjects* with replacement."""
    y = w["label"].to_numpy()
    cols = {**{r: (r,) for r in RULE_NAMES}, "union": RULE_NAMES}
    subjects = np.array(sorted(w["subject"].unique()))
    idx_by_subj = w.groupby("subject").indices
    counts = {
        name: np.array(
            [list(confusion(y[idx_by_subj[s]], combo_prediction(flags, combo)[idx_by_subj[s]]).values()) for s in subjects]
        )
        for name, combo in cols.items()
    }  # name -> (n_subjects, 4) in order tp, fp, fn, tn
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))
    rows = []
    for name, cnt in counts.items():
        tot = cnt[draws].sum(axis=1)  # (n_boot, 4)
        samples = [metrics_from_counts(*t) for t in tot]
        point = metrics_from_counts(*cnt.sum(axis=0))
        for m in ("precision", "recall", "f1", "fpr"):
            v = np.array([s[m] for s in samples], dtype=float)
            v = v[~np.isnan(v)]
            rows.append(
                {
                    "rules": name,
                    "metric": m,
                    "point": point[m],
                    "ci_low": float(np.percentile(v, 2.5)) if len(v) else float("nan"),
                    "ci_high": float(np.percentile(v, 97.5)) if len(v) else float("nan"),
                }
            )
    return pd.DataFrame(rows)
