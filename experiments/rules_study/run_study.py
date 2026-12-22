"""Run the rules study: fit tau on val normal windows, evaluate val, then test once.

    uv run python -m experiments.rules_study.run_study
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from . import analysis as an  # noqa: E402
from .config import (  # noqa: E402
    FIGURES_DIR, GAP_PERCENTILE, GAP_SWEEP_PERCENTILES, N_BOOTSTRAP,
    RANDOM_STATE, TABLES_DIR,
)  # fmt: skip
from .rules import RULE_NAMES, apply_rules, fit_gap_tau  # noqa: E402
from .split import write_split  # noqa: E402
from .windows import build_window_table  # noqa: E402


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.4f")


def _gap_threshold_free(w: pd.DataFrame) -> dict:
    y = w["label"].to_numpy()
    return {
        "roc_auc": float(roc_auc_score(y, w["max_gap"])),
        "average_precision": float(average_precision_score(y, w["max_gap"])),
        "prevalence": float(y.mean()),
    }


def _evaluate_group(name: str, w: pd.DataFrame, tau: float) -> dict[str, pd.DataFrame]:
    flags = apply_rules(w, tau)
    res = {
        "combinations": an.evaluate_combinations(w, flags),
        "per_subject": an.per_subject(w, flags),
        "dominance": an.dominance(w, flags),
        "positive_overlap": an.positive_overlap(w, flags),
        "implicit_gap": an.implicit_subset(w, flags),
        "bootstrap_ci": an.bootstrap_by_subject(w, flags, N_BOOTSTRAP, RANDOM_STATE),
    }
    for key, df in res.items():
        _save(df, f"{name}_{key}")
    return res


def _plot(val_res, test_res, w_val, w_test, tau) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cols = [*RULE_NAMES, "union"]
    names = {"copy_paste": "copy/paste", "focus_loss": "focus loss", "gap": "gap", "union": "union"}

    # 1. val vs test, single rules + union (with subject-bootstrap CIs on test/val)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, metric in zip(axes, ("precision", "recall", "fpr")):
        for off, (label, res, color) in zip((-0.2, 0.2), (("val", val_res, "#4C78A8"), ("test", test_res, "#F58518"))):
            ci = res["bootstrap_ci"].query("metric == @metric").set_index("rules").loc[cols]
            x = np.arange(len(cols)) + off
            ax.bar(x, ci["point"], 0.38, label=label, color=color)
            ax.errorbar(x, ci["point"], yerr=[ci["point"] - ci["ci_low"], ci["ci_high"] - ci["point"]], fmt="none", ecolor="k", lw=1)
        ax.set_xticks(range(len(cols)), [names[c] for c in cols])
        ax.set_title(metric)
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False)
    fig.suptitle("Rules on window labels: val vs unseen test (95% CI, resampled by subject)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "val_vs_test.png", dpi=140)
    plt.close(fig)

    # 2. per-subject recall and FPR
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ("recall", "fpr")):
        frames = [("val", val_res["per_subject"]), ("test", test_res["per_subject"])]
        ps = pd.concat([d.assign(group=g) for g, d in frames])
        for i, r in enumerate(cols):
            sub = ps[ps["rules"] == r]
            ax.scatter(np.full(len(sub), i) + np.where(sub["group"] == "val", -0.1, 0.1) + np.random.default_rng(0).uniform(-0.05, 0.05, len(sub)),
                       sub[metric], c=np.where(sub["group"] == "val", "#4C78A8", "#F58518"), s=35)
        ax.set_xticks(range(len(cols)), [names[c] for c in cols])
        ax.set_title(f"per-subject {metric} (blue val, orange test)")
        ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_subject.png", dpi=140)
    plt.close(fig)

    # 3. gap distributions and tau
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 40, 41)
    ax.hist(w_val.query("source == 'normal'")["max_gap"].clip(upper=40), bins, alpha=0.6, label="val normal windows", color="#4C78A8")
    ax.hist(w_val.query("label")["max_gap"].clip(upper=40), bins, alpha=0.6, label="val cheating windows", color="#E45756")
    ax.axvline(tau, color="k", ls="--", label=f"tau = {tau:.1f}s (p{GAP_PERCENTILE:g} of val normal)")
    ax.set_xlabel("max inter-event gap in window (s, clipped at 40)")
    ax.set_ylabel("windows")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "gap_distribution.png", dpi=140)
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    write_split()
    windows = build_window_table(("val", "test"))
    _save(windows, "windows")
    w_val = windows[windows["group"] == "val"].reset_index(drop=True)
    w_test = windows[windows["group"] == "test"].reset_index(drop=True)

    # tau comes from val normal windows only and is frozen afterwards.
    tau = fit_gap_tau(w_val, GAP_PERCENTILE)
    (TABLES_DIR / "gap_threshold.json").write_text(
        json.dumps(
            {
                "tau_seconds": tau,
                "percentile": GAP_PERCENTILE,
                "fit_on": "val normal windows",
                "n_fit_windows": int((w_val["source"] == "normal").sum()),
            },
            indent=2,
        )
        + "\n"
    )

    sweep = []
    for p in GAP_SWEEP_PERCENTILES:  # sensitivity only; never refits the frozen tau
        t = fit_gap_tau(w_val, p)
        for gname, wg in (("val", w_val), ("test", w_test)):
            c = an.confusion(wg["label"], (wg["max_gap"] > t))
            sweep.append({"percentile": p, "tau": t, "group": gname, **c, **an.metrics_from_counts(**c)})
    _save(pd.DataFrame(sweep), "gap_sensitivity")

    summary = pd.DataFrame(
        [
            {"group": g, **_gap_threshold_free(wg), "windows": len(wg), "positives": int(wg["label"].sum())}
            for g, wg in (("val", w_val), ("test", w_test))
        ]
    )
    _save(summary, "gap_threshold_free")

    val_res = _evaluate_group("val", w_val, tau)
    test_res = _evaluate_group("test", w_test, tau)  # evaluated once, after tau is frozen
    _plot(val_res, test_res, w_val, w_test, tau)
    print(f"tau = {tau:.3f}s")
    for g, res in (("VAL", val_res), ("TEST", test_res)):
        print(f"\n== {g} ==")
        print(res["combinations"].round(3).to_string(index=False))
        print(res["dominance"].round(3).to_string(index=False))
        print(res["positive_overlap"].round(3).to_string(index=False))
        print(res["implicit_gap"].round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
