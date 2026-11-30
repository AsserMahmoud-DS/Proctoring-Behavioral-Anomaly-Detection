# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: cheatdetect
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Training & Validation
#
# Compares detectors using validation sessions and selects a deployable
# candidate by validation ROC-AUC.

# %%
from IPython.display import Image, display

from cheatdetect.config import VAL_DIR, ExperimentConfig
from cheatdetect.eval import (
    plot_pr_curves,
    plot_roc_curves,
    plot_score_distributions,
)
from cheatdetect.pipeline import train_pipeline

config = ExperimentConfig(lstm_enabled=True)

# %%
# ============================================================
# Fit and select using validation data
# ============================================================
results = train_pipeline(config)

val_scores = results["val_scores"]
y_val = results["y_val"]

VAL_DIR.mkdir(parents=True, exist_ok=True)

# %%
# ============================================================
# Grid Search Results — Top Configs by Validation ROC-AUC
# ============================================================
print(f"Validation PR-AUC prevalence baseline: {y_val.mean():.4f}")
print("=== Isolation Forest — Top 5 configs by ROC-AUC ===")
display(results["if_grid_results"].head(5))

print("\n=== One-Class SVM — Top 5 configs by ROC-AUC ===")
display(results["ocsvm_grid_results"].head(5))

print("\n=== Ensemble — Weight sweep by ROC-AUC ===")
display(results["ensemble_grid_results"].head(5))

print("\n=== LSTM-AE — Top 5 configs by ROC-AUC ===")
display(results["lstm_grid_results"].head(5))

# %%
# ============================================================
# Validation — PR, ROC Curves & Score Distributions
# ============================================================
plot_pr_curves(val_scores, y_val, VAL_DIR / "pr_curves.png")
display(Image(filename=str(VAL_DIR / "pr_curves.png")))

plot_roc_curves(val_scores, y_val, VAL_DIR / "roc_curves.png")
display(Image(filename=str(VAL_DIR / "roc_curves.png")))

plot_score_distributions(val_scores, y_val, VAL_DIR / "score_distributions.png")
display(Image(filename=str(VAL_DIR / "score_distributions.png")))

# %%
display(results["val_metrics_df"][["roc_auc", "pr_auc", "precision", "recall", "threshold"]])
print(f"Selected deployable detector: {results['best_name']}")

# %% [markdown]
# ## Final evaluation
#
# After choosing a candidate, export it with
# `serialize_model(results["best_detector"], results["model_config"], output_dir)`
# from `cheatdetect.pipeline`. In a separate operation, call
# `evaluate_test(output_dir, test_sessions)` with the explicit CSV paths for
# the held-out sessions. The evaluator uses the threshold from the bundle.
