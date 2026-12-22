# Experiment 2: rule-based signals vs. cheating labels

Post-experiment-1 study (experiment 1 is left untouched). No model is trained.
Questions: how well do simple rules classify windows, does any rule dominate,
and does that hold on subjects never used to design the rules?

## Setup

- **Windows:** 50 events, step 25; a window is positive if at least 50% of its
  events are labeled cheating (same as the deployed pipeline). Loading and
  cleaning come from `cheatdetect.data`.
- **Subject split** (`split.py`, persisted in `split.json`). Each subject is in
  exactly one group, with all of their sessions, normal and mixed.

  | Group | Subjects | Use |
  |---|---|---|
  | train | 4, 5, 6, 11, 13 | normal only; reserved for a later model, not used here |
  | val | 1, 9, 12, 14 | normal + mixed; study the rules, fit the gap threshold |
  | test | 2, 3, 7, 8, 10 | normal + mixed; unseen, rules and threshold frozen |

- **Rules** (`rules.py`), all per window:
  1. `copy_paste`: any copy or paste event.
  2. `focus_loss`: any blur, focus or tab-switch event.
  3. `gap`: largest inter-event gap in the window is greater than tau.
     tau = 95th percentile of that gap over **val normal windows** (15.53 s),
     frozen before test is evaluated.

## Run

```bash
uv run python -m experiments.rules_study.run_study
uv run pytest tests/test_rules_study.py
```

Outputs go to `reports/tables/*.csv` and `reports/figures/*.png`.

## Results (window level)

Test positives: 139 of 528 windows; val positives: 130 of 630. CIs resample
subjects, so they are wide with 4 to 5 subjects per group.

| Rule | val P / R / FPR | test P / R / FPR |
|---|---|---|
| copy_paste | 0.74 / 0.58 / 0.054 | 0.84 / 0.58 / 0.041 |
| focus_loss | 0.82 / 0.43 / 0.024 | 0.93 / 0.58 / 0.015 |
| gap (p95) | 0.34 / 0.10 / 0.050 | 0.45 / 0.19 / 0.082 |
| union | 0.63 / 0.62 / 0.094 | 0.67 / 0.68 / 0.121 |

- **Copy/paste and focus loss carry the signal.** Together they reach recall
  0.62 on val and 0.68 on test at FPR about 0.05. The gap rule adds almost no
  recall (+0.008 on val, +0.000 on test) and raises FPR by 4 to 7.5 points, so
  it lowers F1 of the union on both groups.
- **About a third of cheating windows are caught by no rule** (38% val, 32% test).
- **Gap does not generalize well.** Its ROC-AUC is 0.57 on val and 0.53 on test,
  and its FPR on test normal windows (8.2%) is above the 5% it was fit for,
  because gap length varies by subject. Higher percentiles trade recall away
  without gaining precision (`gap_sensitivity.csv`).
- **Circularity check:** on windows with no explicit copy/paste/focus event, the
  gap rule catches 1 of 50 cheating windows on val and 0 of 45 on test
  (`*_implicit_gap.csv`).
- **Caveat:** copy/paste and focus events may be close to how the labels were
  produced, so their high precision may say little about subtler cheating.

## Notes

- Windows spanning a partly-cheating region (ratio under 0.5) are labeled
  negative, as in the main pipeline.
- Test was computed by the same script run as val; nothing was tuned on it.
