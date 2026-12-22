"""Tests for experiments/rules_study: split isolation, windowing, rules, metrics."""

import numpy as np
import pandas as pd
import pytest

from cheatdetect.data.cleaning import clean_session_data
from experiments.rules_study import analysis as an
from experiments.rules_study import rules
from experiments.rules_study.config import DATASET_DIR
from experiments.rules_study.split import (
    SUBJECT_SPLIT, assign_files, group_of_subject, subject_of,
)  # fmt: skip
from experiments.rules_study.windows import window_session


def _raw(n=100, step=0.1, cheat_from=None, extra=None):
    """Raw-schema session: mousemoves every ``step`` s; ``extra`` maps row -> dict."""
    rows = []
    for i in range(n):
        rows.append(
            {
                "Time (seconds)": round(i * step, 3),
                "Event Type": "mousemove",
                "X Coordinate": 10 + i,
                "Y Coordinate": 10,
                "Action": "",
                "Is Cheating": "TRUE" if cheat_from is not None and i >= cheat_from else "FALSE",
            }
        )
    for i, patch in (extra or {}).items():
        rows[i].update(patch)
    return pd.DataFrame(rows)


# ---- split ----------------------------------------------------------------


def test_split_groups_are_disjoint_and_cover_all_subjects():
    mapping = group_of_subject()
    all_subjects = [s for g in SUBJECT_SPLIT.values() for s in g]
    assert len(all_subjects) == len(set(all_subjects)) == 14
    assert set(mapping) == set(range(1, 15))


def test_overlapping_split_is_rejected():
    with pytest.raises(ValueError, match="both"):
        group_of_subject({"train": [1, 2], "val": [2, 3]})


def test_subject_of_handles_sessions():
    assert subject_of("normal/1/1_3.csv") == 1
    assert subject_of("mixed/10/10_2.csv") == 10
    assert subject_of("mixed/7.csv") == 7


@pytest.mark.skipif(not DATASET_DIR.exists(), reason="dataset not available")
def test_every_file_of_a_subject_is_in_one_group():
    files = assign_files()
    groups_by_subject = {}
    for f in files:
        groups_by_subject.setdefault(f["subject"], set()).add(f["group"])
    assert all(len(g) == 1 for g in groups_by_subject.values())


# ---- windowing --------------------------------------------------------------


def test_window_count_and_short_session():
    w = window_session(clean_session_data(_raw(100)), chunk_size=50, step_size=25)
    assert len(w) == 3  # starts at 0, 25, 50
    assert window_session(clean_session_data(_raw(30)), 50, 25).empty


def test_window_label_uses_half_threshold():
    # Events 75..99 cheating: window 2 (50..99) has 50% -> positive, window 1 has 0%.
    w = window_session(clean_session_data(_raw(100, cheat_from=75)), 50, 25)
    assert list(w["label"]) == [False, False, True]
    assert w["cheat_ratio"].iloc[2] == pytest.approx(0.5)


def test_max_gap_is_within_window_only():
    # one 20 s jump between event 59 and 60
    extra = {i: {"Time (seconds)": 5.9 + 20 + (i - 59) * 0.1} for i in range(60, 100)}
    w = window_session(clean_session_data(_raw(100, extra=extra)), 50, 25)
    # window 0 = events 0..49 (no jump), windows 1 (25..74) and 2 (50..99) contain it
    assert w["max_gap"].iloc[0] == pytest.approx(0.1)
    assert w["max_gap"].iloc[1] == pytest.approx(20.1, abs=0.01)
    assert w["max_gap"].iloc[2] == pytest.approx(20.1, abs=0.01)


def test_event_flags_are_counted():
    extra = {
        10: {"Event Type": "copy"},
        20: {"Event Type": "paste"},
        30: {"Event Type": "tab-switch", "Action": "blur"},
        31: {"Event Type": "tab-switch", "Action": "focus"},
    }
    w = window_session(clean_session_data(_raw(60, extra=extra)), 50, 25)
    first = w.iloc[0]
    assert (first["n_copy"], first["n_paste"], first["n_blur"], first["n_focus"], first["n_tab_switch"]) == (1, 1, 1, 1, 2)


# ---- rules ------------------------------------------------------------------


def _table(**cols):
    base = dict(n_copy=0, n_paste=0, n_blur=0, n_focus=0, n_tab_switch=0, max_gap=1.0)
    return pd.DataFrame({k: cols.get(k, [v]) for k, v in base.items()})


def test_copy_paste_rule():
    w = _table(n_copy=[0, 1, 0], n_paste=[0, 0, 2], n_blur=[0, 0, 0], n_focus=[0, 0, 0], n_tab_switch=[0, 0, 0], max_gap=[1, 1, 1])
    assert list(rules.copy_paste(w)) == [False, True, True]


def test_focus_loss_rule():
    w = _table(n_copy=[0] * 4, n_paste=[0] * 4, n_blur=[0, 1, 0, 0], n_focus=[0, 0, 1, 0], n_tab_switch=[0, 0, 0, 1], max_gap=[1] * 4)
    assert list(rules.focus_loss(w)) == [False, True, True, True]


def test_gap_rule_is_strictly_greater():
    w = pd.DataFrame({"max_gap": [4.9, 5.0, 5.1]})
    assert list(rules.gap(w, 5.0)) == [False, False, True]


def test_fit_gap_tau_uses_only_normal_windows():
    w = pd.DataFrame(
        {
            "source": ["normal"] * 5 + ["mixed"] * 2,
            "max_gap": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 200.0],
        }
    )
    assert rules.fit_gap_tau(w, 100.0) == 5.0
    assert rules.fit_gap_tau(w, 50.0) == 3.0
    with pytest.raises(ValueError):
        rules.fit_gap_tau(w[w["source"] == "mixed"], 95.0)


# ---- analysis ---------------------------------------------------------------


def test_confusion_and_metrics():
    c = an.confusion(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0]))
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}
    m = an.metrics_from_counts(**c)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == pytest.approx(1 / 3)


def test_dominance_attributes_exclusive_positives():
    w = pd.DataFrame({"label": [True, True, True, False], "subject": [1, 1, 2, 2]})
    flags = pd.DataFrame(
        {
            "copy_paste": [True, False, True, False],
            "focus_loss": [False, True, True, False],
            "gap": [False, False, False, True],
        }
    )
    d = an.dominance(w, flags).set_index("rule")
    assert d.loc["copy_paste", "positives_caught_only_by_rule"] == 1
    assert d.loc["focus_loss", "positives_caught_only_by_rule"] == 1
    assert d.loc["gap", "positives_caught_only_by_rule"] == 0
    assert d.loc["gap", "delta_fpr_when_added"] == pytest.approx(1.0)


def test_bootstrap_is_deterministic_and_bounds_point():
    w = pd.DataFrame({"label": [True, False] * 8, "subject": np.repeat([1, 2, 3, 4], 4)})
    flags = pd.DataFrame({r: [True, False] * 8 for r in rules.RULE_NAMES})
    a = an.bootstrap_by_subject(w, flags, 200, 0)
    b = an.bootstrap_by_subject(w, flags, 200, 0)
    pd.testing.assert_frame_equal(a, b)
    assert (a["ci_low"] <= a["point"] + 1e-9).all() and (a["point"] <= a["ci_high"] + 1e-9).all()


# ---- results-driving functions on a hand-built table -------------------------
#
# Ten windows, tau = 10. Flags per window (CP = copy/paste, FL = focus loss,
# G = gap > tau), label, subject:
#
#   idx subj label  CP FL G     note
#    0   1    T     x  .  .     caught by copy/paste only
#    1   1    T     .  x  .     caught by focus loss only
#    2   1    T     .  .  x     caught by gap only (no explicit event)
#    3   1    F     .  .  .     true negative
#    4   2    T     x  x  .
#    5   2    T     .  .  .     missed by every rule
#    6   2    F     x  .  x     false positive for CP and gap
#    7   2    F     .  .  .     true negative
#    8   3    T     x  x  x
#    9   3    F     .  .  .     true negative
#
# 6 positives (0,1,2,4,5,8), 4 negatives (3,6,7,9).

TAU = 10.0


@pytest.fixture
def toy():
    w = pd.DataFrame(
        {
            "subject": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
            "source": ["mixed"] * 10,
            "label": [True, True, True, False, True, True, False, False, True, False],
            "n_copy": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            "n_paste": [0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            "n_blur": [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            "n_focus": [0] * 10,
            "n_tab_switch": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            "max_gap": [1, 1, 20, 1, 1, 1, 20, 1, 20, 1],
        }
    )
    return w, rules.apply_rules(w, TAU)


def test_toy_flags_match_the_table(toy):
    _, flags = toy
    assert list(flags.index[flags["copy_paste"]]) == [0, 4, 6, 8]
    assert list(flags.index[flags["focus_loss"]]) == [1, 4, 8]
    assert list(flags.index[flags["gap"]]) == [2, 6, 8]


def test_metrics_edge_cases():
    no_pos = an.metrics_from_counts(tp=0, fp=2, fn=0, tn=8)
    assert np.isnan(no_pos["recall"]) and no_pos["precision"] == 0 and no_pos["f1"] == 0.0
    nothing_flagged = an.metrics_from_counts(tp=0, fp=0, fn=3, tn=7)
    assert np.isnan(nothing_flagged["precision"]) and nothing_flagged["recall"] == 0
    assert nothing_flagged["f1"] == 0.0 and nothing_flagged["flag_rate"] == 0.0
    assert np.isnan(an.metrics_from_counts(0, 0, 0, 0)["f1"])


def test_evaluate_combinations_covers_all_subsets_with_exact_counts(toy):
    w, flags = toy
    res = an.evaluate_combinations(w, flags).set_index("rules")
    assert len(res) == 7
    assert set(res.index) == {
        "copy_paste", "focus_loss", "gap", "copy_paste+focus_loss",
        "copy_paste+gap", "focus_loss+gap", "copy_paste+focus_loss+gap",
    }  # fmt: skip
    expected = {  # tp, fp, fn, tn
        "copy_paste": (3, 1, 3, 3),
        "focus_loss": (3, 0, 3, 4),
        "gap": (2, 1, 4, 3),
        "copy_paste+focus_loss": (4, 1, 2, 3),
        "copy_paste+gap": (4, 1, 2, 3),
        "focus_loss+gap": (4, 1, 2, 3),
        "copy_paste+focus_loss+gap": (5, 1, 1, 3),
    }
    for name, counts in expected.items():
        assert tuple(res.loc[name, ["tp", "fp", "fn", "tn"]]) == counts, name
        assert res.loc[name, "n_rules"] == name.count("+") + 1
    # every subset sees all 10 windows and all 6 positives
    assert ((res[["tp", "fp", "fn", "tn"]].sum(axis=1)) == 10).all()
    assert ((res["tp"] + res["fn"]) == 6).all()


def test_evaluate_combinations_metric_values(toy):
    w, flags = toy
    res = an.evaluate_combinations(w, flags).set_index("rules")
    cp = res.loc["copy_paste"]
    assert (cp["precision"], cp["recall"], cp["fpr"], cp["flag_rate"]) == pytest.approx((0.75, 0.5, 0.25, 0.4))
    assert cp["f1"] == pytest.approx(0.6)
    assert res.loc["focus_loss", "precision"] == 1.0 and res.loc["focus_loss", "fpr"] == 0.0
    union = res.loc["copy_paste+focus_loss+gap"]
    assert (union["precision"], union["recall"], union["f1"]) == pytest.approx((5 / 6, 5 / 6, 5 / 6))


def test_union_recall_and_fpr_are_at_least_those_of_each_single_rule(toy):
    w, flags = toy
    res = an.evaluate_combinations(w, flags).set_index("rules")
    union = res.loc["copy_paste+focus_loss+gap"]
    for single in rules.RULE_NAMES:
        assert union["recall"] >= res.loc[single, "recall"]
        assert union["fpr"] >= res.loc[single, "fpr"]


def test_per_subject_counts(toy):
    w, flags = toy
    res = an.per_subject(w, flags)
    assert len(res) == 3 * 4  # 3 subjects x (3 rules + union)
    got = {(r.subject, r.rules): (r.tp, r.fp, r.fn, r.tn) for r in res.itertuples()}
    assert got[(1, "copy_paste")] == (1, 0, 2, 1)
    assert got[(1, "focus_loss")] == (1, 0, 2, 1)
    assert got[(1, "gap")] == (1, 0, 2, 1)
    assert got[(1, "union")] == (3, 0, 0, 1)
    assert got[(2, "copy_paste")] == (1, 1, 1, 1)
    assert got[(2, "gap")] == (0, 1, 2, 1)
    assert got[(2, "union")] == (1, 1, 1, 1)
    assert got[(3, "union")] == (1, 0, 0, 1)


def test_per_subject_sums_to_pooled(toy):
    w, flags = toy
    per = an.per_subject(w, flags).groupby("rules")[["tp", "fp", "fn", "tn"]].sum()
    pooled = an.evaluate_combinations(w, flags).set_index("rules")
    pooled = pooled.rename(index={"copy_paste+focus_loss+gap": "union"})
    for rule in (*rules.RULE_NAMES, "union"):
        assert tuple(per.loc[rule]) == tuple(pooled.loc[rule, ["tp", "fp", "fn", "tn"]]), rule


def test_per_subject_recall_is_nan_for_subject_without_positives(toy):
    w, flags = toy
    w = w.copy()
    w.loc[w["subject"] == 3, "label"] = False
    res = an.per_subject(w, flags)
    s3 = res[(res["subject"] == 3) & (res["rules"] == "union")].iloc[0]
    assert np.isnan(s3["recall"]) and s3["fp"] == 1  # window 8 now a false positive


def test_positive_overlap_patterns(toy):
    w, flags = toy
    res = an.positive_overlap(w, flags).set_index("fired")
    assert set(res.index) == {
        "copy_paste", "focus_loss", "gap", "copy_paste+focus_loss",
        "copy_paste+focus_loss+gap", "none",
    }  # fmt: skip
    assert (res["positive_windows"] == 1).all()
    assert res["positive_windows"].sum() == 6  # negatives (window 6, CP+G) excluded
    assert res["share"].sum() == pytest.approx(1.0)
    assert res.loc["none", "share"] == pytest.approx(1 / 6)
    assert "copy_paste+gap" not in res.index  # only fires on a negative window


def test_positive_overlap_when_nothing_fires(toy):
    w, flags = toy
    res = an.positive_overlap(w, flags & False).set_index("fired")
    assert list(res.index) == ["none"] and res.loc["none", "positive_windows"] == 6


def test_implicit_subset_only_looks_at_windows_without_explicit_events(toy):
    w, flags = toy
    res = an.implicit_subset(w, flags).iloc[0]
    # windows with no copy/paste and no focus event: 2, 3, 5, 7, 9
    assert res["windows"] == 5 and res["positives"] == 2
    assert (res["tp"], res["fp"], res["fn"], res["tn"]) == (1, 0, 1, 3)
    assert (res["precision"], res["recall"], res["fpr"]) == pytest.approx((1.0, 0.5, 0.0))


def test_dominance_on_toy_table(toy):
    w, flags = toy
    d = an.dominance(w, flags).set_index("rule")
    # exclusive catches: window 0 (CP), 1 (FL), 2 (gap)
    assert list(d["positives_caught_only_by_rule"]) == [1, 1, 1]
    assert d.loc["copy_paste", "share_of_positives_only_this_rule"] == pytest.approx(1 / 6)
    assert d.loc["copy_paste", "recall_alone"] == pytest.approx(0.5)
    # union recall 5/6; without copy/paste (focus_loss+gap) it is 4/6
    assert d.loc["copy_paste", "delta_recall_when_added"] == pytest.approx(1 / 6)
    f1_union, f1_wo_cp = 5 / 6, 2 * 0.8 * (4 / 6) / (0.8 + 4 / 6)
    assert d.loc["copy_paste", "delta_f1_when_added"] == pytest.approx(f1_union - f1_wo_cp)
    # window 6 is flagged by CP and gap, so removing either leaves it flagged
    assert d.loc["copy_paste", "delta_fpr_when_added"] == pytest.approx(0.0)
    assert d.loc["gap", "delta_fpr_when_added"] == pytest.approx(0.0)


# ---- _evaluate_group: the step that produces the reported tables --------------


@pytest.fixture
def run_study_tmp(tmp_path, monkeypatch):
    from experiments.rules_study import run_study

    monkeypatch.setattr(run_study, "TABLES_DIR", tmp_path)
    monkeypatch.setattr(run_study, "N_BOOTSTRAP", 50)
    return run_study, tmp_path


def test_evaluate_group_returns_and_saves_all_tables(toy, run_study_tmp):
    run_study, tmp = run_study_tmp
    w, _ = toy
    res = run_study._evaluate_group("val", w, TAU)
    keys = {"combinations", "per_subject", "dominance", "positive_overlap", "implicit_gap", "bootstrap_ci"}
    assert set(res) == keys
    for key in keys:
        saved = pd.read_csv(tmp / f"val_{key}.csv")
        assert len(saved) == len(res[key]) > 0, key
        assert list(saved.columns) == list(res[key].columns), key
    assert not (tmp / "test_combinations.csv").exists()  # file prefix follows the group name


def test_evaluate_group_applies_tau_and_agrees_with_direct_calls(toy, run_study_tmp):
    run_study, _ = run_study_tmp
    w, flags = toy
    res = run_study._evaluate_group("val", w, TAU)
    pd.testing.assert_frame_equal(res["combinations"], an.evaluate_combinations(w, flags))
    pd.testing.assert_frame_equal(res["per_subject"], an.per_subject(w, flags))
    pd.testing.assert_frame_equal(res["dominance"], an.dominance(w, flags))
    pd.testing.assert_frame_equal(res["positive_overlap"], an.positive_overlap(w, flags))
    pd.testing.assert_frame_equal(res["implicit_gap"], an.implicit_subset(w, flags))
    union = res["combinations"].set_index("rules").loc["copy_paste+focus_loss+gap"]
    assert (union["tp"], union["fp"], union["fn"], union["tn"]) == (5, 1, 1, 3)


def test_evaluate_group_respects_tau(toy, run_study_tmp):
    run_study, _ = run_study_tmp
    w, _ = toy
    strict = run_study._evaluate_group("val", w, 100.0)["combinations"].set_index("rules")
    assert strict.loc["gap", "tp"] == 0 and strict.loc["gap", "fp"] == 0  # nothing exceeds 100 s
    loose = run_study._evaluate_group("val", w, 0.5)["combinations"].set_index("rules")
    assert loose.loc["gap", "tp"] + loose.loc["gap", "fp"] == 10  # everything exceeds 0.5 s


def test_evaluate_group_bootstrap_table_is_consistent(toy, run_study_tmp):
    run_study, _ = run_study_tmp
    w, _ = toy
    res = run_study._evaluate_group("val", w, TAU)
    boot, comb = res["bootstrap_ci"], res["combinations"].set_index("rules")
    assert set(boot["rules"]) == {*rules.RULE_NAMES, "union"}
    assert set(boot["metric"]) == {"precision", "recall", "f1", "fpr"}
    u = boot[(boot["rules"] == "union") & (boot["metric"] == "recall")].iloc[0]
    assert u["point"] == pytest.approx(comb.loc["copy_paste+focus_loss+gap", "recall"])


def test_gap_threshold_free_scores(run_study_tmp):
    run_study, _ = run_study_tmp
    sep = pd.DataFrame({"label": [False, False, True, True], "max_gap": [1.0, 2.0, 8.0, 9.0]})
    out = run_study._gap_threshold_free(sep)
    assert out["roc_auc"] == 1.0 and out["average_precision"] == 1.0 and out["prevalence"] == 0.5
    inverted = sep.assign(max_gap=[9.0, 8.0, 2.0, 1.0])
    assert run_study._gap_threshold_free(inverted)["roc_auc"] == 0.0


def test_evaluate_group_names_files_after_the_group(toy, run_study_tmp):
    run_study, tmp = run_study_tmp
    w, _ = toy
    run_study._evaluate_group("test", w, TAU)
    assert (tmp / "test_combinations.csv").exists() and (tmp / "test_implicit_gap.csv").exists()
    assert not list(tmp.glob("val_*.csv"))  # a "test" run must not write val files
