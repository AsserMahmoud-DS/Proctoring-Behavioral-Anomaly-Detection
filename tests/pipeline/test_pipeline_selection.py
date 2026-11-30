"""Ensure validation locks the deployable winner before test evaluation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import cheatdetect.pipeline.train as tr
from cheatdetect.app.schemas import InferenceConfig
from cheatdetect.config import ExperimentConfig
from cheatdetect.models.base import AnomalyDetector


class ScoredDetector(AnomalyDetector):
    """Return fixed scores for synthetic samples without model training."""

    def __init__(self, validation_scores):
        self.scores = dict(zip(range(5), range(5), strict=True))
        self.scores.update(zip(range(10, 10 + len(validation_scores)), validation_scores, strict=True))

    def fit(self, X):
        raise AssertionError("Selected detectors must not be retrained")

    def decision_function(self, X):
        return X["sample"].map(self.scores).to_numpy(dtype=float)


@pytest.mark.parametrize(
    "if_validation, svm_validation, validation_labels, expected_winner",
    [
        ([0, 4, 3, 5], [4, 0, 5, 3], [0, 0, 1, 1], "Ensemble"),
        ([0, 4, 3, 5], [0, 4, 3, 5], [0, 0, 1, 1], "IF"),
        ([1, 2, 3, 4, 0, 5], [0, 1, 2, 5, 3, 4], [0, 0, 0, 0, 1, 1], "OCSVM"),
    ],
)
def test_winner_uses_validation_and_excludes_lstm(
    monkeypatch, if_validation, svm_validation, validation_labels,
    expected_winner,
):
    data = {
        "X_train": pd.DataFrame({"sample": range(5)}),
        "X_val_normal": pd.DataFrame({"sample": range(5)}),
        "X_val": pd.DataFrame({"sample": range(10, 10 + len(validation_labels))}),
        "y_val": np.array(validation_labels),
        "split": {},
        "features_to_keep": ["sample"],
    }
    if_detector = ScoredDetector(if_validation)
    ocsvm_detector = ScoredDetector(svm_validation)
    monkeypatch.setattr(tr, "prepare_data", lambda config: data)

    def selected(detector):
        def search(X_train, X_val, y_val, *args, **kwargs):
            assert X_train is data["X_train"]
            assert X_val is data["X_val"]
            assert y_val is data["y_val"]
            return detector, pd.DataFrame()

        return search

    monkeypatch.setattr(tr.IsolationForestDetector, "grid_search", selected(if_detector))
    monkeypatch.setattr(tr.OCSVMDetector, "grid_search", selected(ocsvm_detector))
    selection_calls = []

    def validation_metric(y_true, scores):
        assert y_true is data["y_val"]
        selection_calls.append(scores.copy())
        return roc_auc_score(y_true, scores)

    monkeypatch.setattr(tr, "roc_auc_score", validation_metric)
    evaluate = tr.evaluate_model

    def evaluate_validation(name, scores, threshold, y_true):
        assert len(selection_calls) == 3
        assert y_true is data["y_val"]
        return evaluate(name, scores, threshold, y_true)

    monkeypatch.setattr(tr, "evaluate_model", evaluate_validation)

    def research_lstm(config, prepared, features):
        assert prepared is data
        return data["y_val"].astype(float), pd.DataFrame()

    monkeypatch.setattr(tr, "_run_lstm", research_lstm)
    results = tr.train_pipeline(ExperimentConfig(lstm_enabled=True, ensemble_weights=(0.5,)))

    assert results["best_name"] == expected_winner
    assert results["selection_metric"] == "roc_auc"
    expected_score = roc_auc_score(
        data["y_val"], results["val_scores"][expected_winner]
    )
    assert results["selection_score_val"] == pytest.approx(expected_score)
    assert InferenceConfig(**results["model_config"]).model == expected_winner
    assert results["val_metrics_df"].loc[expected_winner, "roc_auc"] == pytest.approx(expected_score)
    assert "LSTM-AE" in results["val_metrics_df"].index
    assert "LSTM-AE" in results["val_scores"]
    if expected_winner == "IF":
        assert results["best_detector"] is if_detector
        assert results["val_scores"]["LSTM-AE"].tolist() == data["y_val"].tolist()
        assert expected_score < roc_auc_score(
            data["y_val"], results["val_scores"]["LSTM-AE"]
        )
    elif expected_winner == "OCSVM":
        assert results["best_detector"] is ocsvm_detector
        assert average_precision_score(data["y_val"], results["val_scores"]["IF"]) > average_precision_score(
            data["y_val"], results["val_scores"]["OCSVM"]
        )
