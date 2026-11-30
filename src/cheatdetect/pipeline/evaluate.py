"""Evaluate one exported detector with its frozen configuration."""

import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd

from cheatdetect.data import clean_features, merge_window_switch_events, process_session
from cheatdetect.eval import evaluate_model
from cheatdetect.models.base import AnomalyDetector


def evaluate_test(
    bundle_dir: str | Path, test_sessions: Sequence[str | Path]
) -> dict:
    """Score explicit labeled sessions using a trusted, previously exported bundle."""
    if not test_sessions:
        raise ValueError("Test evaluation requires at least one session")

    bundle_dir = Path(bundle_dir)
    config = json.loads((bundle_dir / "model_config.json").read_text(encoding="utf-8"))
    frames = []
    for source in test_sessions:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = process_session(
            path,
            chunk_size=config["chunk_size"],
            step_size=config["step_size"],
            cheating_threshold=config["cheating_threshold"],
        )
        if frame.empty:
            raise ValueError(f"No complete test windows in {path}")
        frames.append(frame)

    features = merge_window_switch_events(pd.concat(frames, ignore_index=True))
    labels = features["is_cheating"].to_numpy()
    if not labels.any() or labels.all():
        raise ValueError("Test evaluation requires both normal and anomalous windows")
    X_test, _ = clean_features(features)
    detector: AnomalyDetector = joblib.load(bundle_dir / "best_model.joblib")
    scores = detector.decision_function(X_test[config["features_to_keep"]])
    return evaluate_model(config["model"], scores, config["threshold"], labels)
