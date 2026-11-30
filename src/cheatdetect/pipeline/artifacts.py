"""Write the detector and its inference configuration as a pair."""

import json
from pathlib import Path

import joblib

from cheatdetect.models.base import AnomalyDetector


def serialize_model(
    detector: AnomalyDetector,
    model_config: dict,
    output_dir: str | Path,
) -> None:
    """Export a fitted detector and its matching configuration to a chosen directory."""
    output_dir = Path(output_dir)
    config_json = json.dumps(model_config, indent=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, output_dir / "best_model.joblib")
    (output_dir / "model_config.json").write_text(config_json + "\n", encoding="utf-8")
