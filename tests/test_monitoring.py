import json

import pandas as pd

from app.monitoring import log_prediction
from src.detect_drift import numeric_drift


def test_log_prediction_writes_jsonl(tmp_path):
    path = tmp_path / "logs" / "predictions.jsonl"
    log_prediction({"tenure": 5}, 1, 0.7, log_path=path)
    log_prediction({"tenure": 6}, 0, 0.2, log_path=path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert set(record) == {"timestamp_utc", "features", "prediction", "churn_probability"}
    assert record["features"] == {"tenure": 5} and record["prediction"] == 1


def test_no_drift_for_identical_data():
    s = pd.Series([10.0, 20.0, 30.0])
    assert numeric_drift(s, s)["drift_detected"] is False


def test_drift_detected_when_mean_shifts():
    ref = pd.Series([10.0, 20.0, 30.0])
    cur = pd.Series([20.0, 30.0, 40.0])
    result = numeric_drift(ref, cur)
    assert result["drift_detected"] is True and result["relative_change"] > 0.2


def test_not_enough_data():
    assert numeric_drift(pd.Series([], dtype=float), pd.Series([1.0]))["status"] == "not_enough_data"
