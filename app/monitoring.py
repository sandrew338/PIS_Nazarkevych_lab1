import json
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path("logs/predictions.jsonl")


def log_prediction(payload: dict, prediction: int, probability: float, log_path: Path = LOG_PATH):
    """Дописує один inference-запит у JSONL-лог: час, ознаки, прогноз, ймовірність."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "features": payload,
        "prediction": prediction,
        "churn_probability": probability,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
