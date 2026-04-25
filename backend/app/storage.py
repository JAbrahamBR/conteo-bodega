import json
from pathlib import Path
from datetime import datetime

def save_prediction_log(data: dict, log_file: str = "backend/results/predictions_log.json"):
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            content = []
    else:
        content = []

    data["timestamp"] = datetime.now().isoformat()
    content.append(data)

    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")