from pathlib import Path
from uuid import uuid4

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def unique_filename(original_name: str, prefix: str = "") -> str:
    ext = Path(original_name).suffix.lower() or ".jpg"
    return f"{prefix}{uuid4().hex}{ext}"