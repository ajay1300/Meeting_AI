import os, uuid, json, time
from pathlib import Path

UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "./uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def save_upload_file(fileobj: bytes, filename: str) -> str:
    path = Path(UPLOAD_DIR) / filename
    with open(path, "wb") as f:
        f.write(fileobj)
    return str(path)


def make_id(prefix: str = "m") -> str:
    return prefix + "-" + uuid.uuid4().hex[:12]


def now_ts() -> int:
    return int(time.time())
