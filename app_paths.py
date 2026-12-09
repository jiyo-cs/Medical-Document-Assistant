import os
import shutil
import sys
from pathlib import Path

APP_NAME = "MedicalRAG"


def _get_app_data_dir() -> Path:
    override = os.environ.get("MEDICALRAG_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / APP_NAME


APP_DATA_DIR = _get_app_data_dir()
DATA_DIR = APP_DATA_DIR / "medical_data"
DB_PATH = APP_DATA_DIR / "chat_history.db"
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _candidate_directories():
    candidates = [Path.cwd(), Path(__file__).resolve().parent, Path(r"C:\MedicalRAG_Data")]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent])
    seen = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        key = str(candidate).casefold()
        if key not in seen and candidate != APP_DATA_DIR:
            seen.add(key)
            yield candidate


def migrate_legacy_data():
    """Copy legacy data into the current data directory without overwriting it."""
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        for folder in _candidate_directories():
            source = folder / "chat_history.db"
            if source.is_file() and source.resolve() != DB_PATH.resolve():
                shutil.copy2(source, DB_PATH)
                break

    if not (DATA_DIR / "faiss.index").exists() or not (DATA_DIR / "chunks.json").exists():
        for folder in _candidate_directories():
            source = folder / "medical_data"
            if source.is_dir() and source.resolve() != DATA_DIR.resolve():
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                for item in source.iterdir():
                    destination = DATA_DIR / item.name
                    if not destination.exists():
                        if item.is_dir():
                            shutil.copytree(item, destination)
                        else:
                            shutil.copy2(item, destination)
                break
    return APP_DATA_DIR
