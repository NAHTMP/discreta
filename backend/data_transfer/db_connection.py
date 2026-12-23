import sqlite3
from pathlib import Path


def get_connection(path=None):
    """Open an existing SQLite file read-only, retaining the original local default."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "database" / "unique_cannabaceae.db"
    uri = Path(path).resolve().as_uri()
    return sqlite3.connect(uri + "?mode=ro", uri=True)
