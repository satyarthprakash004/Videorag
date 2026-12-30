import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "replay.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Create tables if they do not exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recording_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recording_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
            );
            """
        )


def save_recording(title: str, source: str, chunk_texts: list[str]) -> int:
    """Persist a recording and its transcribed chunks, returning the recording ID."""
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO recordings (title, source, created_at) VALUES (?, ?, ?)",
            (title, source, now),
        )
        recording_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks (recording_id, chunk_index, text) VALUES (?, ?, ?)",
            [(recording_id, idx, text) for idx, text in enumerate(chunk_texts)],
        )
    return recording_id


def list_recordings() -> list[dict]:
    """Return all saved recordings, newest first."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT r.id, r.title, r.source, r.created_at, COUNT(c.id) AS chunk_count
            FROM recordings r
            LEFT JOIN chunks c ON c.recording_id = r.id
            GROUP BY r.id
            ORDER BY r.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_recording(recording_id: int) -> dict | None:
    """Return a recording with its ordered chunks and chat messages."""
    init_db()
    with _connect() as conn:
        rec = conn.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
        if rec is None:
            return None
        chunks = conn.execute(
            "SELECT chunk_index, text FROM chunks WHERE recording_id = ? ORDER BY chunk_index ASC",
            (recording_id,),
        ).fetchall()
        messages = conn.execute(
            "SELECT role, content FROM messages WHERE recording_id = ? ORDER BY id ASC",
            (recording_id,),
        ).fetchall()
    return {
        **dict(rec),
        "chunks": [dict(c) for c in chunks],
        "messages": [dict(m) for m in messages],
    }


def add_message(recording_id: int, role: str, content: str) -> None:
    """Append a Q&A message to a recording's history."""
    init_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (recording_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (recording_id, role, content, now),
        )


def delete_recording(recording_id: int) -> None:
    """Delete a recording and its chunks/messages."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))


def clear_messages(recording_id: int) -> None:
    """Delete all Q&A chat messages for a recording."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE recording_id = ?", (recording_id,))


def clear_all_recordings() -> list[int]:
    """Delete all recordings and return their IDs so vector collections can be cleaned up."""
    init_db()
    with _connect() as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM recordings").fetchall()]
        conn.execute("DELETE FROM recordings")
    return ids
