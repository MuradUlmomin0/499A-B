"""Local persistence for dashboard incidents and operator settings."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3


class IncidentStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as database, database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    confirmed_at TEXT NOT NULL,
                    document TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS incidents_by_time ON incidents(confirmed_at);
                CREATE TABLE IF NOT EXISTS dashboard_settings (
                    key TEXT PRIMARY KEY,
                    document TEXT NOT NULL
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=3)

    def record(self, incident):
        with closing(self._connect()) as database, database:
            database.execute(
                """INSERT INTO incidents (id, confirmed_at, document) VALUES (?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET document = excluded.document""",
                (incident["id"], incident["confirmed_at"], json.dumps(incident, allow_nan=False)),
            )

    def history(self, limit=100):
        with closing(self._connect()) as database:
            rows = database.execute(
                "SELECT document FROM incidents ORDER BY confirmed_at DESC, id DESC LIMIT ?", (limit,),
            ).fetchall()
        return [json.loads(value) for value, in rows]

    def dashboard_counts(self):
        with closing(self._connect()) as database:
            today, latest = database.execute("""
                SELECT COUNT(*) FILTER (WHERE date(confirmed_at, 'localtime') = date('now', 'localtime')),
                       MAX(confirmed_at)
                FROM incidents
            """).fetchone()
        return {"today": today, "last_alert": latest}

    def settings(self):
        with closing(self._connect()) as database:
            row = database.execute(
                "SELECT document FROM dashboard_settings WHERE key = 'fleet'",
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_settings(self, settings):
        with closing(self._connect()) as database, database:
            database.execute(
                """INSERT INTO dashboard_settings (key, document) VALUES ('fleet', ?)
                   ON CONFLICT(key) DO UPDATE SET document = excluded.document""",
                (json.dumps(settings),),
            )
