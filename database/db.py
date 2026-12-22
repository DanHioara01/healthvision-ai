"""
Database access layer for HealthVision AI.

PostgreSQL is used whenever `DATABASE_URL` is set (the deployed app points this at
a Supabase database so data lives outside Render's ephemeral filesystem and is
never wiped by a redeploy). Without `DATABASE_URL` the app falls back to a local
SQLite file, which keeps offline development working.

Queries are written once with qmark (`?`) placeholders and translated for
Postgres, so both backends share the same SQL style.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any, Optional, Sequence

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()

# SQLite location (local development, or a mounted disk). Ignored when DATABASE_URL is set.
DB_PATH = os.environ.get("DATABASE_PATH") or os.path.join(BASE_DIR, "healthvision.db")


def is_postgres() -> bool:
    """True when the app is configured to talk to PostgreSQL (e.g. Supabase)."""
    return DATABASE_URL.startswith(("postgres://", "postgresql://"))


def _to_pg(sql: str) -> str:
    """Translate qmark placeholders into psycopg's %s style."""
    return sql.replace("?", "%s")


class _PgCursor:
    """Thin wrapper that translates placeholders before hitting psycopg."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def execute(self, sql: str, params: Sequence[Any] = ()) -> "_PgCursor":
        self._raw.execute(_to_pg(sql), tuple(params or ()))
        return self

    def fetchone(self) -> Any:
        return self._raw.fetchone()

    def fetchall(self) -> Any:
        return self._raw.fetchall()

    def fetchmany(self, size: int = 1) -> Any:
        return self._raw.fetchmany(size)

    def close(self) -> None:
        self._raw.close()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._raw, item)


class _PgConnection:
    """Minimal sqlite3-like facade over a psycopg connection."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def execute(self, sql: str, params: Sequence[Any] = ()) -> _PgCursor:
        return _PgCursor(self._raw.cursor()).execute(sql, params)

    def cursor(self) -> _PgCursor:
        return _PgCursor(self._raw.cursor())

    def commit(self) -> None:
        self._raw.commit()

    def rollback(self) -> None:
        self._raw.rollback()

    def close(self) -> None:
        self._raw.close()


def _ensure_db_dir() -> None:
    """Make sure the folder that will hold the SQLite file exists."""
    directory = os.path.dirname(os.path.abspath(DB_PATH))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)


def get_connection():
    """Open a database connection (Postgres when configured, otherwise SQLite)."""
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        return _PgConnection(psycopg.connect(DATABASE_URL, row_factory=dict_row))

    _ensure_db_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


SCHEMA_SQLITE = (
    """
    CREATE TABLE IF NOT EXISTS Utilizatori (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nume TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        tinta_calorii INTEGER NOT NULL DEFAULT 2000,
        tinta_carbohidrati INTEGER NOT NULL DEFAULT 250,
        tinta_proteine INTEGER NOT NULL DEFAULT 140,
        tinta_grasimi INTEGER NOT NULL DEFAULT 65,
        tinta_apa_ml INTEGER NOT NULL DEFAULT 2000,
        obiectiv TEXT NOT NULL DEFAULT 'Balanced Nutrition',
        creat_la TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Alimente (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nume TEXT NOT NULL UNIQUE,
        eticheta_ai TEXT NOT NULL,
        calorii_100g REAL NOT NULL,
        proteine_100g REAL NOT NULL,
        carbohidrati_100g REAL NOT NULL,
        grasimi_100g REAL NOT NULL,
        categorie TEXT NOT NULL DEFAULT 'General',
        imagine TEXT DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Jurnal_Zilnic (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        id_utilizator INTEGER NOT NULL,
        id_aliment INTEGER NOT NULL,
        gramaj_portie REAL NOT NULL,
        masa TEXT NOT NULL CHECK (masa IN ('Breakfast', 'Lunch', 'Dinner', 'Snacks')),
        data TEXT NOT NULL,
        incredere REAL,
        model_ai TEXT DEFAULT '',
        creat_la TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (id_utilizator) REFERENCES Utilizatori(id) ON DELETE CASCADE,
        FOREIGN KEY (id_aliment) REFERENCES Alimente(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Consum_Apa (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        id_utilizator INTEGER NOT NULL,
        cantitate_ml INTEGER NOT NULL DEFAULT 0,
        data TEXT NOT NULL,
        UNIQUE(id_utilizator, data),
        FOREIGN KEY (id_utilizator) REFERENCES Utilizatori(id) ON DELETE CASCADE
    )
    """,
)

SCHEMA_POSTGRES = (
    """
    CREATE TABLE IF NOT EXISTS Utilizatori (
        id SERIAL PRIMARY KEY,
        nume TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        tinta_calorii INTEGER NOT NULL DEFAULT 2000,
        tinta_carbohidrati INTEGER NOT NULL DEFAULT 250,
        tinta_proteine INTEGER NOT NULL DEFAULT 140,
        tinta_grasimi INTEGER NOT NULL DEFAULT 65,
        tinta_apa_ml INTEGER NOT NULL DEFAULT 2000,
        obiectiv TEXT NOT NULL DEFAULT 'Balanced Nutrition',
        creat_la TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Alimente (
        id SERIAL PRIMARY KEY,
        nume TEXT NOT NULL UNIQUE,
        eticheta_ai TEXT NOT NULL,
        calorii_100g DOUBLE PRECISION NOT NULL,
        proteine_100g DOUBLE PRECISION NOT NULL,
        carbohidrati_100g DOUBLE PRECISION NOT NULL,
        grasimi_100g DOUBLE PRECISION NOT NULL,
        categorie TEXT NOT NULL DEFAULT 'General',
        imagine TEXT DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Jurnal_Zilnic (
        id SERIAL PRIMARY KEY,
        id_utilizator INTEGER NOT NULL REFERENCES Utilizatori(id) ON DELETE CASCADE,
        id_aliment INTEGER NOT NULL REFERENCES Alimente(id) ON DELETE CASCADE,
        gramaj_portie DOUBLE PRECISION NOT NULL,
        masa TEXT NOT NULL CHECK (masa IN ('Breakfast', 'Lunch', 'Dinner', 'Snacks')),
        data TEXT NOT NULL,
        incredere DOUBLE PRECISION,
        model_ai TEXT DEFAULT '',
        creat_la TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS Consum_Apa (
        id SERIAL PRIMARY KEY,
        id_utilizator INTEGER NOT NULL REFERENCES Utilizatori(id) ON DELETE CASCADE,
        cantitate_ml INTEGER NOT NULL DEFAULT 0,
        data TEXT NOT NULL,
        UNIQUE(id_utilizator, data)
    )
    """,
)


def _migrate(conn) -> None:
    """Add columns introduced after the first schema version to old databases."""
    try:
        if is_postgres():
            conn.execute("ALTER TABLE Jurnal_Zilnic ADD COLUMN IF NOT EXISTS incredere DOUBLE PRECISION")
            conn.execute("ALTER TABLE Jurnal_Zilnic ADD COLUMN IF NOT EXISTS model_ai TEXT DEFAULT ''")
        else:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(Jurnal_Zilnic)").fetchall()}
            if "incredere" not in cols:
                conn.execute("ALTER TABLE Jurnal_Zilnic ADD COLUMN incredere REAL")
            if "model_ai" not in cols:
                conn.execute("ALTER TABLE Jurnal_Zilnic ADD COLUMN model_ai TEXT DEFAULT ''")
    except Exception:
        pass  # table does not exist yet (no-op migration)


def init_db() -> None:
    """Create the schema when missing and apply small column migrations."""
    statements = SCHEMA_POSTGRES if is_postgres() else SCHEMA_SQLITE
    conn = get_connection()
    try:
        for statement in statements:
            conn.execute(statement)
        _migrate(conn)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized ({'Postgres' if is_postgres() else DB_PATH})")
