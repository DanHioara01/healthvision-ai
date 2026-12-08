import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "healthvision.db")


def get_connection():
    """Return a SQLite connection with row factory and foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    """Initialize an empty SQLite schema (all tables start with 0 rows)."""
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript(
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
        );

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
        );

        CREATE TABLE IF NOT EXISTS Jurnal_Zilnic (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            id_utilizator INTEGER NOT NULL,
            id_aliment INTEGER NOT NULL,
            gramaj_portie REAL NOT NULL,
            masa TEXT NOT NULL CHECK (masa IN ('Breakfast', 'Lunch', 'Dinner', 'Snacks')),
            data TEXT NOT NULL,
            creat_la TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (id_utilizator) REFERENCES Utilizatori(id) ON DELETE CASCADE,
            FOREIGN KEY (id_aliment) REFERENCES Alimente(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS Consum_Apa (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            id_utilizator INTEGER NOT NULL,
            cantitate_ml INTEGER NOT NULL DEFAULT 0,
            data TEXT NOT NULL,
            UNIQUE(id_utilizator, data),
            FOREIGN KEY (id_utilizator) REFERENCES Utilizatori(id) ON DELETE CASCADE
        );
        """
    )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Empty database initialized at {DB_PATH}")
