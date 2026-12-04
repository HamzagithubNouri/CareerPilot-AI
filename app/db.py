"""Historique des analyses dans SQLite (un simple fichier, rien à installer)."""
import sqlite3

from app.config import settings


def _conn():
    c = sqlite3.connect(settings.db_path)
    c.execute("CREATE TABLE IF NOT EXISTS analyses (id INTEGER PRIMARY KEY, "
              "created TEXT DEFAULT CURRENT_TIMESTAMP, result TEXT)")
    return c


def save_analysis(final_text: str):
    with _conn() as c:
        c.execute("INSERT INTO analyses (result) VALUES (?)", (final_text,))


def list_analyses():
    with _conn() as c:
        return c.execute("SELECT id, created, result FROM analyses ORDER BY id DESC").fetchall()
