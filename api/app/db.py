import psycopg

from app.config import get_settings


def check_database() -> bool:
    """Return True if Postgres answers a trivial query."""
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False
