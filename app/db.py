from __future__ import annotations

import os

import psycopg
from psycopg.rows import dict_row

from .config_loader import load_config


def dsn() -> str:
    pg = load_config().get("postgres") or {}
    host = os.getenv("POSTGRES_HOST") or pg.get("host") or "127.0.0.1"
    port = int(os.getenv("POSTGRES_PORT") or pg.get("port") or 5432)
    database = os.getenv("POSTGRES_DB") or pg.get("database") or "nast3"
    user = os.getenv("POSTGRES_USER") or pg.get("user") or "nast3"
    password = os.getenv("POSTGRES_PASSWORD") or pg.get("password") or "nast3"
    return f"host={host} port={port} dbname={database} user={user} password={password}"


def connect() -> psycopg.Connection:
    return psycopg.connect(dsn(), row_factory=dict_row)


def ping() -> bool:
    with connect() as conn:
        conn.execute("SELECT 1")
    return True
