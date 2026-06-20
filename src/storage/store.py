"""Guardado de datos en tres formatos complementarios:

1. JSON crudo (data/raw/)  -> respaldo fiel de lo que devolvió cada fuente.
2. CSV normalizado (data/processed/) -> cómodo para inspección y pandas.
3. SQLite (data/processed/worldcup2026.sqlite) -> consultas y dataset ML.

Todo se escribe con rutas de pathlib, lo que funciona igual en Windows.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import settings
from src.models import Match
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_DB_NAME = "worldcup2026.sqlite"
_TABLE = "matches"


def _timestamp_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_raw(source: str, payload: Any) -> Path:
    """Guarda el payload crudo de una fuente con marca de tiempo."""
    settings.ensure_dirs()
    path = settings.raw_dir / f"{source}_{_timestamp_tag()}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    logger.info("Raw guardado: %s", path)
    return path


def matches_to_dataframe(matches: Iterable[Match]) -> pd.DataFrame:
    rows = [m.to_dict() for m in matches]
    df = pd.DataFrame(rows)
    return df


def save_csv(matches: Iterable[Match], source: str) -> Path:
    """Exporta los partidos normalizados a CSV."""
    settings.ensure_dirs()
    df = matches_to_dataframe(matches)
    path = settings.processed_dir / f"matches_{source}.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    logger.info("CSV guardado: %s (%d filas)", path, len(df))
    return path


def save_sqlite(matches: Iterable[Match]) -> Path:
    """Inserta/actualiza partidos en SQLite.

    La clave primaria compuesta (source, source_id) evita duplicados al
    re-ejecutar la extracción: si un partido ya existe, se reemplaza con
    los datos más recientes (UPSERT vía INSERT OR REPLACE).
    """
    settings.ensure_dirs()
    df = matches_to_dataframe(matches)
    if df.empty:
        logger.warning("No hay partidos que guardar en SQLite.")
        return settings.processed_dir / _DB_NAME

    db_path = settings.processed_dir / _DB_NAME
    columns = list(df.columns)

    col_defs = ",\n  ".join(f'"{c}" TEXT' for c in columns)
    create_sql = (
        f'CREATE TABLE IF NOT EXISTS {_TABLE} (\n  {col_defs},\n'
        '  PRIMARY KEY ("source", "source_id")\n);'
    )
    placeholders = ", ".join("?" for _ in columns)
    col_list = ", ".join(f'"{c}"' for c in columns)
    insert_sql = (
        f"INSERT OR REPLACE INTO {_TABLE} ({col_list}) VALUES ({placeholders});"
    )

    with sqlite3.connect(db_path) as conn:
        conn.execute(create_sql)
        conn.executemany(
            insert_sql,
            [tuple(None if pd.isna(v) else str(v) for v in row) for row in df.values],
        )
        conn.commit()
        count = conn.execute(f"SELECT COUNT(*) FROM {_TABLE}").fetchone()[0]
    logger.info("SQLite actualizado: %s (%d filas totales)", db_path, count)
    return db_path


def persist_all(matches: list[Match], raw: dict[str, Any], source: str) -> dict[str, Path]:
    """Guarda raw + CSV + SQLite de una sola fuente y devuelve las rutas."""
    paths = {
        "raw": save_raw(source, raw),
        "csv": save_csv(matches, source),
        "sqlite": save_sqlite(matches),
    }
    return paths
