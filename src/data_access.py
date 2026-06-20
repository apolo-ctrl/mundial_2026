"""Acceso a los datos extraídos (Fase 1) sin dependencias de terceros.

Lee la tabla ``matches`` de la base SQLite generada por la capa de
extracción y devuelve registros tipados (``MatchRecord``). Usa solo la
librería estándar (``sqlite3``), por lo que funciona y se puede probar
aunque no estén instaladas pandas/sklearn/xgboost.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.config import settings
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_TABLE = "matches"


def _to_int(value: object) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _to_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass
class MatchRecord:
    """Registro plano de un partido tal como se usa en el modelado."""

    source: str
    source_id: str
    kickoff_utc: Optional[str]
    status: Optional[str]
    home_team: Optional[str]
    away_team: Optional[str]
    home_goals: Optional[int]
    away_goals: Optional[int]
    home_corners: Optional[int] = None
    away_corners: Optional[int] = None
    home_yellow: Optional[int] = None
    away_yellow: Optional[int] = None

    @property
    def is_finished(self) -> bool:
        """True si el partido tiene un marcador final utilizable."""
        return self.home_goals is not None and self.away_goals is not None

    @property
    def total_goals(self) -> Optional[int]:
        if not self.is_finished:
            return None
        return (self.home_goals or 0) + (self.away_goals or 0)


def default_db_path() -> Path:
    return settings.processed_dir / "worldcup2026.sqlite"


def _row_to_record(row: sqlite3.Row) -> MatchRecord:
    keys = row.keys()

    def col(name: str) -> object:
        return row[name] if name in keys else None

    return MatchRecord(
        source=str(col("source") or ""),
        source_id=str(col("source_id") or ""),
        kickoff_utc=(col("kickoff_utc") or None),  # type: ignore[arg-type]
        status=(col("status") or None),  # type: ignore[arg-type]
        home_team=(col("home_team") or None),  # type: ignore[arg-type]
        away_team=(col("away_team") or None),  # type: ignore[arg-type]
        home_goals=_to_int(col("stat_home_goals")),
        away_goals=_to_int(col("stat_away_goals")),
        home_corners=_to_int(col("stat_home_corners")),
        away_corners=_to_int(col("stat_away_corners")),
        home_yellow=_to_int(col("stat_home_yellow_cards")),
        away_yellow=_to_int(col("stat_away_yellow_cards")),
    )


def load_matches(
    db_path: Optional[Path] = None,
    *,
    source: Optional[str] = None,
) -> list[MatchRecord]:
    """Carga todos los partidos de la base, opcionalmente filtrando por fuente.

    Ordena por fecha de inicio (los registros sin fecha van al final) para
    que el cálculo de forma/Elo respete el orden cronológico.
    """
    path = db_path or default_db_path()
    if not path.exists():
        raise FileNotFoundError(
            f"No existe la base de datos {path}. Ejecuta primero la "
            "extracción: python run_extract.py extract --source both"
        )

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        query = f"SELECT * FROM {_TABLE}"
        params: tuple = ()
        if source:
            query += " WHERE source = ?"
            params = (source,)
        rows = conn.execute(query, params).fetchall()

    records = [_row_to_record(r) for r in rows]
    records.sort(key=lambda r: (r.kickoff_utc is None, r.kickoff_utc or ""))
    logger.info("Cargados %d partidos desde %s", len(records), path.name)
    return records


def split_finished_upcoming(
    records: list[MatchRecord],
) -> tuple[list[MatchRecord], list[MatchRecord]]:
    """Separa partidos con resultado (entrenamiento) de los futuros (a predecir)."""
    finished = [r for r in records if r.is_finished and r.home_team and r.away_team]
    upcoming = [
        r
        for r in records
        if not r.is_finished and r.home_team and r.away_team
    ]
    return finished, upcoming
