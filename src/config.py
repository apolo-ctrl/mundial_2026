"""Configuración central del proyecto.

Carga las variables desde el archivo .env (si existe) y expone una
instancia ``settings`` lista para usar en el resto de la aplicación.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Carga el .env ubicado en la raíz del proyecto (un nivel por encima de /src).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Valores de configuración resueltos en tiempo de ejecución."""

    # FootyStats
    footystats_api_key: str = os.getenv("FOOTYSTATS_API_KEY", "").strip()
    footystats_worldcup_season_id: str = os.getenv(
        "FOOTYSTATS_WORLDCUP_SEASON_ID", ""
    ).strip()

    # SofaScore
    sofascore_unique_tournament_id: int = _get_int(
        "SOFASCORE_UNIQUE_TOURNAMENT_ID", 16
    )
    sofascore_season_id: str = os.getenv("SOFASCORE_SEASON_ID", "").strip()

    # Comportamiento
    request_delay_seconds: float = _get_float("REQUEST_DELAY_SECONDS", 1.5)
    cache_ttl_seconds: int = _get_int("CACHE_TTL_SECONDS", 3600)

    # Rutas
    project_root: Path = _PROJECT_ROOT
    data_dir: Path = field(
        default_factory=lambda: _PROJECT_ROOT
        / os.getenv("DATA_DIR", "data").strip()
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / ".cache"

    def ensure_dirs(self) -> None:
        """Crea las carpetas de datos si no existen."""
        for path in (self.raw_dir, self.processed_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)

    def require_footystats_key(self) -> str:
        if not self.footystats_api_key:
            raise RuntimeError(
                "Falta FOOTYSTATS_API_KEY. Añádela a tu archivo .env "
                "(consíguela en https://footystats.org/api/)."
            )
        return self.footystats_api_key


settings = Settings()
