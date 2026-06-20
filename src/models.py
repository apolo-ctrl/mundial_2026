"""Modelo de datos normalizado.

Estas dataclasses representan la información unificada que sale de
SofaScore y FootyStats, independientemente del formato original de cada
fuente. Son el "contrato" que consumirán las fases de ingeniería de
características y de modelado (1X2, Over/Under 2.5, BTTS, córners,
tarjetas, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional


def _to_iso(ts: Optional[int]) -> Optional[str]:
    """Convierte un timestamp epoch (segundos) a ISO-8601 UTC."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


@dataclass
class Team:
    """Equipo normalizado."""

    source: str                      # "sofascore" | "footystats"
    source_id: str                   # id del equipo en la fuente original
    name: str
    country: Optional[str] = None
    short_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatchStats:
    """Estadísticas de un partido relevantes para las predicciones.

    Todos los campos son opcionales porque no todas las fuentes ni todos
    los partidos (p. ej. encuentros futuros) tienen todos los datos.
    """

    # Goles
    home_goals: Optional[int] = None
    away_goals: Optional[int] = None

    # Tiros
    home_shots: Optional[int] = None
    away_shots: Optional[int] = None
    home_shots_on_target: Optional[int] = None
    away_shots_on_target: Optional[int] = None

    # Córners
    home_corners: Optional[int] = None
    away_corners: Optional[int] = None

    # Tarjetas
    home_yellow_cards: Optional[int] = None
    away_yellow_cards: Optional[int] = None
    home_red_cards: Optional[int] = None
    away_red_cards: Optional[int] = None

    # Posesión (%)
    home_possession: Optional[float] = None
    away_possession: Optional[float] = None

    # Métricas avanzadas
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Match:
    """Partido normalizado, núcleo del dataset de predicciones."""

    source: str
    source_id: str
    competition: str                 # p. ej. "FIFA World Cup 2026"
    season: Optional[str] = None

    kickoff_utc: Optional[str] = None  # ISO-8601
    status: Optional[str] = None       # "scheduled" | "finished" | "live" ...
    round_name: Optional[str] = None   # "Group A", "Round of 16", ...

    home_team: Optional[Team] = None
    away_team: Optional[Team] = None

    stats: MatchStats = field(default_factory=MatchStats)

    # --- objetivos de predicción derivados (se rellenan si hay resultado) ---
    result_1x2: Optional[str] = None   # "1" | "X" | "2"
    total_goals: Optional[int] = None
    over_2_5: Optional[bool] = None
    btts: Optional[bool] = None        # both teams to score

    @classmethod
    def from_timestamp(cls, ts: Optional[int], **kwargs: Any) -> "Match":
        return cls(kickoff_utc=_to_iso(ts), **kwargs)

    def compute_targets(self) -> None:
        """Calcula las variables objetivo a partir del marcador final.

        Solo tiene efecto si hay goles de local y visitante registrados.
        """
        hg, ag = self.stats.home_goals, self.stats.away_goals
        if hg is None or ag is None:
            return
        self.total_goals = hg + ag
        self.over_2_5 = self.total_goals > 2.5
        self.btts = hg > 0 and ag > 0
        if hg > ag:
            self.result_1x2 = "1"
        elif hg < ag:
            self.result_1x2 = "2"
        else:
            self.result_1x2 = "X"

    def to_dict(self) -> dict[str, Any]:
        data = {
            "source": self.source,
            "source_id": self.source_id,
            "competition": self.competition,
            "season": self.season,
            "kickoff_utc": self.kickoff_utc,
            "status": self.status,
            "round_name": self.round_name,
            "home_team": self.home_team.name if self.home_team else None,
            "home_team_id": self.home_team.source_id if self.home_team else None,
            "away_team": self.away_team.name if self.away_team else None,
            "away_team_id": self.away_team.source_id if self.away_team else None,
            "result_1x2": self.result_1x2,
            "total_goals": self.total_goals,
            "over_2_5": self.over_2_5,
            "btts": self.btts,
        }
        # Aplana las estadísticas con prefijo "stat_"
        for key, value in self.stats.to_dict().items():
            data[f"stat_{key}"] = value
        return data
