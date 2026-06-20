"""Extractor para FootyStats (API oficial de pago).

Documentación: https://footystats.org/api/documentations/
Base URL: https://api.football-data-api.com

Endpoints usados:
  - /league-list?key=...            -> listar ligas/temporadas (season_id)
  - /league-matches?key=...&season_id=...  -> partidos de una temporada
  - /todays-matches?key=...          -> partidos del día (opcional)

La API devuelve un objeto con 'data' (lista o dict) y, a veces, paginación
en 'pager'. El parseo es defensivo porque algunos campos solo existen para
partidos ya jugados.
"""
from __future__ import annotations

from typing import Any, Optional

from src.config import settings
from src.extractors.base import BaseExtractor
from src.models import Match, MatchStats, Team
from src.utils.http import HttpClient
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

FOOTYSTATS_BASE = "https://api.football-data-api.com"
COMPETITION_NAME = "FIFA World Cup 2026"


class FootyStatsExtractor(BaseExtractor):
    source_name = "footystats"

    def __init__(
        self,
        api_key: Optional[str] = None,
        season_id: Optional[str] = None,
        *,
        client: Optional[HttpClient] = None,
    ) -> None:
        self.api_key = api_key or settings.footystats_api_key
        self.season_id = season_id or settings.footystats_worldcup_season_id or None
        self.client = client or HttpClient(base_url=FOOTYSTATS_BASE)
        self._raw: dict[str, Any] = {}

    def _params(self, **extra: Any) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(
                "Falta FOOTYSTATS_API_KEY. Añádela a tu .env "
                "(https://footystats.org/api/)."
            )
        params = {"key": self.api_key}
        params.update({k: v for k, v in extra.items() if v is not None})
        return params

    # ------------------------------------------------------ descubrimiento
    def list_leagues(self) -> list[dict[str, Any]]:
        """Lista ligas/competiciones con sus season_id disponibles."""
        data = self.client.get_json("/league-list", self._params())
        leagues = data.get("data", []) if isinstance(data, dict) else []
        logger.info("FootyStats: %d ligas disponibles.", len(leagues))
        return leagues

    def find_worldcup_seasons(self) -> list[dict[str, Any]]:
        """Filtra las ligas cuyo nombre contiene 'World Cup'."""
        matches = []
        for league in self.list_leagues():
            name = str(league.get("name", "")).lower()
            if "world cup" in name or "mundial" in name:
                matches.append(league)
        logger.info("FootyStats: %d competiciones 'World Cup'.", len(matches))
        return matches

    # ------------------------------------------------------------- partidos
    def _fetch_league_matches(self) -> list[dict[str, Any]]:
        if not self.season_id:
            raise RuntimeError(
                "Falta FOOTYSTATS_WORLDCUP_SEASON_ID. Ejecuta "
                "'footystats-leagues' y rellena el .env."
            )
        all_matches: list[dict[str, Any]] = []
        page = 1
        while True:
            data = self.client.get_json(
                "/league-matches",
                self._params(season_id=self.season_id, page=page),
            )
            batch = data.get("data", []) if isinstance(data, dict) else []
            if not batch:
                break
            all_matches.extend(batch)

            pager = data.get("pager") or {}
            max_page = pager.get("max_page", page)
            if page >= max_page or page > 50:
                break
            page += 1
        logger.info("FootyStats: %d partidos descargados.", len(all_matches))
        return all_matches

    # ---------------------------------------------------------- normalizado
    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        try:
            iv = int(value)
            return iv if iv >= 0 else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_float(value: Any) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _normalize_match(self, m: dict[str, Any]) -> Match:
        home = Team(
            source="footystats",
            source_id=str(m.get("homeID", "")),
            name=m.get("home_name", ""),
        )
        away = Team(
            source="footystats",
            source_id=str(m.get("awayID", "")),
            name=m.get("away_name", ""),
        )

        stats = MatchStats(
            home_goals=self._as_int(m.get("homeGoalCount")),
            away_goals=self._as_int(m.get("awayGoalCount")),
            home_corners=self._as_int(m.get("team_a_corners")),
            away_corners=self._as_int(m.get("team_b_corners")),
            home_yellow_cards=self._as_int(m.get("team_a_yellow_cards")),
            away_yellow_cards=self._as_int(m.get("team_b_yellow_cards")),
            home_red_cards=self._as_int(m.get("team_a_red_cards")),
            away_red_cards=self._as_int(m.get("team_b_red_cards")),
            home_shots_on_target=self._as_int(m.get("team_a_shotsOnTarget")),
            away_shots_on_target=self._as_int(m.get("team_b_shotsOnTarget")),
            home_shots=self._as_int(m.get("team_a_shots")),
            away_shots=self._as_int(m.get("team_b_shots")),
            home_possession=self._as_float(m.get("team_a_possession")),
            away_possession=self._as_float(m.get("team_b_possession")),
            home_xg=self._as_float(m.get("team_a_xg")),
            away_xg=self._as_float(m.get("team_b_xg")),
        )

        # status: "complete" | "incomplete" | "suspended" ...
        status = m.get("status")
        kickoff = self._as_int(m.get("date_unix"))

        match = Match.from_timestamp(
            kickoff,
            source="footystats",
            source_id=str(m.get("id", "")),
            competition=COMPETITION_NAME,
            season=self.season_id,
            status=status,
            round_name=m.get("roundID") and f"Round {m.get('roundID')}",
            home_team=home,
            away_team=away,
            stats=stats,
        )
        match.compute_targets()
        return match

    # ----------------------------------------------------------- interfaz
    def fetch_matches(self) -> list[Match]:
        raw = self._fetch_league_matches()
        self._raw["league_matches"] = raw
        matches = [self._normalize_match(m) for m in raw]
        logger.info("FootyStats: %d partidos normalizados.", len(matches))
        return matches

    def fetch_raw(self) -> dict[str, Any]:
        return self._raw
