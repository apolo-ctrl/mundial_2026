"""Extractor para SofaScore (API NO oficial / wrapper comunitario).

SofaScore no publica una API oficial, pero la web consume endpoints JSON
en ``https://api.sofascore.com/api/v1`` que podemos replicar. Este módulo
encapsula esos endpoints y normaliza la respuesta a nuestro modelo.

Endpoints usados:
  - /unique-tournament/{id}/seasons
  - /unique-tournament/{id}/season/{season}/events/{last|next}/{page}
  - /event/{id}/statistics

IMPORTANTE: al ser una API no documentada, su estructura puede cambiar.
El código está escrito de forma defensiva (usa .get() en todas partes).
"""
from __future__ import annotations

from typing import Any, Optional

from src.config import settings
from src.extractors.base import BaseExtractor
from src.models import Match, MatchStats, Team
from src.utils.http import HttpClient
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

SOFASCORE_BASE = "https://api.sofascore.com/api/v1"
COMPETITION_NAME = "FIFA World Cup 2026"


class SofaScoreExtractor(BaseExtractor):
    source_name = "sofascore"

    def __init__(
        self,
        unique_tournament_id: Optional[int] = None,
        season_id: Optional[str] = None,
        *,
        client: Optional[HttpClient] = None,
    ) -> None:
        self.unique_tournament_id = (
            unique_tournament_id or settings.sofascore_unique_tournament_id
        )
        self.season_id = season_id or settings.sofascore_season_id or None
        # SofaScore exige una cabecera Referer coherente con el origen web.
        self.client = client or HttpClient(
            base_url=SOFASCORE_BASE,
            default_headers={
                "Referer": "https://www.sofascore.com/",
                "Origin": "https://www.sofascore.com",
            },
        )
        self._raw: dict[str, Any] = {}

    # ------------------------------------------------------ descubrimiento
    def list_seasons(self) -> list[dict[str, Any]]:
        """Lista las temporadas disponibles del torneo (para hallar 2026)."""
        data = self.client.get_json(
            f"/unique-tournament/{self.unique_tournament_id}/seasons"
        )
        seasons = data.get("seasons", []) if isinstance(data, dict) else []
        logger.info("SofaScore: %d temporadas encontradas.", len(seasons))
        return seasons

    def resolve_worldcup_2026_season(self) -> Optional[str]:
        """Intenta localizar automáticamente la temporada del Mundial 2026."""
        for season in self.list_seasons():
            year = str(season.get("year", ""))
            name = str(season.get("name", ""))
            if "2026" in year or "2026" in name:
                sid = str(season.get("id"))
                logger.info(
                    "SofaScore: temporada 2026 detectada id=%s (%s)", sid, name
                )
                return sid
        logger.warning("SofaScore: no se encontró temporada 2026 automáticamente.")
        return None

    # ------------------------------------------------------------- eventos
    def _fetch_event_pages(self, kind: str) -> list[dict[str, Any]]:
        """Pagina los eventos pasados ('last') o futuros ('next')."""
        if not self.season_id:
            raise RuntimeError(
                "Falta SOFASCORE_SEASON_ID. Ejecuta primero "
                "'sofascore-find-worldcup' y rellena el .env."
            )
        events: list[dict[str, Any]] = []
        page = 0
        while True:
            path = (
                f"/unique-tournament/{self.unique_tournament_id}"
                f"/season/{self.season_id}/events/{kind}/{page}"
            )
            try:
                data = self.client.get_json(path)
            except Exception as exc:  # noqa: BLE001 - fin de paginación / 404
                logger.debug("Fin de paginación %s en page=%d (%s)", kind, page, exc)
                break
            batch = data.get("events", []) if isinstance(data, dict) else []
            if not batch:
                break
            events.extend(batch)
            has_next = bool(data.get("hasNextPage"))
            page += 1
            if not has_next or page > 20:  # límite de seguridad
                break
        logger.info("SofaScore: %d eventos '%s'.", len(events), kind)
        return events

    def fetch_event_statistics(self, event_id: int) -> dict[str, Any]:
        """Estadísticas detalladas de un partido (córners, tiros, etc.)."""
        try:
            return self.client.get_json(f"/event/{event_id}/statistics")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Sin estadísticas para evento %s (%s)", event_id, exc)
            return {}

    # ---------------------------------------------------------- normalizado
    @staticmethod
    def _team_from_event(node: dict[str, Any]) -> Optional[Team]:
        if not node:
            return None
        return Team(
            source="sofascore",
            source_id=str(node.get("id", "")),
            name=node.get("name", ""),
            short_name=node.get("shortName"),
            country=(node.get("country") or {}).get("name"),
        )

    @staticmethod
    def _parse_statistics(stats_payload: dict[str, Any], stats: MatchStats) -> None:
        """Rellena MatchStats a partir del bloque 'statistics' de SofaScore.

        La estructura es: groups -> statisticsItems con 'home'/'away' como
        strings. Mapeamos por el nombre del indicador.
        """
        if not isinstance(stats_payload, dict):
            return
        all_periods = stats_payload.get("statistics", [])
        # Buscamos el periodo "ALL" (partido completo).
        period = next(
            (p for p in all_periods if p.get("period") == "ALL"),
            all_periods[0] if all_periods else None,
        )
        if not period:
            return

        def _to_num(value: Any) -> Optional[float]:
            try:
                # posesión llega como "55%"
                return float(str(value).replace("%", "").strip())
            except (TypeError, ValueError):
                return None

        mapping = {
            "Ball possession": ("home_possession", "away_possession", float),
            "Total shots": ("home_shots", "away_shots", int),
            "Shots on target": ("home_shots_on_target", "away_shots_on_target", int),
            "Corner kicks": ("home_corners", "away_corners", int),
            "Yellow cards": ("home_yellow_cards", "away_yellow_cards", int),
            "Red cards": ("home_red_cards", "away_red_cards", int),
            "Expected goals": ("home_xg", "away_xg", float),
        }

        for group in period.get("groups", []):
            for item in group.get("statisticsItems", []):
                name = item.get("name")
                if name not in mapping:
                    continue
                home_attr, away_attr, caster = mapping[name]
                hv, av = _to_num(item.get("home")), _to_num(item.get("away"))
                if hv is not None:
                    setattr(stats, home_attr, caster(hv))
                if av is not None:
                    setattr(stats, away_attr, caster(av))

    def _normalize_event(
        self, event: dict[str, Any], with_stats: bool
    ) -> Match:
        home = event.get("homeTeam", {})
        away = event.get("awayTeam", {})
        home_score = (event.get("homeScore") or {}).get("current")
        away_score = (event.get("awayScore") or {}).get("current")
        status = (event.get("status") or {}).get("type")  # "finished"...

        stats = MatchStats(home_goals=home_score, away_goals=away_score)

        match = Match.from_timestamp(
            event.get("startTimestamp"),
            source="sofascore",
            source_id=str(event.get("id", "")),
            competition=COMPETITION_NAME,
            season=self.season_id,
            status=status,
            round_name=(event.get("roundInfo") or {}).get("name"),
            home_team=self._team_from_event(home),
            away_team=self._team_from_event(away),
            stats=stats,
        )

        if with_stats and status == "finished":
            raw_stats = self.fetch_event_statistics(int(event["id"]))
            self._raw.setdefault("event_statistics", {})[str(event["id"])] = raw_stats
            self._parse_statistics(raw_stats, match.stats)

        match.compute_targets()
        return match

    # ----------------------------------------------------------- interfaz
    def fetch_matches(self, with_stats: bool = True) -> list[Match]:
        past = self._fetch_event_pages("last")
        future = self._fetch_event_pages("next")
        self._raw["events_last"] = past
        self._raw["events_next"] = future

        matches = [self._normalize_event(ev, with_stats) for ev in past]
        matches += [self._normalize_event(ev, with_stats=False) for ev in future]
        logger.info("SofaScore: %d partidos normalizados.", len(matches))
        return matches

    def fetch_raw(self) -> dict[str, Any]:
        return self._raw
