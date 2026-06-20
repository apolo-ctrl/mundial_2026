"""Modelos dedicados de córners y tarjetas (Python puro, sin dependencias).

Córners y tarjetas son datos de conteo, así que se modelan muy bien con una
distribución de Poisson, igual que los goles. La idea:

1. Para cada equipo se estima su tendencia a GENERAR el evento (córners a
   favor / tarjetas propias) y a INDUCIRLO en el rival (córners en contra /
   tarjetas del rival), en relación con la media de la competición.
2. Con esas fuerzas se calculan los valores esperados (lambda) de local y
   visitante para un partido concreto.
3. Como la suma de dos Poisson independientes es otra Poisson, el TOTAL del
   partido sigue Poisson(lam_local + lam_visitante). De ahí salen las
   probabilidades Over/Under para cualquier línea (8.5, 9.5, 4.5, ...).

``CountMarketModel`` es genérico (sirve para córners, tarjetas o cualquier
conteo). ``CornersCardsModel`` agrupa una instancia para córners y otra para
tarjetas y expone una predicción conjunta.

Solo usa ``math`` de la stdlib, por lo que es totalmente testeable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Líneas de mercado habituales en casas de apuestas.
DEFAULT_CORNER_LINES = [8.5, 9.5, 10.5, 11.5]
DEFAULT_CARD_LINES = [3.5, 4.5, 5.5]


def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def prob_over_line(lam_total: float, line: float, max_count: int = 40) -> float:
    """P(total > line) para un total ~ Poisson(lam_total).

    Como las líneas son .5, ``total > line`` equivale a ``total >= ceil(line)``.
    """
    threshold = math.ceil(line)  # p. ej. línea 9.5 -> necesita 10+
    cumulative_below = sum(poisson_pmf(k, lam_total) for k in range(threshold))
    return max(0.0, min(1.0, 1.0 - cumulative_below))


@dataclass
class CountStrength:
    produced: float = 1.0   # tendencia a generar el evento (>1 = más)
    induced: float = 1.0    # tendencia a provocarlo en el rival
    matches: int = 0


@dataclass
class CountMarketModel:
    """Modelo Poisson genérico para un estadístico de conteo por equipos."""

    name: str = "count"
    shrinkage: float = 5.0
    league_home_avg: float = 5.0
    league_away_avg: float = 4.5
    max_count: int = 40
    teams: dict[str, CountStrength] = field(default_factory=dict)
    fitted: bool = False

    # --------------------------------------------------------------- ajuste
    def fit(
        self,
        matches: Iterable,
        value_getter: Callable[[object], Optional[tuple[int, int]]],
    ) -> "CountMarketModel":
        """Estima fuerzas a partir de partidos con el conteo disponible.

        ``value_getter`` recibe un partido y devuelve ``(valor_local,
        valor_visitante)`` o ``None`` si ese partido no tiene el dato.
        """
        rows: list[tuple[str, str, int, int]] = []
        for m in matches:
            if not (getattr(m, "home_team", None) and getattr(m, "away_team", None)):
                continue
            values = value_getter(m)
            if values is None:
                continue
            hv, av = values
            if hv is None or av is None:
                continue
            rows.append((m.home_team, m.away_team, int(hv), int(av)))

        if not rows:
            raise ValueError(
                f"No hay partidos con datos de '{self.name}' para entrenar."
            )

        n = len(rows)
        self.league_home_avg = max(sum(r[2] for r in rows) / n, 0.05)
        self.league_away_avg = max(sum(r[3] for r in rows) / n, 0.05)
        league_avg = (self.league_home_avg + self.league_away_avg) / 2.0

        produced: dict[str, float] = {}
        induced: dict[str, float] = {}
        played: dict[str, int] = {}

        for home, away, hv, av in rows:
            for team, own, opp in ((home, hv, av), (away, av, hv)):
                produced[team] = produced.get(team, 0.0) + own
                induced[team] = induced.get(team, 0.0) + opp
                played[team] = played.get(team, 0) + 1

        for team, games in played.items():
            avg_prod = produced[team] / games
            avg_ind = induced[team] / games
            w = games / (games + self.shrinkage)
            self.teams[team] = CountStrength(
                produced=max(w * (avg_prod / league_avg) + (1 - w), 0.2),
                induced=max(w * (avg_ind / league_avg) + (1 - w), 0.2),
                matches=games,
            )

        self.fitted = True
        logger.info(
            "CountMarketModel '%s' entrenado: %d equipos, %d partidos "
            "(media local=%.2f, visitante=%.2f).",
            self.name, len(self.teams), n,
            self.league_home_avg, self.league_away_avg,
        )
        return self

    # ------------------------------------------------------------ predicción
    def _strength(self, team: str) -> CountStrength:
        return self.teams.get(team, CountStrength())

    def expected_values(self, home_team: str, away_team: str) -> tuple[float, float]:
        h = self._strength(home_team)
        a = self._strength(away_team)
        # El conteo local depende de lo que el local genera y de lo que el
        # visitante induce en el rival.
        lam_home = h.produced * a.induced * self.league_home_avg
        lam_away = a.produced * h.induced * self.league_away_avg
        return max(lam_home, 0.01), max(lam_away, 0.01)

    def predict(
        self,
        home_team: str,
        away_team: str,
        lines: Optional[list[float]] = None,
    ) -> dict:
        if not self.fitted:
            raise RuntimeError(f"El modelo '{self.name}' no está entrenado.")
        lam_home, lam_away = self.expected_values(home_team, away_team)
        lam_total = lam_home + lam_away
        lines = lines or []

        over_under = {
            f"over_{line}": round(prob_over_line(lam_total, line, self.max_count), 4)
            for line in lines
        }
        for line in lines:
            over_under[f"under_{line}"] = round(1.0 - over_under[f"over_{line}"], 4)

        return {
            "market": self.name,
            "expected_home": round(lam_home, 3),
            "expected_away": round(lam_away, 3),
            "expected_total": round(lam_total, 3),
            "lines": over_under,
        }

    # --------------------------------------------------- persistencia simple
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "shrinkage": self.shrinkage,
            "league_home_avg": self.league_home_avg,
            "league_away_avg": self.league_away_avg,
            "max_count": self.max_count,
            "teams": {
                t: {"produced": s.produced, "induced": s.induced, "matches": s.matches}
                for t, s in self.teams.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CountMarketModel":
        model = cls(
            name=data.get("name", "count"),
            shrinkage=float(data.get("shrinkage", 5.0)),
            league_home_avg=float(data.get("league_home_avg", 5.0)),
            league_away_avg=float(data.get("league_away_avg", 4.5)),
            max_count=int(data.get("max_count", 40)),
        )
        for t, s in data.get("teams", {}).items():
            model.teams[t] = CountStrength(
                produced=float(s["produced"]),
                induced=float(s["induced"]),
                matches=int(s.get("matches", 0)),
            )
        model.fitted = bool(model.teams)
        return model


# --------------------------- extractores de valor ---------------------------
def _corners_getter(m: object) -> Optional[tuple[int, int]]:
    if getattr(m, "has_corners", False):
        return m.home_corners, m.away_corners
    return None


def _cards_getter(m: object) -> Optional[tuple[int, int]]:
    if getattr(m, "has_cards", False):
        return m.home_cards, m.away_cards
    return None


@dataclass
class CornersCardsModel:
    """Agrupa los modelos dedicados de córners y tarjetas."""

    corners: CountMarketModel = field(
        default_factory=lambda: CountMarketModel(name="corners")
    )
    cards: CountMarketModel = field(
        default_factory=lambda: CountMarketModel(name="cards", shrinkage=6.0)
    )
    corner_lines: list[float] = field(default_factory=lambda: list(DEFAULT_CORNER_LINES))
    card_lines: list[float] = field(default_factory=lambda: list(DEFAULT_CARD_LINES))

    def fit(self, matches: Iterable) -> "CornersCardsModel":
        matches = list(matches)
        trained = []
        try:
            self.corners.fit(matches, _corners_getter)
            trained.append("córners")
        except ValueError as exc:
            logger.warning("No se entrenó el modelo de córners: %s", exc)
        try:
            self.cards.fit(matches, _cards_getter)
            trained.append("tarjetas")
        except ValueError as exc:
            logger.warning("No se entrenó el modelo de tarjetas: %s", exc)
        if not trained:
            raise ValueError(
                "Ningún partido tiene datos de córners ni tarjetas. "
                "Asegúrate de extraer estadísticas detalladas (SofaScore "
                "con --stats o FootyStats con plan que incluya estos campos)."
            )
        return self

    def predict(self, home_team: str, away_team: str) -> dict:
        out: dict = {"home": home_team, "away": away_team}
        if self.corners.fitted:
            out["corners"] = self.corners.predict(home_team, away_team, self.corner_lines)
        if self.cards.fitted:
            out["cards"] = self.cards.predict(home_team, away_team, self.card_lines)
        return out

    def to_dict(self) -> dict:
        return {
            "corners": self.corners.to_dict() if self.corners.fitted else None,
            "cards": self.cards.to_dict() if self.cards.fitted else None,
            "corner_lines": self.corner_lines,
            "card_lines": self.card_lines,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CornersCardsModel":
        model = cls(
            corner_lines=data.get("corner_lines", list(DEFAULT_CORNER_LINES)),
            card_lines=data.get("card_lines", list(DEFAULT_CARD_LINES)),
        )
        if data.get("corners"):
            model.corners = CountMarketModel.from_dict(data["corners"])
        if data.get("cards"):
            model.cards = CountMarketModel.from_dict(data["cards"])
        return model
