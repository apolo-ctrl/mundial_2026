"""Modelo de predicción Poisson (Python puro, sin dependencias).

Es el enfoque clásico para predecir resultados de fútbol:

1. Se estima, a partir del historial, la fuerza de **ataque** y **defensa**
   de cada equipo en relación con la media de la liga/torneo.
2. Con esas fuerzas se calculan los goles esperados (lambda) de local y
   visitante para un partido concreto.
3. Asumiendo que los goles siguen una distribución de Poisson, se construye
   una matriz de probabilidades de cada marcador exacto.
4. De esa matriz se derivan los mercados: 1X2, Over/Under 2.5 y BTTS.

Usa solo ``math`` de la librería estándar, así que es totalmente testeable
y funciona aunque no haya numpy/scipy instalados.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


def poisson_pmf(k: int, lam: float) -> float:
    """Probabilidad de observar exactamente ``k`` eventos dado promedio ``lam``."""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


@dataclass
class MarketProbabilities:
    """Probabilidades resultantes para un partido."""

    expected_home_goals: float
    expected_away_goals: float
    prob_home: float          # 1
    prob_draw: float          # X
    prob_away: float          # 2
    prob_over_2_5: float
    prob_under_2_5: float
    prob_btts_yes: float
    prob_btts_no: float
    most_likely_score: tuple[int, int]

    def summary(self) -> dict[str, float]:
        return {
            "xg_home": round(self.expected_home_goals, 3),
            "xg_away": round(self.expected_away_goals, 3),
            "1": round(self.prob_home, 4),
            "X": round(self.prob_draw, 4),
            "2": round(self.prob_away, 4),
            "over_2_5": round(self.prob_over_2_5, 4),
            "under_2_5": round(self.prob_under_2_5, 4),
            "btts_yes": round(self.prob_btts_yes, 4),
            "btts_no": round(self.prob_btts_no, 4),
        }


@dataclass
class TeamStrength:
    attack: float = 1.0    # >1 marca más que la media
    defense: float = 1.0   # >1 encaja más que la media (peor defensa)
    matches: int = 0


@dataclass
class PoissonModel:
    """Modelo de fuerzas ataque/defensa con suavizado por la media global."""

    max_goals: int = 10                # tamaño de la matriz de marcadores
    shrinkage: float = 4.0             # regularización hacia la media (en partidos)
    league_home_avg: float = 1.4
    league_away_avg: float = 1.1
    teams: dict[str, TeamStrength] = field(default_factory=dict)
    fitted: bool = False

    # --------------------------------------------------------------- ajuste
    def fit(self, matches: Iterable) -> "PoissonModel":
        """Estima las fuerzas a partir de partidos finalizados.

        ``matches`` debe contener objetos con ``home_team``, ``away_team``,
        ``home_goals`` y ``away_goals`` (p. ej. MatchRecord).
        """
        rows = [
            m
            for m in matches
            if m.home_team
            and m.away_team
            and m.home_goals is not None
            and m.away_goals is not None
        ]
        if not rows:
            raise ValueError(
                "No hay partidos finalizados para entrenar el modelo Poisson."
            )

        total_home = sum(m.home_goals for m in rows)
        total_away = sum(m.away_goals for m in rows)
        n = len(rows)
        self.league_home_avg = max(total_home / n, 0.05)
        self.league_away_avg = max(total_away / n, 0.05)

        # Acumula goles marcados/encajados por equipo (local y visitante).
        scored: dict[str, float] = {}
        conceded: dict[str, float] = {}
        played: dict[str, int] = {}

        for m in rows:
            for team, gf, ga in (
                (m.home_team, m.home_goals, m.away_goals),
                (m.away_team, m.away_goals, m.home_goals),
            ):
                scored[team] = scored.get(team, 0.0) + gf
                conceded[team] = conceded.get(team, 0.0) + ga
                played[team] = played.get(team, 0) + 1

        league_goal_avg = (self.league_home_avg + self.league_away_avg) / 2.0

        # Fuerzas relativas con suavizado bayesiano simple hacia 1.0.
        for team, games in played.items():
            avg_scored = scored[team] / games
            avg_conceded = conceded[team] / games
            w = games / (games + self.shrinkage)  # peso de los datos del equipo
            attack = w * (avg_scored / league_goal_avg) + (1 - w) * 1.0
            defense = w * (avg_conceded / league_goal_avg) + (1 - w) * 1.0
            self.teams[team] = TeamStrength(
                attack=max(attack, 0.2),
                defense=max(defense, 0.2),
                matches=games,
            )

        self.fitted = True
        logger.info(
            "PoissonModel entrenado: %d equipos, %d partidos "
            "(media local=%.2f, visitante=%.2f).",
            len(self.teams), n, self.league_home_avg, self.league_away_avg,
        )
        return self

    # ------------------------------------------------------------ predicción
    def _strength(self, team: str) -> TeamStrength:
        return self.teams.get(team, TeamStrength())

    def expected_goals(
        self, home_team: str, away_team: str
    ) -> tuple[float, float]:
        h = self._strength(home_team)
        a = self._strength(away_team)
        lam_home = h.attack * a.defense * self.league_home_avg
        lam_away = a.attack * h.defense * self.league_away_avg
        return max(lam_home, 0.01), max(lam_away, 0.01)

    def predict(self, home_team: str, away_team: str) -> MarketProbabilities:
        if not self.fitted:
            raise RuntimeError("El modelo no está entrenado. Llama a fit() antes.")

        lam_home, lam_away = self.expected_goals(home_team, away_team)

        # Probabilidades marginales por número de goles.
        home_probs = [poisson_pmf(i, lam_home) for i in range(self.max_goals + 1)]
        away_probs = [poisson_pmf(j, lam_away) for j in range(self.max_goals + 1)]

        p_home = p_draw = p_away = 0.0
        p_over = p_btts = 0.0
        best_score = (0, 0)
        best_p = -1.0

        for i, ph in enumerate(home_probs):
            for j, pa in enumerate(away_probs):
                p = ph * pa
                if p > best_p:
                    best_p, best_score = p, (i, j)
                if i > j:
                    p_home += p
                elif i == j:
                    p_draw += p
                else:
                    p_away += p
                if i + j > 2:        # Over 2.5 = 3 o más goles
                    p_over += p
                if i > 0 and j > 0:  # ambos marcan
                    p_btts += p

        return MarketProbabilities(
            expected_home_goals=lam_home,
            expected_away_goals=lam_away,
            prob_home=p_home,
            prob_draw=p_draw,
            prob_away=p_away,
            prob_over_2_5=p_over,
            prob_under_2_5=1.0 - p_over,
            prob_btts_yes=p_btts,
            prob_btts_no=1.0 - p_btts,
            most_likely_score=best_score,
        )

    # --------------------------------------------------- persistencia simple
    def to_dict(self) -> dict:
        return {
            "max_goals": self.max_goals,
            "shrinkage": self.shrinkage,
            "league_home_avg": self.league_home_avg,
            "league_away_avg": self.league_away_avg,
            "teams": {
                name: {"attack": s.attack, "defense": s.defense, "matches": s.matches}
                for name, s in self.teams.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PoissonModel":
        model = cls(
            max_goals=int(data.get("max_goals", 10)),
            shrinkage=float(data.get("shrinkage", 4.0)),
            league_home_avg=float(data.get("league_home_avg", 1.4)),
            league_away_avg=float(data.get("league_away_avg", 1.1)),
        )
        for name, s in data.get("teams", {}).items():
            model.teams[name] = TeamStrength(
                attack=float(s["attack"]),
                defense=float(s["defense"]),
                matches=int(s.get("matches", 0)),
            )
        model.fitted = bool(model.teams)
        return model
