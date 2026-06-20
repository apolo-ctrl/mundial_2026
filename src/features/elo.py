"""Sistema de rating Elo para equipos de fútbol (Python puro).

El Elo resume la fuerza de cada equipo en un único número que se actualiza
después de cada partido. Es una característica muy predictiva y barata de
calcular. Esta implementación:

- Aplica ventaja de campo para el equipo local.
- Ajusta la magnitud del cambio según la diferencia de goles (goleadas
  mueven más el rating), siguiendo el enfoque del "World Football Elo".
- Procesa los partidos en orden cronológico.

No depende de librerías externas, por lo que es totalmente testeable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

DEFAULT_RATING = 1500.0


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probabilidad esperada (0-1) de que A puntúe frente a B."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def _goal_difference_multiplier(goal_diff: int) -> float:
    """Factor que amplifica el cambio de rating en victorias amplias."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    # 3+ goles: crecimiento decreciente
    return (11.0 + g) / 8.0


@dataclass
class EloRatings:
    """Mantiene y actualiza los ratings Elo de todos los equipos."""

    k_factor: float = 30.0
    home_advantage: float = 65.0
    base_rating: float = DEFAULT_RATING
    ratings: dict[str, float] = field(default_factory=dict)

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.base_rating)

    def win_probabilities(
        self, home_team: str, away_team: str
    ) -> tuple[float, float]:
        """Devuelve (prob_local, prob_visitante) ignorando el empate.

        Útil como característica; el reparto fino entre victoria/empate lo
        hace el modelo Poisson o el clasificador.
        """
        rh = self.get(home_team) + self.home_advantage
        ra = self.get(away_team)
        p_home = expected_score(rh, ra)
        return p_home, 1.0 - p_home

    def update_match(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
    ) -> None:
        """Actualiza los ratings tras un partido finalizado."""
        rh = self.get(home_team)
        ra = self.get(away_team)

        exp_home = expected_score(rh + self.home_advantage, ra)
        exp_away = 1.0 - exp_home

        if home_goals > away_goals:
            score_home, score_away = 1.0, 0.0
        elif home_goals < away_goals:
            score_home, score_away = 0.0, 1.0
        else:
            score_home = score_away = 0.5

        mult = _goal_difference_multiplier(home_goals - away_goals)
        delta = self.k_factor * mult

        self.ratings[home_team] = rh + delta * (score_home - exp_home)
        self.ratings[away_team] = ra + delta * (score_away - exp_away)

    def fit(self, matches: Iterable) -> "EloRatings":
        """Procesa una secuencia de partidos finalizados en orden.

        Cada elemento debe exponer los atributos ``home_team``,
        ``away_team``, ``home_goals`` y ``away_goals`` (p. ej. MatchRecord).
        """
        for m in matches:
            if (
                m.home_team
                and m.away_team
                and m.home_goals is not None
                and m.away_goals is not None
            ):
                self.update_match(
                    m.home_team, m.away_team, m.home_goals, m.away_goals
                )
        return self

    def ranking(self) -> list[tuple[str, float]]:
        """Equipos ordenados de mayor a menor rating."""
        return sorted(self.ratings.items(), key=lambda kv: kv[1], reverse=True)
