"""Ingeniería de características para los clasificadores (XGBoost/sklearn).

Convierte la lista de ``MatchRecord`` en una tabla de características
numéricas, calculadas SOLO con información disponible ANTES de cada
partido (para evitar fuga de datos / data leakage):

- Forma reciente: media móvil de goles marcados y encajados (últimos N).
- Rating Elo previo de cada equipo y su diferencia.
- Probabilidades Elo de victoria local/visitante.
- Estadísticas auxiliares (córners, tarjetas) en media móvil.

Requiere pandas. Si se usa el camino Poisson puro no es necesario.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Optional

import pandas as pd

from src.data_access import MatchRecord
from src.features.elo import EloRatings
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _rolling_mean(values: deque) -> Optional[float]:
    return sum(values) / len(values) if values else None


def build_feature_table(
    finished: list[MatchRecord],
    *,
    form_window: int = 5,
) -> pd.DataFrame:
    """Construye la tabla de características + objetivos para entrenamiento.

    Procesa los partidos en orden cronológico, calculando las features con
    el estado ACUMULADO hasta el momento previo a cada partido y, después,
    actualizando dicho estado con el resultado real.
    """
    elo = EloRatings()
    scored_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    conceded_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    corners_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    cards_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))

    rows: list[dict] = []

    for m in finished:
        home, away = m.home_team, m.away_team
        if not home or not away:
            continue

        elo_home = elo.get(home)
        elo_away = elo.get(away)
        p_home, p_away = elo.win_probabilities(home, away)

        row = {
            "home_team": home,
            "away_team": away,
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_diff": elo_home - elo_away,
            "elo_prob_home": p_home,
            "elo_prob_away": p_away,
            "home_form_scored": _rolling_mean(scored_hist[home]),
            "home_form_conceded": _rolling_mean(conceded_hist[home]),
            "away_form_scored": _rolling_mean(scored_hist[away]),
            "away_form_conceded": _rolling_mean(conceded_hist[away]),
            "home_form_corners": _rolling_mean(corners_hist[home]),
            "away_form_corners": _rolling_mean(corners_hist[away]),
            "home_form_cards": _rolling_mean(cards_hist[home]),
            "away_form_cards": _rolling_mean(cards_hist[away]),
            # --- objetivos ---
            "target_1x2": (
                "1" if m.home_goals > m.away_goals
                else "2" if m.home_goals < m.away_goals
                else "X"
            ),
            "target_over_2_5": int((m.total_goals or 0) > 2),
            "target_btts": int(m.home_goals > 0 and m.away_goals > 0),
            "total_goals": m.total_goals,
        }
        rows.append(row)

        # Actualiza el estado con el resultado real (después de registrar la fila).
        scored_hist[home].append(m.home_goals)
        conceded_hist[home].append(m.away_goals)
        scored_hist[away].append(m.away_goals)
        conceded_hist[away].append(m.home_goals)
        if m.home_corners is not None:
            corners_hist[home].append(m.home_corners)
        if m.away_corners is not None:
            corners_hist[away].append(m.away_corners)
        if m.home_yellow is not None:
            cards_hist[home].append(m.home_yellow)
        if m.away_yellow is not None:
            cards_hist[away].append(m.away_yellow)

        elo.update_match(home, away, m.home_goals, m.away_goals)

    df = pd.DataFrame(rows)
    logger.info("Tabla de características: %d filas, %d columnas.", *df.shape)
    return df, elo


FEATURE_COLUMNS = [
    "elo_home",
    "elo_away",
    "elo_diff",
    "elo_prob_home",
    "elo_prob_away",
    "home_form_scored",
    "home_form_conceded",
    "away_form_scored",
    "away_form_conceded",
    "home_form_corners",
    "away_form_corners",
    "home_form_cards",
    "away_form_cards",
]


def compute_state(
    finished: list[MatchRecord],
    *,
    form_window: int = 5,
) -> tuple[EloRatings, dict, dict, dict, dict]:
    """Reproduce el historial y devuelve el estado FINAL para predecir.

    Devuelve (elo, scored_hist, conceded_hist, corners_hist, cards_hist)
    tras procesar todos los partidos finalizados en orden cronológico.
    Se usa para generar las características de partidos futuros.
    """
    elo = EloRatings()
    scored_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    conceded_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    corners_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))
    cards_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=form_window))

    for m in finished:
        if not (m.home_team and m.away_team):
            continue
        scored_hist[m.home_team].append(m.home_goals)
        conceded_hist[m.home_team].append(m.away_goals)
        scored_hist[m.away_team].append(m.away_goals)
        conceded_hist[m.away_team].append(m.home_goals)
        if m.home_corners is not None:
            corners_hist[m.home_team].append(m.home_corners)
        if m.away_corners is not None:
            corners_hist[m.away_team].append(m.away_corners)
        if m.home_yellow is not None:
            cards_hist[m.home_team].append(m.home_yellow)
        if m.away_yellow is not None:
            cards_hist[m.away_team].append(m.away_yellow)
        elo.update_match(m.home_team, m.away_team, m.home_goals, m.away_goals)

    return elo, scored_hist, conceded_hist, corners_hist, cards_hist


def build_prediction_features(
    home_team: str,
    away_team: str,
    elo: EloRatings,
    scored_hist: dict,
    conceded_hist: dict,
    corners_hist: dict,
    cards_hist: dict,
) -> dict:
    """Genera el vector de características para un partido futuro."""
    elo_home = elo.get(home_team)
    elo_away = elo.get(away_team)
    p_home, p_away = elo.win_probabilities(home_team, away_team)
    return {
        "elo_home": elo_home,
        "elo_away": elo_away,
        "elo_diff": elo_home - elo_away,
        "elo_prob_home": p_home,
        "elo_prob_away": p_away,
        "home_form_scored": _rolling_mean(scored_hist.get(home_team, deque())),
        "home_form_conceded": _rolling_mean(conceded_hist.get(home_team, deque())),
        "away_form_scored": _rolling_mean(scored_hist.get(away_team, deque())),
        "away_form_conceded": _rolling_mean(conceded_hist.get(away_team, deque())),
        "home_form_corners": _rolling_mean(corners_hist.get(home_team, deque())),
        "away_form_corners": _rolling_mean(corners_hist.get(away_team, deque())),
        "home_form_cards": _rolling_mean(cards_hist.get(home_team, deque())),
        "away_form_cards": _rolling_mean(cards_hist.get(away_team, deque())),
    }
