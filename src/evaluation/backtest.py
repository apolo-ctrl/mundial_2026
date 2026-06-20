"""Backtesting walk-forward del modelo Poisson (Python puro).

Mide cómo de bien habría predicho el modelo el pasado, evitando fuga de
datos: para cada partido se entrena SOLO con los partidos anteriores y se
predice el siguiente ("walk-forward" / validación temporal).

Métricas calculadas:
  - Accuracy (acierto del resultado más probable) para 1X2, Over/Under y BTTS.
  - Log loss (cuanto más bajo, mejor) para 1X2: penaliza la sobreconfianza.
  - Brier score (cuanto más bajo, mejor) para los mercados binarios.
  - Comparación con una línea base (predecir siempre victoria local).

Solo usa ``math`` de la stdlib, por lo que es testeable sin librerías de ML.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from src.models.poisson_model import PoissonModel
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_EPS = 1e-12


def _clip(p: float) -> float:
    return min(max(p, _EPS), 1.0 - _EPS)


@dataclass
class BacktestResult:
    n_predictions: int = 0

    # aciertos
    correct_1x2: int = 0
    correct_over: int = 0
    correct_btts: int = 0

    # acumuladores de pérdidas
    logloss_1x2_sum: float = 0.0
    brier_over_sum: float = 0.0
    brier_btts_sum: float = 0.0

    # línea base (predecir siempre "1" / local)
    baseline_correct_1x2: int = 0

    details: list[dict] = field(default_factory=list)

    # ----------------------------------------------------------- propiedades
    @property
    def accuracy_1x2(self) -> float:
        return self.correct_1x2 / self.n_predictions if self.n_predictions else 0.0

    @property
    def accuracy_over(self) -> float:
        return self.correct_over / self.n_predictions if self.n_predictions else 0.0

    @property
    def accuracy_btts(self) -> float:
        return self.correct_btts / self.n_predictions if self.n_predictions else 0.0

    @property
    def log_loss_1x2(self) -> float:
        return self.logloss_1x2_sum / self.n_predictions if self.n_predictions else 0.0

    @property
    def brier_over(self) -> float:
        return self.brier_over_sum / self.n_predictions if self.n_predictions else 0.0

    @property
    def brier_btts(self) -> float:
        return self.brier_btts_sum / self.n_predictions if self.n_predictions else 0.0

    @property
    def baseline_accuracy_1x2(self) -> float:
        return (
            self.baseline_correct_1x2 / self.n_predictions
            if self.n_predictions
            else 0.0
        )

    def summary(self) -> dict[str, float]:
        return {
            "predicciones": self.n_predictions,
            "acc_1x2": round(self.accuracy_1x2, 4),
            "acc_over_2_5": round(self.accuracy_over, 4),
            "acc_btts": round(self.accuracy_btts, 4),
            "logloss_1x2": round(self.log_loss_1x2, 4),
            "brier_over_2_5": round(self.brier_over, 4),
            "brier_btts": round(self.brier_btts, 4),
            "baseline_acc_1x2": round(self.baseline_accuracy_1x2, 4),
            "mejora_vs_baseline": round(
                self.accuracy_1x2 - self.baseline_accuracy_1x2, 4
            ),
        }


def walk_forward_backtest(
    finished: list,
    *,
    min_train: int = 20,
) -> BacktestResult:
    """Ejecuta la validación temporal sobre partidos finalizados ordenados.

    ``finished`` debe estar en orden cronológico y cada elemento debe exponer
    home_team, away_team, home_goals, away_goals (p. ej. MatchRecord).
    ``min_train`` es el nº mínimo de partidos previos antes de empezar a evaluar.
    """
    rows = [
        m
        for m in finished
        if m.home_team and m.away_team
        and m.home_goals is not None and m.away_goals is not None
    ]
    result = BacktestResult()

    if len(rows) <= min_train:
        logger.warning(
            "Datos insuficientes para backtest: %d partidos (mínimo %d+1).",
            len(rows), min_train,
        )
        return result

    for i in range(min_train, len(rows)):
        train = rows[:i]
        match = rows[i]
        try:
            model = PoissonModel().fit(train)
        except ValueError:
            continue

        # Si algún equipo no aparece en el entrenamiento, el modelo usa la
        # media (fuerza neutra); igualmente se evalúa.
        probs = model.predict(match.home_team, match.away_team)

        # --- resultado real ---
        hg, ag = match.home_goals, match.away_goals
        actual_1x2 = "1" if hg > ag else "2" if hg < ag else "X"
        actual_over = (hg + ag) > 2
        actual_btts = hg > 0 and ag > 0

        # --- 1X2 ---
        p_map = {"1": probs.prob_home, "X": probs.prob_draw, "2": probs.prob_away}
        pred_1x2 = max(p_map, key=p_map.get)
        if pred_1x2 == actual_1x2:
            result.correct_1x2 += 1
        result.logloss_1x2_sum += -math.log(_clip(p_map[actual_1x2]))

        # baseline: siempre local
        if actual_1x2 == "1":
            result.baseline_correct_1x2 += 1

        # --- Over/Under 2.5 ---
        pred_over = probs.prob_over_2_5 >= 0.5
        if pred_over == actual_over:
            result.correct_over += 1
        result.brier_over_sum += (probs.prob_over_2_5 - (1.0 if actual_over else 0.0)) ** 2

        # --- BTTS ---
        pred_btts = probs.prob_btts_yes >= 0.5
        if pred_btts == actual_btts:
            result.correct_btts += 1
        result.brier_btts_sum += (probs.prob_btts_yes - (1.0 if actual_btts else 0.0)) ** 2

        result.n_predictions += 1
        result.details.append(
            {
                "home": match.home_team,
                "away": match.away_team,
                "pred_1x2": pred_1x2,
                "actual_1x2": actual_1x2,
                "p_1": round(probs.prob_home, 3),
                "p_X": round(probs.prob_draw, 3),
                "p_2": round(probs.prob_away, 3),
            }
        )

    logger.info(
        "Backtest: %d predicciones, acc 1X2=%.3f (baseline %.3f).",
        result.n_predictions, result.accuracy_1x2, result.baseline_accuracy_1x2,
    )
    return result


@dataclass
class CountBacktestResult:
    """Resultado del backtest de un mercado de conteo (córners/tarjetas)."""

    market: str = "count"
    line: float = 0.0
    n_predictions: int = 0
    correct_over: int = 0
    brier_sum: float = 0.0
    mae_sum: float = 0.0  # error absoluto del total esperado vs real

    @property
    def accuracy(self) -> float:
        return self.correct_over / self.n_predictions if self.n_predictions else 0.0

    @property
    def brier(self) -> float:
        return self.brier_sum / self.n_predictions if self.n_predictions else 0.0

    @property
    def mae(self) -> float:
        return self.mae_sum / self.n_predictions if self.n_predictions else 0.0

    def summary(self) -> dict:
        return {
            "market": self.market,
            "line": self.line,
            "predicciones": self.n_predictions,
            "acc_over": round(self.accuracy, 4),
            "brier": round(self.brier, 4),
            "mae_total": round(self.mae, 3),
        }


def walk_forward_count_backtest(
    finished: list,
    *,
    market: str = "corners",
    line: float = 9.5,
    min_train: int = 20,
) -> CountBacktestResult:
    """Validación temporal de córners o tarjetas sobre una línea Over/Under.

    Para cada partido entrena con los anteriores y evalúa la predicción de
    ``total > line`` frente al resultado real, además del error absoluto del
    total esperado. ``market`` debe ser "corners" o "cards".
    """
    from src.models.count_model import (
        CountMarketModel,
        _cards_getter,
        _corners_getter,
        prob_over_line,
    )

    getter = _corners_getter if market == "corners" else _cards_getter
    actual_total = (
        (lambda m: m.total_corners)
        if market == "corners"
        else (lambda m: m.total_cards)
    )

    rows = [m for m in finished if getter(m) is not None]
    result = CountBacktestResult(market=market, line=line)

    if len(rows) <= min_train:
        logger.warning(
            "Datos insuficientes para backtest de %s: %d partidos.",
            market, len(rows),
        )
        return result

    for i in range(min_train, len(rows)):
        train, match = rows[:i], rows[i]
        try:
            model = CountMarketModel(name=market).fit(train, getter)
        except ValueError:
            continue

        lam_home, lam_away = model.expected_values(match.home_team, match.away_team)
        lam_total = lam_home + lam_away
        p_over = prob_over_line(lam_total, line, model.max_count)

        total = actual_total(match)
        actual_over = total > line

        if (p_over >= 0.5) == actual_over:
            result.correct_over += 1
        result.brier_sum += (p_over - (1.0 if actual_over else 0.0)) ** 2
        result.mae_sum += abs(lam_total - total)
        result.n_predictions += 1

    logger.info(
        "Backtest %s (línea %.1f): %d preds, acc=%.3f, MAE=%.2f.",
        market, line, result.n_predictions, result.accuracy, result.mae,
    )
    return result
