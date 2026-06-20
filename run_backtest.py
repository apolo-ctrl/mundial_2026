"""CLI de backtesting (Fase 3).

Mide la precisión histórica del modelo Poisson con validación temporal
(walk-forward), usando los partidos finalizados de la base de datos.

Ejemplos (Windows PowerShell o CMD):

  python run_backtest.py
  python run_backtest.py --min-train 30 --source sofascore

Salida:
  - Resumen de métricas por consola.
  - CSV con el detalle por partido en data/processed/backtest_details.csv
"""
from __future__ import annotations

import argparse
import csv
import sys

from src.config import settings
from src.data_access import load_matches, split_finished_upcoming
from src.evaluation.backtest import (
    walk_forward_backtest,
    walk_forward_count_backtest,
)
from src.utils.logging_setup import get_logger

logger = get_logger("run_backtest")


def _backtest_props(finished, min_train: int) -> None:
    """Backtest de córners y tarjetas sobre sus líneas principales."""
    print("\n=== Backtest córners / tarjetas ===")
    for market, line in (("corners", 9.5), ("cards", 4.5)):
        res = walk_forward_count_backtest(
            finished, market=market, line=line, min_train=min_train
        )
        if res.n_predictions == 0:
            label = "córners" if market == "corners" else "tarjetas"
            print(f"  {label}: sin datos suficientes (¿extrajiste estadísticas?).")
            continue
        s = res.summary()
        label = "Córners " if market == "corners" else "Tarjetas"
        print(f"  {label} (línea {line}): {s['predicciones']} preds | "
              f"acc Over/Under={s['acc_over']:.1%} | "
              f"Brier={s['brier']:.4f} | MAE total={s['mae_total']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_backtest.py",
        description="Backtesting walk-forward del modelo Poisson.",
    )
    parser.add_argument(
        "--min-train", type=int, default=20,
        help="Partidos mínimos para entrenar antes de evaluar (def. 20).",
    )
    parser.add_argument("--source", default=None, help="Filtrar por fuente.")
    parser.add_argument(
        "--props", action="store_true",
        help="Incluir también el backtest de córners y tarjetas.",
    )
    args = parser.parse_args(argv)

    records = load_matches(source=args.source)
    finished, _ = split_finished_upcoming(records)
    print(f"Partidos finalizados disponibles: {len(finished)}")

    result = walk_forward_backtest(finished, min_train=args.min_train)
    if result.n_predictions == 0:
        print(
            "\nNo se pudo evaluar: hacen falta más partidos finalizados que "
            f"--min-train ({args.min_train}). Extrae datos históricos primero."
        )
        return 1

    s = result.summary()
    print("\n=== Resultados del backtest (validación temporal) ===")
    print(f"  Predicciones evaluadas : {s['predicciones']}")
    print(f"  Accuracy 1X2           : {s['acc_1x2']:.1%}")
    print(f"     (línea base local)  : {s['baseline_acc_1x2']:.1%}  "
          f"-> mejora {s['mejora_vs_baseline']:+.1%}")
    print(f"  Accuracy Over/Under 2.5: {s['acc_over_2_5']:.1%}")
    print(f"  Accuracy BTTS          : {s['acc_btts']:.1%}")
    print(f"  Log loss 1X2 (menor=mejor) : {s['logloss_1x2']:.4f}")
    print(f"  Brier Over 2.5 (menor=mejor): {s['brier_over_2_5']:.4f}")
    print(f"  Brier BTTS  (menor=mejor)   : {s['brier_btts']:.4f}")

    # Detalle a CSV
    if result.details:
        settings.ensure_dirs()
        path = settings.processed_dir / "backtest_details.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(result.details[0].keys()))
            writer.writeheader()
            writer.writerows(result.details)
        print(f"\n  Detalle por partido    : {path}")

    if args.props:
        _backtest_props(finished, args.min_train)
    return 0


if __name__ == "__main__":
    sys.exit(main())
