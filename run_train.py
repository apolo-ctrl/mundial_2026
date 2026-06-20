"""CLI de entrenamiento de modelos (Fase 2).

Usa los datos extraídos (Fase 1) en data/processed/worldcup2026.sqlite.

Ejemplos (Windows PowerShell o CMD):

  # Modelo Poisson (Python puro, no necesita librerías de ML)
  python run_train.py --model poisson

  # Modelo de Machine Learning (XGBoost/sklearn; requiere instalar extras)
  python run_train.py --model ml

  # Modelos de córners y tarjetas (Python puro)
  python run_train.py --model props

  # Todos los modelos
  python run_train.py --model all

Artefactos generados en data/models/:
  - poisson.json     (fuerzas de cada equipo para goles)
  - elo_ranking.csv  (ranking Elo actual)
  - ml_predictor.pkl (clasificadores entrenados)
  - props_model.json (modelos de córners y tarjetas)
"""
from __future__ import annotations

import argparse
import json
import sys

from src.config import settings
from src.data_access import load_matches, split_finished_upcoming
from src.utils.logging_setup import get_logger

logger = get_logger("run_train")

MODELS_DIR = settings.data_dir / "models"


def _train_poisson(finished) -> None:
    from src.features.elo import EloRatings
    from src.models.poisson_model import PoissonModel

    model = PoissonModel().fit(finished)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    poisson_path = MODELS_DIR / "poisson.json"
    with poisson_path.open("w", encoding="utf-8") as fh:
        json.dump(model.to_dict(), fh, ensure_ascii=False, indent=2)
    logger.info("Modelo Poisson guardado en %s", poisson_path)

    # Ranking Elo como artefacto informativo (CSV simple, sin pandas).
    elo = EloRatings().fit(finished)
    elo_path = MODELS_DIR / "elo_ranking.csv"
    with elo_path.open("w", encoding="utf-8") as fh:
        fh.write("rank,team,elo\n")
        for i, (team, rating) in enumerate(elo.ranking(), start=1):
            fh.write(f"{i},{team},{rating:.1f}\n")
    logger.info("Ranking Elo guardado en %s", elo_path)

    print(f"\n=== Modelo Poisson ===")
    print(f"  Equipos modelados : {len(model.teams)}")
    print(f"  Media goles local : {model.league_home_avg:.2f}")
    print(f"  Media goles visit.: {model.league_away_avg:.2f}")
    print(f"  Artefacto         : {poisson_path}")
    print(f"  Ranking Elo       : {elo_path}")
    top = elo.ranking()[:5]
    if top:
        print("  Top 5 Elo         : "
              + ", ".join(f"{t} ({r:.0f})" for t, r in top))


def _train_ml(finished) -> None:
    from src.features.build_features import build_feature_table
    from src.models.ml_model import MatchPredictor

    df, _ = build_feature_table(finished)
    predictor = MatchPredictor().fit(df)
    path = MODELS_DIR / "ml_predictor.pkl"
    predictor.save(path)

    print(f"\n=== Modelos ML ===")
    print(f"  Muestras entrenamiento: {len(df)}")
    print(f"  Artefacto             : {path}")


def _train_props(finished) -> None:
    """Entrena los modelos dedicados de córners y tarjetas."""
    from src.models.count_model import CornersCardsModel

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        model = CornersCardsModel().fit(finished)
    except ValueError as exc:
        print(f"\n=== Córners / Tarjetas ===\n  No se pudo entrenar: {exc}")
        return

    path = MODELS_DIR / "props_model.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(model.to_dict(), fh, ensure_ascii=False, indent=2)
    logger.info("Modelo de córners/tarjetas guardado en %s", path)

    print(f"\n=== Córners / Tarjetas ===")
    if model.corners.fitted:
        print(f"  Córners  : {len(model.corners.teams)} equipos | "
              f"media local={model.corners.league_home_avg:.2f}, "
              f"visit.={model.corners.league_away_avg:.2f}")
    else:
        print("  Córners  : sin datos suficientes.")
    if model.cards.fitted:
        print(f"  Tarjetas : {len(model.cards.teams)} equipos | "
              f"media local={model.cards.league_home_avg:.2f}, "
              f"visit.={model.cards.league_away_avg:.2f}")
    else:
        print("  Tarjetas : sin datos suficientes.")
    print(f"  Artefacto: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_train.py", description="Entrena los modelos predictivos."
    )
    parser.add_argument(
        "--model",
        choices=["poisson", "ml", "props", "both", "all"],
        default="poisson",
        help="Modelo a entrenar. 'props' = córners/tarjetas. "
             "'all' = todos. (por defecto: poisson, sin dependencias de ML).",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Filtrar por fuente (sofascore/footystats). Por defecto: todas.",
    )
    args = parser.parse_args(argv)

    records = load_matches(source=args.source)
    finished, upcoming = split_finished_upcoming(records)
    print(f"Partidos finalizados: {len(finished)} | futuros: {len(upcoming)}")

    if len(finished) < 5:
        print(
            "\nADVERTENCIA: hay muy pocos partidos finalizados para entrenar "
            "un modelo fiable. El Mundial 2026 aún no se ha jugado; entrena "
            "con datos históricos (otras ediciones/competiciones) o espera a "
            "que haya resultados."
        )

    if not finished:
        print("No hay partidos finalizados. Nada que entrenar.")
        return 1

    if args.model in ("poisson", "both", "all"):
        _train_poisson(finished)
    if args.model in ("ml", "both", "all"):
        _train_ml(finished)
    if args.model in ("props", "all"):
        _train_props(finished)
    return 0


if __name__ == "__main__":
    sys.exit(main())
