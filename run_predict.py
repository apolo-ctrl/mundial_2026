"""CLI de predicción (Fase 2).

Genera predicciones para los partidos futuros que haya en la base, o para
un enfrentamiento puntual indicado a mano.

Ejemplos (Windows PowerShell o CMD):

  # Predecir todos los partidos futuros con el modelo Poisson
  python run_predict.py --model poisson

  # Predecir un partido concreto
  python run_predict.py --model poisson --home "Argentina" --away "Brazil"

  # Usar el modelo de Machine Learning
  python run_predict.py --model ml

  # Predecir córners y tarjetas (requiere: run_train.py --model props)
  python run_predict.py --market props
  python run_predict.py --market props --home "Argentina" --away "Brazil"

Salida:
  - Tabla por consola.
  - CSV en data/processed/predictions_<modelo|props>.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from src.config import settings
from src.data_access import load_matches, split_finished_upcoming
from src.utils.logging_setup import get_logger

logger = get_logger("run_predict")

MODELS_DIR = settings.data_dir / "models"


# ----------------------------------------------------------------- Poisson
def _predict_poisson(pairs: list[tuple[str, str]]) -> list[dict]:
    from src.models.poisson_model import PoissonModel

    path = MODELS_DIR / "poisson.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Entrena primero: python run_train.py --model poisson"
        )
    with path.open("r", encoding="utf-8") as fh:
        model = PoissonModel.from_dict(json.load(fh))

    rows = []
    for home, away in pairs:
        probs = model.predict(home, away).summary()
        rows.append({"home": home, "away": away, **probs})
    return rows


# --------------------------------------------------------------------- ML
def _predict_ml(pairs: list[tuple[str, str]], finished) -> list[dict]:
    from src.features.build_features import build_prediction_features, compute_state
    from src.models.ml_model import MatchPredictor

    path = MODELS_DIR / "ml_predictor.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Entrena primero: python run_train.py --model ml"
        )
    predictor = MatchPredictor.load(path)
    elo, scored, conceded, corners, cards = compute_state(finished)

    rows = []
    for home, away in pairs:
        feats = build_prediction_features(
            home, away, elo, scored, conceded, corners, cards
        )
        out = predictor.predict(feats)
        p1x2 = out["1x2"]
        rows.append(
            {
                "home": home,
                "away": away,
                "1": round(p1x2.get("1", 0.0), 4),
                "X": round(p1x2.get("X", 0.0), 4),
                "2": round(p1x2.get("2", 0.0), 4),
                "over_2_5": round(out["over_2_5"], 4),
                "under_2_5": round(out["under_2_5"], 4),
                "btts_yes": round(out["btts_yes"], 4),
                "btts_no": round(out["btts_no"], 4),
            }
        )
    return rows


# ----------------------------------------------------- córners / tarjetas
def _predict_props(pairs: list[tuple[str, str]]) -> list[dict]:
    from src.models.count_model import CornersCardsModel

    path = MODELS_DIR / "props_model.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Entrena primero: python run_train.py --model props"
        )
    with path.open("r", encoding="utf-8") as fh:
        model = CornersCardsModel.from_dict(json.load(fh))

    rows = []
    for home, away in pairs:
        pred = model.predict(home, away)
        row: dict = {"home": home, "away": away}
        corners = pred.get("corners")
        if corners:
            row["corners_exp_total"] = corners["expected_total"]
            row["corners_exp_home"] = corners["expected_home"]
            row["corners_exp_away"] = corners["expected_away"]
            row.update({f"corners_{k}": v for k, v in corners["lines"].items()})
        cards = pred.get("cards")
        if cards:
            row["cards_exp_total"] = cards["expected_total"]
            row["cards_exp_home"] = cards["expected_home"]
            row["cards_exp_away"] = cards["expected_away"]
            row.update({f"cards_{k}": v for k, v in cards["lines"].items()})
        rows.append(row)
    return rows


# ------------------------------------------------------------------- salida
def _print_table(rows: list[dict]) -> None:
    if not rows:
        print("No hay predicciones que mostrar.")
        return
    for r in rows:
        print(f"\n{r['home']} vs {r['away']}")
        # Mercados principales (goles / 1X2 / BTTS)
        if "xg_home" in r:
            print(f"  Goles esperados : {r['xg_home']} - {r['xg_away']}")
        if "1" in r:
            print(f"  1X2             : 1={r['1']}  X={r['X']}  2={r['2']}")
            print(f"  Over/Under 2.5  : Over={r['over_2_5']}  Under={r['under_2_5']}")
            print(f"  BTTS            : Si={r['btts_yes']}  No={r['btts_no']}")
        # Córners
        if "corners_exp_total" in r:
            print(f"  Córners esperados: total={r['corners_exp_total']} "
                  f"({r['corners_exp_home']} - {r['corners_exp_away']})")
            overs = {k: v for k, v in r.items()
                     if k.startswith("corners_over_")}
            if overs:
                print("    " + "  ".join(
                    f"O{k.replace('corners_over_', '')}={v}"
                    for k, v in overs.items()))
        # Tarjetas
        if "cards_exp_total" in r:
            print(f"  Tarjetas esperadas: total={r['cards_exp_total']} "
                  f"({r['cards_exp_home']} - {r['cards_exp_away']})")
            overs = {k: v for k, v in r.items() if k.startswith("cards_over_")}
            if overs:
                print("    " + "  ".join(
                    f"O{k.replace('cards_over_', '')}={v}"
                    for k, v in overs.items()))


def _save_csv(rows: list[dict], model: str) -> None:
    if not rows:
        return
    settings.ensure_dirs()
    path = settings.processed_dir / f"predictions_{model}.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPredicciones guardadas en: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_predict.py", description="Genera predicciones de partidos."
    )
    parser.add_argument(
        "--model", choices=["poisson", "ml"], default="poisson",
        help="Modelo a usar para los mercados principales (def. poisson).",
    )
    parser.add_argument(
        "--market", choices=["main", "props"], default="main",
        help="'main' = 1X2/Over-Under/BTTS; 'props' = córners y tarjetas.",
    )
    parser.add_argument("--home", help="Equipo local (predicción puntual).")
    parser.add_argument("--away", help="Equipo visitante (predicción puntual).")
    parser.add_argument("--source", default=None, help="Filtrar por fuente.")
    args = parser.parse_args(argv)

    records = load_matches(source=args.source)
    finished, upcoming = split_finished_upcoming(records)

    if args.home and args.away:
        pairs = [(args.home, args.away)]
    else:
        pairs = [(m.home_team, m.away_team) for m in upcoming]
        if not pairs:
            print(
                "No hay partidos futuros en la base. Indica un partido con "
                "--home y --away, o extrae el fixture del Mundial 2026."
            )
            return 1

    if args.market == "props":
        rows = _predict_props(pairs)
        tag = "props"
    elif args.model == "poisson":
        rows = _predict_poisson(pairs)
        tag = "poisson"
    else:
        rows = _predict_ml(pairs, finished)
        tag = "ml"

    _print_table(rows)
    _save_csv(rows, tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
