"""Orquestador del pipeline completo (Fase 3).

Ejecuta en orden: EXTRAER -> ENTRENAR -> (BACKTEST) -> PREDECIR.
Pensado para automatizarse (Programador de tareas de Windows, cron, etc.).

Ejemplos (Windows PowerShell o CMD):

  # Todo de una vez con el modelo Poisson
  python run_pipeline.py

  # Incluir backtest y usar ambos modelos
  python run_pipeline.py --model both --backtest

  # Saltar la extracción (reusar datos ya descargados)
  python run_pipeline.py --skip-extract

Cada etapa es tolerante a fallos: si una falla, se registra y el pipeline
continúa con las siguientes cuando tiene sentido.
"""
from __future__ import annotations

import argparse
import sys

from src.utils.logging_setup import get_logger

logger = get_logger("run_pipeline")


def _stage(label: str) -> None:
    print(f"\n{'=' * 60}\n  ETAPA: {label}\n{'=' * 60}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Ejecuta el pipeline extraer -> entrenar -> predecir.",
    )
    parser.add_argument("--model", choices=["poisson", "ml", "both"], default="poisson")
    parser.add_argument("--source", choices=["sofascore", "footystats", "both"],
                        default="both")
    parser.add_argument("--skip-extract", action="store_true",
                        help="No re-extraer; usar datos existentes.")
    parser.add_argument("--backtest", action="store_true",
                        help="Ejecutar también el backtesting.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Forzar peticiones nuevas en la extracción.")
    args = parser.parse_args(argv)

    failures: list[str] = []

    # --- 1) EXTRAER ---
    if not args.skip_extract:
        _stage("Extracción de datos")
        try:
            import run_extract

            extract_args = ["--source", args.source]
            if args.no_cache:
                extract_args.append("--no-cache")
            rc = run_extract.main(["extract", *extract_args])
            if rc != 0:
                failures.append("extracción")
        except Exception as exc:  # noqa: BLE001
            logger.error("Fallo en extracción: %s", exc)
            failures.append("extracción")
    else:
        print("\n(Extracción omitida por --skip-extract)")

    # --- 2) ENTRENAR ---
    _stage("Entrenamiento de modelos")
    try:
        import run_train

        rc = run_train.main(["--model", args.model])
        if rc != 0:
            failures.append("entrenamiento")
            # Sin modelo no tiene sentido seguir.
            print("\nNo se pudo entrenar; se detiene el pipeline.")
            _final_report(failures)
            return 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Fallo en entrenamiento: %s", exc)
        failures.append("entrenamiento")
        _final_report(failures)
        return 1

    # --- 3) BACKTEST (opcional) ---
    if args.backtest:
        _stage("Backtesting")
        try:
            import run_backtest

            run_backtest.main([])  # no es crítico si falla
        except Exception as exc:  # noqa: BLE001
            logger.error("Fallo en backtest: %s", exc)
            failures.append("backtest")

    # --- 4) PREDECIR ---
    _stage("Predicción de partidos futuros")
    try:
        import run_predict

        pred_model = "poisson" if args.model in ("poisson", "both") else "ml"
        rc = run_predict.main(["--model", pred_model])
        if rc != 0:
            failures.append("predicción")
    except Exception as exc:  # noqa: BLE001
        logger.error("Fallo en predicción: %s", exc)
        failures.append("predicción")

    return _final_report(failures)


def _final_report(failures: list[str]) -> int:
    print(f"\n{'=' * 60}")
    if failures:
        print(f"  Pipeline finalizado CON AVISOS en: {', '.join(failures)}")
        print("=" * 60)
        return 0 if "entrenamiento" not in failures else 1
    print("  Pipeline finalizado correctamente.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
