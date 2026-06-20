"""CLI de extracción de datos del Mundial 2026.

Uso (Windows PowerShell o CMD):

  # 1) Descubrir IDs necesarios
  python run_extract.py sofascore-find-worldcup
  python run_extract.py footystats-leagues

  # 2) Extraer datos (tras rellenar el .env con los IDs)
  python run_extract.py extract --source sofascore
  python run_extract.py extract --source footystats
  python run_extract.py extract --source both

  # Opciones útiles
  python run_extract.py extract --source both --no-cache
"""
from __future__ import annotations

import argparse
import sys

from src.config import settings
from src.storage import store
from src.utils.logging_setup import get_logger

logger = get_logger("run_extract")


# --------------------------------------------------------------- comandos
def cmd_sofascore_find_worldcup(_: argparse.Namespace) -> int:
    from src.extractors.sofascore import SofaScoreExtractor

    extractor = SofaScoreExtractor()
    seasons = extractor.list_seasons()
    if not seasons:
        print("No se obtuvieron temporadas. ¿ID de torneo correcto?")
        return 1

    print("\nTemporadas del torneo (unique_tournament_id="
          f"{extractor.unique_tournament_id}):\n")
    for s in seasons:
        marker = "  <-- 2026" if "2026" in f"{s.get('year')}{s.get('name')}" else ""
        print(f"  season_id={s.get('id'):<10} {s.get('name')}{marker}")

    sid = extractor.resolve_worldcup_2026_season()
    if sid:
        print(f"\nSugerencia: añade a tu .env  ->  SOFASCORE_SEASON_ID={sid}")
    return 0


def cmd_footystats_leagues(_: argparse.Namespace) -> int:
    from src.extractors.footystats import FootyStatsExtractor

    extractor = FootyStatsExtractor()
    wc = extractor.find_worldcup_seasons()
    if not wc:
        print("No se encontraron competiciones 'World Cup'. Revisa tu API key/plan.")
        return 1

    print("\nCompeticiones 'World Cup' disponibles:\n")
    for league in wc:
        print(
            f"  season_id={league.get('id'):<10} "
            f"{league.get('name')} ({league.get('season')})"
        )
    print("\nSugerencia: copia el season_id del Mundial 2026 a tu .env  ->  "
          "FOOTYSTATS_WORLDCUP_SEASON_ID=...")
    return 0


def _extract_sofascore(no_cache: bool) -> None:
    from src.extractors.sofascore import SofaScoreExtractor
    from src.utils.http import HttpClient

    client = HttpClient(
        base_url="https://api.sofascore.com/api/v1",
        default_headers={"Referer": "https://www.sofascore.com/"},
        use_cache=not no_cache,
    )
    extractor = SofaScoreExtractor(client=client)
    matches = extractor.fetch_matches()
    paths = store.persist_all(matches, extractor.fetch_raw(), "sofascore")
    _print_summary("SofaScore", matches, paths)


def _extract_footystats(no_cache: bool) -> None:
    from src.extractors.footystats import FootyStatsExtractor
    from src.utils.http import HttpClient

    client = HttpClient(
        base_url="https://api.football-data-api.com", use_cache=not no_cache
    )
    extractor = FootyStatsExtractor(client=client)
    matches = extractor.fetch_matches()
    paths = store.persist_all(matches, extractor.fetch_raw(), "footystats")
    _print_summary("FootyStats", matches, paths)


def cmd_extract(args: argparse.Namespace) -> int:
    settings.ensure_dirs()
    source = args.source
    errors = []

    if source in ("sofascore", "both"):
        try:
            _extract_sofascore(args.no_cache)
        except Exception as exc:  # noqa: BLE001
            logger.error("Error extrayendo SofaScore: %s", exc)
            errors.append(("sofascore", exc))

    if source in ("footystats", "both"):
        try:
            _extract_footystats(args.no_cache)
        except Exception as exc:  # noqa: BLE001
            logger.error("Error extrayendo FootyStats: %s", exc)
            errors.append(("footystats", exc))

    if errors:
        print("\nFinalizó con errores:")
        for name, exc in errors:
            print(f"  - {name}: {exc}")
        # 'both' con una fuente OK no se considera fallo total.
        return 0 if (source == "both" and len(errors) < 2) else 1
    return 0


def _print_summary(label: str, matches, paths) -> None:
    finished = sum(1 for m in matches if m.result_1x2 is not None)
    print(f"\n=== {label} ===")
    print(f"  Partidos totales : {len(matches)}")
    print(f"  Con resultado    : {finished}")
    print(f"  Raw JSON         : {paths['raw']}")
    print(f"  CSV              : {paths['csv']}")
    print(f"  SQLite           : {paths['sqlite']}")


# ------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_extract.py",
        description="Extractor de datos del Mundial 2026 (SofaScore + FootyStats).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "sofascore-find-worldcup",
        help="Lista las temporadas de SofaScore para localizar el Mundial 2026.",
    ).set_defaults(func=cmd_sofascore_find_worldcup)

    sub.add_parser(
        "footystats-leagues",
        help="Lista competiciones 'World Cup' de FootyStats con su season_id.",
    ).set_defaults(func=cmd_footystats_leagues)

    p_extract = sub.add_parser("extract", help="Descarga y guarda los partidos.")
    p_extract.add_argument(
        "--source",
        choices=["sofascore", "footystats", "both"],
        default="both",
        help="Fuente de datos a extraer (por defecto: both).",
    )
    p_extract.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignora la caché en disco y fuerza peticiones nuevas.",
    )
    p_extract.set_defaults(func=cmd_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
