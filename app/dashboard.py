"""Dashboard interactivo (Fase 3) con Streamlit.

Lanzamiento (Windows PowerShell o CMD), desde la carpeta del proyecto:

    streamlit run app/dashboard.py

Muestra:
  - Ranking Elo de las selecciones.
  - Predicciones de partidos futuros.
  - Predictor interactivo de un enfrentamiento (local vs visitante).
  - Métricas del último backtest, si existen.

Requiere: streamlit (sección "Dashboard" de requirements.txt) y un modelo
Poisson ya entrenado (python run_train.py --model poisson).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Permite importar el paquete 'src' al ejecutar con streamlit.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import settings  # noqa: E402
from src.data_access import load_matches, split_finished_upcoming  # noqa: E402
from src.models.poisson_model import PoissonModel  # noqa: E402
from src.models.count_model import CornersCardsModel  # noqa: E402

MODELS_DIR = settings.data_dir / "models"

st.set_page_config(page_title="Predicciones Mundial 2026", page_icon="⚽", layout="wide")


@st.cache_data(show_spinner=False)
def _load_poisson() -> PoissonModel | None:
    path = MODELS_DIR / "poisson.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return PoissonModel.from_dict(json.load(fh))


@st.cache_data(show_spinner=False)
def _load_props() -> CornersCardsModel | None:
    path = MODELS_DIR / "props_model.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return CornersCardsModel.from_dict(json.load(fh))


@st.cache_data(show_spinner=False)
def _load_elo_ranking() -> pd.DataFrame | None:
    path = MODELS_DIR / "elo_ranking.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _load_upcoming() -> list[tuple[str, str]]:
    try:
        records = load_matches()
    except FileNotFoundError:
        return []
    _, upcoming = split_finished_upcoming(records)
    return [(m.home_team, m.away_team) for m in upcoming]


def _probs_row(model: PoissonModel, home: str, away: str) -> dict:
    p = model.predict(home, away).summary()
    return {"Local": home, "Visitante": away, **p}


# ============================== INTERFAZ ====================================
st.title("⚽ Bot de Predicciones — Mundial 2026")
st.caption("Modelo Poisson sobre datos de SofaScore + FootyStats")

model = _load_poisson()
if model is None:
    st.warning(
        "No se encontró un modelo entrenado. Ejecuta primero:\n\n"
        "`python run_train.py --model poisson`"
    )
    st.stop()

teams = sorted(model.teams.keys())

tab_pred, tab_h2h, tab_props, tab_elo, tab_eval = st.tabs(
    ["📅 Partidos futuros", "🆚 Enfrentamiento", "🚩 Córners y tarjetas",
     "🏆 Ranking Elo", "🎯 Backtest"]
)

# --- Predicciones de partidos futuros ---
with tab_pred:
    st.subheader("Predicciones de partidos futuros")
    upcoming = _load_upcoming()
    if not upcoming:
        st.info(
            "No hay partidos futuros en la base de datos. Extrae el fixture "
            "del Mundial 2026 o usa la pestaña 'Enfrentamiento'."
        )
    else:
        rows = [_probs_row(model, h, a) for h, a in upcoming]
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Descargar CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="predicciones_futuras.csv",
            mime="text/csv",
        )

# --- Enfrentamiento puntual ---
with tab_h2h:
    st.subheader("Predictor de un enfrentamiento")
    col1, col2 = st.columns(2)
    home = col1.selectbox("Equipo local", teams, index=0)
    away = col2.selectbox(
        "Equipo visitante", teams, index=min(1, len(teams) - 1)
    )

    if home == away:
        st.error("Elige dos equipos distintos.")
    else:
        probs = model.predict(home, away)
        s = probs.summary()
        st.markdown(f"### {home} vs {away}")

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Gana {home}", f"{s['1']:.1%}")
        c2.metric("Empate", f"{s['X']:.1%}")
        c3.metric(f"Gana {away}", f"{s['2']:.1%}")

        c4, c5, c6 = st.columns(3)
        c4.metric("Goles esperados", f"{s['xg_home']:.2f} - {s['xg_away']:.2f}")
        c5.metric("Over 2.5", f"{s['over_2_5']:.1%}")
        c6.metric("Ambos marcan (BTTS)", f"{s['btts_yes']:.1%}")

        st.caption(
            f"Marcador más probable: {probs.most_likely_score[0]}-"
            f"{probs.most_likely_score[1]}"
        )

        st.bar_chart(
            pd.DataFrame(
                {"Probabilidad": [s["1"], s["X"], s["2"]]},
                index=[f"Gana {home}", "Empate", f"Gana {away}"],
            )
        )

# --- Córners y tarjetas ---
with tab_props:
    st.subheader("Predicción de córners y tarjetas")
    props = _load_props()
    if props is None:
        st.info(
            "No hay modelo de córners/tarjetas. Entrénalo con:\n\n"
            "`python run_train.py --model props`\n\n"
            "Requiere haber extraído estadísticas detalladas (córners y "
            "tarjetas) de los partidos."
        )
    else:
        prop_teams = sorted(
            set(props.corners.teams) | set(props.cards.teams)
        ) or teams
        colp1, colp2 = st.columns(2)
        ph = colp1.selectbox("Local", prop_teams, index=0, key="props_home")
        pa = colp2.selectbox(
            "Visitante", prop_teams, index=min(1, len(prop_teams) - 1),
            key="props_away",
        )
        if ph == pa:
            st.error("Elige dos equipos distintos.")
        else:
            pred = props.predict(ph, pa)
            corners = pred.get("corners")
            cards = pred.get("cards")

            if corners:
                st.markdown("#### 🚩 Córners")
                cc1, cc2, cc3 = st.columns(3)
                cc1.metric("Total esperado", f"{corners['expected_total']:.1f}")
                cc2.metric(f"{ph}", f"{corners['expected_home']:.1f}")
                cc3.metric(f"{pa}", f"{corners['expected_away']:.1f}")
                over_rows = [
                    {"Línea": k.replace("over_", "Over "),
                     "Probabilidad": f"{v:.1%}"}
                    for k, v in corners["lines"].items() if k.startswith("over_")
                ]
                st.table(pd.DataFrame(over_rows))

            if cards:
                st.markdown("#### 🟨 Tarjetas")
                dc1, dc2, dc3 = st.columns(3)
                dc1.metric("Total esperado", f"{cards['expected_total']:.1f}")
                dc2.metric(f"{ph}", f"{cards['expected_home']:.1f}")
                dc3.metric(f"{pa}", f"{cards['expected_away']:.1f}")
                over_rows = [
                    {"Línea": k.replace("over_", "Over "),
                     "Probabilidad": f"{v:.1%}"}
                    for k, v in cards["lines"].items() if k.startswith("over_")
                ]
                st.table(pd.DataFrame(over_rows))

            if not corners and not cards:
                st.warning("El modelo no tiene datos de córners ni tarjetas.")

# --- Ranking Elo ---
with tab_elo:
    st.subheader("Ranking Elo de selecciones")
    elo_df = _load_elo_ranking()
    if elo_df is None:
        st.info("Entrena el modelo para generar el ranking Elo.")
    else:
        st.dataframe(elo_df, use_container_width=True, hide_index=True)

# --- Backtest ---
with tab_eval:
    st.subheader("Métricas del último backtest")
    detail_path = settings.processed_dir / "backtest_details.csv"
    if not detail_path.exists():
        st.info(
            "Aún no hay resultados de backtest. Ejecuta:\n\n"
            "`python run_backtest.py`"
        )
    else:
        bt = pd.read_csv(detail_path)
        acc = (bt["pred_1x2"] == bt["actual_1x2"]).mean() if len(bt) else 0.0
        st.metric("Accuracy 1X2 (backtest)", f"{acc:.1%}", help=f"{len(bt)} partidos")
        st.dataframe(bt, use_container_width=True, hide_index=True)
