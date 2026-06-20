# Bot de Predicciones - Mundial 2026

Capa de **extracción de datos** para un bot de predicciones del Mundial 2026,
con dos fuentes desde el inicio:

- **SofaScore** (API no oficial / wrapper comunitario, sin clave).
- **FootyStats** (API oficial de pago, requiere clave).

Los datos se normalizan a un modelo común pensado para alimentar varias
predicciones a la vez: **1X2**, **Over/Under 2.5**, **BTTS**, **córners** y
**tarjetas**. El modelado con Machine Learning (Poisson / XGBoost) es la
**siguiente fase**; esta entrega deja los datos listos y estructurados.

> Estado actual: **Fase 1 - Extracción de datos**. Esta es la base sobre la
> que se construirá la ingeniería de características y el modelo predictivo.

---

## Requisitos

- **Windows 10/11** (también funciona en macOS/Linux).
- **Python 3.10 o superior**. Comprueba tu versión:

  ```powershell
  python --version
  ```

  Si no lo tienes, instálalo desde [python.org](https://www.python.org/downloads/)
  marcando la casilla **"Add Python to PATH"** durante la instalación.

---

## Instalación (Windows / PowerShell)

```powershell
# 1) Entra en la carpeta del proyecto
cd worldcup2026-bot

# 2) Crea y activa un entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#   (si PowerShell bloquea el script, ejecútalo una vez:)
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 3) Instala las dependencias
pip install -r requirements.txt

# 4) Crea tu archivo de configuración
copy .env.example .env
```

Si usas **CMD** en vez de PowerShell, el paso de activación es:

```cmd
.venv\Scripts\activate.bat
```

---

## Configuración (`.env`)

Abre el archivo `.env` y rellena:

| Variable | Necesaria para | Cómo obtenerla |
|---|---|---|
| `FOOTYSTATS_API_KEY` | FootyStats | Plan de pago en [footystats.org/api](https://footystats.org/api/) |
| `FOOTYSTATS_WORLDCUP_SEASON_ID` | FootyStats | Comando `footystats-leagues` (ver abajo) |
| `SOFASCORE_UNIQUE_TOURNAMENT_ID` | SofaScore | Ya viene `16` (FIFA World Cup) |
| `SOFASCORE_SEASON_ID` | SofaScore | Comando `sofascore-find-worldcup` (ver abajo) |

SofaScore **no** necesita clave. FootyStats **sí**.

---

## Uso

### Paso 1 — Descubrir los IDs del Mundial 2026

```powershell
# Lista las temporadas de SofaScore y sugiere el SOFASCORE_SEASON_ID
python run_extract.py sofascore-find-worldcup

# Lista las competiciones "World Cup" de FootyStats con su season_id
python run_extract.py footystats-leagues
```

Copia los IDs que devuelven a tu archivo `.env`.

### Paso 2 — Extraer los datos

```powershell
# Ambas fuentes (recomendado)
python run_extract.py extract --source both

# Solo una fuente
python run_extract.py extract --source sofascore
python run_extract.py extract --source footystats

# Forzar peticiones nuevas (ignorar caché)
python run_extract.py extract --source both --no-cache
```

### Resultado

Tras la extracción tendrás:

```
data/
├── raw/                          # respaldo JSON íntegro de cada fuente
│   ├── sofascore_<timestamp>.json
│   └── footystats_<timestamp>.json
└── processed/
    ├── matches_sofascore.csv     # partidos normalizados (CSV)
    ├── matches_footystats.csv
    └── worldcup2026.sqlite        # base de datos consultable (tabla "matches")
```

La tabla `matches` ya incluye las **variables objetivo** calculadas para los
partidos con resultado: `result_1x2`, `total_goals`, `over_2_5`, `btts`,
además de estadísticas (`stat_home_corners`, `stat_away_yellow_cards`, etc.).

---

## Estructura del proyecto

```
worldcup2026-bot/
├── run_extract.py            # CLI de extracción (Fase 1)
├── run_train.py              # CLI de entrenamiento de modelos (Fase 2)
├── run_predict.py            # CLI de predicción (Fase 2)
├── run_backtest.py           # CLI de backtesting (Fase 3)
├── run_pipeline.py           # orquestador del pipeline completo (Fase 3)
├── requirements.txt
├── .env.example              # plantilla de configuración
├── app/
│   └── dashboard.py          # dashboard Streamlit (Fase 3)
├── src/
│   ├── config.py             # carga de .env y rutas
│   ├── models.py             # modelo normalizado (Team, Match, MatchStats)
│   ├── data_access.py        # lectura de SQLite (stdlib) -> MatchRecord
│   ├── extractors/
│   │   ├── base.py           # interfaz común
│   │   ├── sofascore.py      # cliente API no oficial de SofaScore
│   │   └── footystats.py     # cliente API oficial de FootyStats
│   ├── features/
│   │   ├── elo.py            # rating Elo (Python puro)
│   │   └── build_features.py # features con pandas para el modelo ML
│   ├── models/
│   │   ├── poisson_model.py  # modelo Poisson de goles (Python puro)
│   │   ├── count_model.py    # modelos de córners y tarjetas (Python puro)
│   │   └── ml_model.py       # clasificadores XGBoost/sklearn
│   ├── evaluation/
│   │   └── backtest.py       # validación temporal (Python puro)
│   ├── storage/
│   │   └── store.py          # guardado raw JSON + CSV + SQLite
│   └── utils/
│       ├── http.py           # HTTP con reintentos, caché y rate limiting
│       └── logging_setup.py
└── data/                     # se crea sola al ejecutar
```

---

## Fase 2 — Predicciones

Una vez extraídos los datos (Fase 1), puedes entrenar modelos y predecir.

Hay **dos caminos**:

| Modelo | Dependencias | Ventaja |
|---|---|---|
| **Poisson** (`--model poisson`) | Ninguna extra (Python puro) | Funciona siempre; rápido e interpretable |
| **ML** (`--model ml`) | `scikit-learn` + `xgboost` | Aprende patrones más complejos (forma, Elo, córners…) |

### Entrenar

```powershell
# Modelo Poisson (recomendado para empezar; no requiere XGBoost)
python run_train.py --model poisson

# Modelo de Machine Learning
python run_train.py --model ml

# Modelos de córners y tarjetas (Python puro)
python run_train.py --model props

# Todos los modelos a la vez
python run_train.py --model all
```

Genera en `data/models/`: `poisson.json`, `elo_ranking.csv`,
`ml_predictor.pkl` y/o `props_model.json`.

### Predecir

```powershell
# Todos los partidos futuros de la base, con Poisson
python run_predict.py --model poisson

# Un enfrentamiento concreto
python run_predict.py --model poisson --home "Argentina" --away "Brazil"

# Con el modelo de Machine Learning
python run_predict.py --model ml

# Córners y tarjetas
python run_predict.py --market props --home "Argentina" --away "Brazil"
```

Para cada partido obtienes probabilidades de **1X2**, **Over/Under 2.5** y
**BTTS** (más los goles esperados en el caso de Poisson), por consola y en
`data/processed/predictions_<modelo>.csv`.

### Córners y tarjetas (mercados dedicados)

El modelo `props` estima, por separado para córners y tarjetas, la tendencia
de cada equipo a **generar** el evento y a **provocarlo** en el rival, y
modela el total del partido con Poisson. Devuelve:

- **Córners/tarjetas esperados** del partido (total y por equipo).
- Probabilidades **Over/Under** para varias líneas (córners 8.5/9.5/10.5/11.5,
  tarjetas 3.5/4.5/5.5).

```powershell
python run_train.py --model props          # entrena con datos históricos
python run_predict.py --market props        # predice los partidos futuros
```

> Requiere haber **extraído estadísticas detalladas** (córners y tarjetas).
> SofaScore las trae en las estadísticas de cada evento finalizado; en
> FootyStats dependen de tu plan. Si un partido no tiene esos datos, se
> ignora automáticamente al entrenar.

> **Importante sobre el Mundial 2026:** como el torneo aún no se ha jugado,
> al principio no habrá partidos finalizados con los que entrenar. Para
> obtener predicciones útiles desde ya, entrena con **datos históricos**
> (ediciones anteriores del Mundial u otras competiciones) extrayéndolos con
> la Fase 1 y apuntando a sus `season_id`. El modelo aprende patrones que
> luego se aplican a los nuevos enfrentamientos.

---

## Fase 3 — Dashboard, backtesting y automatización

### Backtesting (medir la precisión real)

Valida el modelo con datos históricos usando **validación temporal**
(walk-forward): para cada partido entrena solo con los anteriores y compara
la predicción con el resultado real. Así sabes cuánto puedes fiarte del bot.

```powershell
python run_backtest.py
python run_backtest.py --min-train 30 --source sofascore
python run_backtest.py --props        # incluye córners y tarjetas
```

Reporta **accuracy** de 1X2/Over-Under/BTTS, **log loss** y **Brier score**
(menores = mejor), y la **mejora frente a la línea base** (predecir siempre
victoria local). Con `--props` añade accuracy, Brier y **MAE** (error medio del
total) para córners y tarjetas. Guarda el detalle por partido en
`data/processed/backtest_details.csv`.

### Dashboard interactivo (Streamlit)

```powershell
streamlit run app/dashboard.py
```

Abre una web local con cuatro pestañas: predicciones de partidos futuros,
predictor de un enfrentamiento concreto, ranking Elo y métricas del backtest.

### Pipeline automatizado

Ejecuta todo en cadena (extraer → entrenar → backtest → predecir):

```powershell
python run_pipeline.py --model both --backtest
python run_pipeline.py --skip-extract        # reusar datos ya descargados
```

Para **automatizarlo en Windows**, crea una tarea en el *Programador de
tareas* que ejecute (ajusta las rutas a tu instalación):

```
Programa:   C:\ruta\worldcup2026-bot\.venv\Scripts\python.exe
Argumentos: C:\ruta\worldcup2026-bot\run_pipeline.py --backtest
Iniciar en: C:\ruta\worldcup2026-bot
```

Así el bot se actualiza solo (p. ej. cada día) con nuevos resultados.

---

## Estructura del proyecto (resumen anterior)

---

## Notas importantes

- **SofaScore usa una API no documentada.** Puede cambiar sin aviso; el código
  está escrito de forma defensiva, pero si algún día deja de devolver datos
  habrá que ajustar el parseo en `src/extractors/sofascore.py`. Respeta los
  términos de uso del sitio y el `REQUEST_DELAY_SECONDS` del `.env`.
- **FootyStats requiere un plan de pago.** Los campos disponibles (córners,
  tarjetas, xG…) dependen de tu plan y de si el partido ya se jugó.
- La **caché** (en `data/.cache/`) evita repetir peticiones; bórrala o usa
  `--no-cache` para forzar datos frescos.

---

## Próximos pasos (roadmap)

1. ~~**Ingeniería de características**: medias móviles de goles, Elo, local/visitante.~~ ✅ Fase 2
2. ~~**Modelado ML**: Regresión de Poisson para goles, XGBoost para 1X2/BTTS.~~ ✅ Fase 2
3. ~~**Interfaz**: dashboard en Streamlit y automatización programada.~~ ✅ Fase 3
4. ~~**Backtesting / calibración**: evaluar la precisión histórica.~~ ✅ Fase 3
5. ~~**Predicción dedicada de córners y tarjetas**~~ ✅ (modelos Poisson de conteo)
6. **Mejoras futuras**: cuotas de casas de apuestas para detectar *value bets*
   y modelo Dixon-Coles (corrige la frecuencia de marcadores bajos).
