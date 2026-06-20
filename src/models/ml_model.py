"""Clasificadores de Machine Learning para los mercados de apuestas.

Entrena tres modelos independientes:
  - 1X2      (multiclase: "1" / "X" / "2")
  - Over/Under 2.5 (binario)
  - BTTS     (binario)

Usa **XGBoost** si está instalado; si no, recurre automáticamente al
``GradientBoostingClassifier`` de scikit-learn. Ambos requieren las
dependencias de la sección "ML" de requirements.txt. El camino Poisson
(Python puro) sigue funcionando sin estas librerías.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.features.build_features import FEATURE_COLUMNS
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _make_classifier() -> Any:
    """Devuelve un clasificador XGBoost o, en su defecto, de sklearn."""
    try:
        from xgboost import XGBClassifier

        logger.info("Usando XGBoost como clasificador.")
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier

        logger.warning(
            "XGBoost no disponible; usando GradientBoostingClassifier (sklearn)."
        )
        return GradientBoostingClassifier(random_state=42)


class MarketClassifier:
    """Envuelve un clasificador + el imputado de valores faltantes."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.model = _make_classifier()
        self.imputer: Optional[Any] = None
        self.classes_: list = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MarketClassifier":
        from sklearn.impute import SimpleImputer

        self.imputer = SimpleImputer(strategy="median")
        X_imp = self.imputer.fit_transform(X[FEATURE_COLUMNS])
        self.model.fit(X_imp, y)
        self.classes_ = list(getattr(self.model, "classes_", []))
        logger.info("Modelo '%s' entrenado (%d muestras).", self.name, len(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> dict[str, float]:
        if self.imputer is None:
            raise RuntimeError(f"El modelo '{self.name}' no está entrenado.")
        X_imp = self.imputer.transform(X[FEATURE_COLUMNS])
        proba = self.model.predict_proba(X_imp)[0]
        return {str(c): float(p) for c, p in zip(self.classes_, proba)}


class MatchPredictor:
    """Agrupa los tres clasificadores y gestiona su persistencia."""

    def __init__(self) -> None:
        self.clf_1x2 = MarketClassifier("1x2")
        self.clf_over = MarketClassifier("over_2_5")
        self.clf_btts = MarketClassifier("btts")

    def fit(self, df: pd.DataFrame) -> "MatchPredictor":
        if df.empty:
            raise ValueError("No hay datos de entrenamiento.")
        X = df[FEATURE_COLUMNS]
        self.clf_1x2.fit(X, df["target_1x2"])
        self.clf_over.fit(X, df["target_over_2_5"])
        self.clf_btts.fit(X, df["target_btts"])
        return self

    def predict(self, features: dict) -> dict[str, Any]:
        X = pd.DataFrame([features])
        proba_1x2 = self.clf_1x2.predict_proba(X)
        proba_over = self.clf_over.predict_proba(X)
        proba_btts = self.clf_btts.predict_proba(X)
        return {
            "1x2": proba_1x2,
            "over_2_5": proba_over.get("1", 0.0),
            "under_2_5": proba_over.get("0", 0.0),
            "btts_yes": proba_btts.get("1", 0.0),
            "btts_no": proba_btts.get("0", 0.0),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        logger.info("Modelos ML guardados en %s", path)

    @staticmethod
    def load(path: Path) -> "MatchPredictor":
        with path.open("rb") as fh:
            return pickle.load(fh)
