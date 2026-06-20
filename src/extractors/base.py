"""Interfaz común para todos los extractores."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.models import Match


class BaseExtractor(ABC):
    """Contrato mínimo que cumple cada fuente de datos."""

    #: Nombre corto de la fuente, p. ej. "sofascore".
    source_name: str = "base"

    @abstractmethod
    def fetch_matches(self) -> list[Match]:
        """Devuelve la lista de partidos normalizados del Mundial 2026."""

    @abstractmethod
    def fetch_raw(self) -> dict[str, Any]:
        """Devuelve los payloads crudos (para guardar como respaldo)."""
