"""Cliente HTTP robusto compartido por todos los extractores.

Características:
- Sesión de ``requests`` reutilizable (keep-alive).
- Reintentos con backoff exponencial ante errores transitorios (tenacity).
- Rotación de User-Agent para reducir el riesgo de bloqueo.
- Caché en disco basada en archivos JSON con TTL configurable.
- Retardo mínimo entre peticiones (rate limiting cortés).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Conjunto de User-Agents reales y recientes para rotar entre peticiones.
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]


class HttpError(RuntimeError):
    """Error HTTP no recuperable (status 4xx que no se debe reintentar)."""


class TransientHttpError(RuntimeError):
    """Error transitorio (5xx, 429, timeouts) que justifica reintento."""


class HttpClient:
    """Cliente HTTP con caché, reintentos y rate limiting."""

    def __init__(
        self,
        *,
        base_url: str = "",
        default_headers: Optional[dict[str, str]] = None,
        request_delay: Optional[float] = None,
        cache_ttl: Optional[int] = None,
        use_cache: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.default_headers = default_headers or {}
        self.request_delay = (
            request_delay
            if request_delay is not None
            else settings.request_delay_seconds
        )
        self.cache_ttl = (
            cache_ttl if cache_ttl is not None else settings.cache_ttl_seconds
        )
        self.use_cache = use_cache
        self._last_request_ts = 0.0
        settings.cache_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- caché
    def _cache_path(self, url: str, params: Optional[dict]) -> Path:
        key_src = url + "?" + urlencode(sorted((params or {}).items()))
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:24]
        return settings.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> Optional[Any]:
        if not self.use_cache or not path.exists():
            return None
        age = time.time() - path.stat().st_mtime
        if age > self.cache_ttl:
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                logger.debug("Cache HIT %s (edad %.0fs)", path.name, age)
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return None

    def _write_cache(self, path: Path, payload: Any) -> None:
        if not self.use_cache:
            return
        try:
            with path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
        except OSError as exc:  # pragma: no cover - error de disco
            logger.warning("No se pudo escribir caché %s: %s", path, exc)

    # ------------------------------------------------------------ rate limit
    def _throttle(self) -> None:
        elapsed = time.time() - self._last_request_ts
        wait = self.request_delay - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = time.time()

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": random.choice(_USER_AGENTS),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
        }
        headers.update(self.default_headers)
        return headers

    # --------------------------------------------------------------- request
    @retry(
        retry=retry_if_exception_type(TransientHttpError),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _do_request(self, url: str, params: Optional[dict]) -> Any:
        self._throttle()
        logger.debug("GET %s params=%s", url, params)
        try:
            resp = self.session.get(
                url, params=params, headers=self._headers(), timeout=20
            )
        except requests.RequestException as exc:
            raise TransientHttpError(f"Fallo de red en {url}: {exc}") from exc

        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransientHttpError(
                f"HTTP {resp.status_code} en {url} (se reintentará)"
            )
        if resp.status_code >= 400:
            raise HttpError(
                f"HTTP {resp.status_code} en {url}: {resp.text[:200]}"
            )

        try:
            return resp.json()
        except ValueError as exc:
            raise HttpError(f"Respuesta no-JSON en {url}: {exc}") from exc

    def get_json(
        self,
        path: str,
        params: Optional[dict] = None,
        *,
        bypass_cache: bool = False,
    ) -> Any:
        """Realiza una petición GET devolviendo el JSON decodificado."""
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        cache_path = self._cache_path(url, params)

        if not bypass_cache:
            cached = self._read_cache(cache_path)
            if cached is not None:
                return cached

        payload = self._do_request(url, params)
        self._write_cache(cache_path, payload)
        return payload

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
