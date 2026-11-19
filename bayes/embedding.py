"""Semantic encoding of Plan text into dense vectors.

The surrogate never sees raw Plan text, only vectors, so this service is the
only component that knows the embedding endpoint. Two backends:

- **Real**: POST to an OpenAI-compatible embeddings endpoint with a bearer
  AK, response ``{"data": [{"embedding": [..]}, ...]}``. Configure yours via
  ``bayes.embedding_endpoint`` / ``IDEALAB_API_KEY`` (or the
  ``embedding_api_key`` field).
- **Mock**: a deterministic pseudo-random vector from the text's hash. Needed
  so the whole engine runs and is debuggable without an AK or intranet access.

``mock=None`` (the default) is *auto*: try the real endpoint, and degrade to the
mock on any failure instead of blowing up a run on a network partition or a
missing/unauthorised AK.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

# Empty = no endpoint configured: the deterministic mock is used directly.
DEFAULT_ENDPOINT = ""
DEFAULT_MODEL = "qwen3.7-text-embedding"
DEFAULT_DIM = 1024
API_KEY_ENV = "IDEALAB_API_KEY"


class EmbeddingService:
    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        dim: int = DEFAULT_DIM,
        mock: bool | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        seed: int = 0,
    ):
        self.endpoint = endpoint
        self.model = model
        self.dim = dim
        self.mock = mock
        self.api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV, "")
        self.timeout = timeout
        self.seed = seed
        # Set True after a real-call failure forces a fallback, so callers and
        # tests can see which backend is live.
        self.degraded = False

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        batch = [texts] if isinstance(texts, str) else list(texts)
        if not batch:
            return []
        if self.mock is True:
            return [self._embed_mock(t) for t in batch]
        if self.mock is False:
            return self._embed_real(batch)
        if not self.endpoint:
            # Auto mode with no configured endpoint: straight to the mock,
            # no network attempt and no warning.
            return [self._embed_mock(t) for t in batch]
        try:
            return self._embed_real(batch)
        except Exception as exc:  # network, timeout, non-200, bad shape, 401
            logger.warning("embedding endpoint unreachable, degrading to mock: %s", exc)
            self.degraded = True
            return [self._embed_mock(t) for t in batch]

    @property
    def dims(self) -> int:
        return self.dim

    # --- backends -----------------------------------------------------------

    def _embed_real(self, batch: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": batch,
            "dimensions": self.dim,
            "encoding_format": "float",
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # A 4xx still carries the reason (e.g. "无效的api key") in its body;
            # urlopen hides it, so read it back out for a useful error/log line.
            try:
                payload = json.loads(exc.read().decode("utf-8"))
                detail = payload.get("detailMessage") or payload.get("message") or exc.reason
            except Exception:
                detail = exc.reason
            raise ValueError(f"embedding endpoint HTTP {exc.code}: {detail}") from exc
        if body.get("success") is False or body.get("code"):
            raise ValueError(body.get("detailMessage") or body.get("message") or str(body)[:200])
        data = body.get("data")
        if not isinstance(data, list):
            raise ValueError(f"unexpected embedding response: {str(body)[:200]}")
        vectors = [item.get("embedding") for item in data]
        if len(vectors) != len(batch) or any(v is None for v in vectors):
            raise ValueError("embedding endpoint returned a mismatched data payload")
        return [list(map(float, v)) for v in vectors]

    def _embed_mock(self, text: str) -> list[float]:
        """A deterministic vector that is stable across processes and runs.

        Hashed text -> PRNG seed -> uniform draws scaled onto [-1, 1], then
        L2-normalised. Not semantic — two near-duplicate plans are *not* near
        each other — which is exactly why it is a debug fallback, not a
        substitute.
        """
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest, "big") ^ (self.seed & 0xFFFFFFFFFFFFFFFF))
        vec = [rng.uniform(-1.0, 1.0) for _ in range(self.dim)]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]