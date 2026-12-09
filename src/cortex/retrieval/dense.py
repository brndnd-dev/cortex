"""Dense embedding retrieval with Sentence Transformers.

Document embeddings are cached on disk, keyed by model identifier and a hash
of the corpus, so they are computed once and reused across runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cortex.data.schemas import Document
from cortex.retrieval.base import BaseRetriever, tie_break_keys
from cortex.retrieval.preprocessing import document_text

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder(Protocol):
    """Minimal encoder interface (satisfied by ``SentenceTransformer``)."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def corpus_fingerprint(document_ids: Sequence[str], texts: Sequence[str]) -> str:
    """SHA-256 over document IDs and the exact text that is embedded."""
    digest = hashlib.sha256()
    for doc_id, text in zip(document_ids, texts, strict=True):
        digest.update(doc_id.encode("utf-8") + b"\x00" + text.encode("utf-8") + b"\x01")
    return digest.hexdigest()


def hf_hub_cache() -> Path:
    """The Hugging Face hub cache directory (honours HF_HUB_CACHE and HF_HOME)."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def is_model_cached(model_name: str) -> bool:
    """True if the model has at least one downloaded snapshot in the local hub cache."""
    snapshots = hf_hub_cache() / f"models--{model_name.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


def apply_offline_mode(model_name: str, setting: str | bool = "auto") -> bool:
    """Decide whether to forbid Hugging Face network access, and set the env vars if so.

    ``"auto"``: offline once the model is cached locally (the first run may download it).
    ``True``/``"true"``: always offline. ``False``/``"false"``: allow network access.
    Must run before ``huggingface_hub`` is imported, since it reads these variables at import.
    Variables the user already set are left alone. Returns True if offline mode applies.
    """
    value = str(setting).strip().lower()
    if value in ("false", "0", "no", "off"):
        return False
    offline = value in ("true", "1", "yes", "on") or is_model_cached(model_name)
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return offline


def load_sentence_transformer(
    model_name: str, device: str = "auto", revision: str = "", offline: str | bool = "auto"
) -> Any:
    """Load a SentenceTransformer (imported lazily so the rest of Cortex works without it)."""
    if apply_offline_mode(model_name, offline):
        logger.info("Hugging Face offline mode: loading %s from the local cache only", model_name)
    from sentence_transformers import SentenceTransformer

    kwargs: dict[str, Any] = {}
    if device and device != "auto":
        kwargs["device"] = device
    if revision:
        kwargs["revision"] = revision
    return SentenceTransformer(model_name, **kwargs)


_SNAPSHOT_RE = re.compile(r"snapshots[\\/]+([0-9a-f]{40})")


def resolve_model_revision(model_name: str, encoder: Any = None) -> str:
    """Best-effort Hugging Face commit hash for a model, without network access.

    Tries the loaded model's local path first, then the local Hugging Face cache.
    Returns ``"unknown"`` if neither identifies a snapshot.
    """
    candidates: list[str] = []
    if encoder is not None:
        try:
            candidates.append(str(encoder[0].auto_model.config._name_or_path))
        except Exception:  # noqa: BLE001 - best effort only
            pass
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
        if isinstance(cached, str):
            candidates.append(cached)
    except Exception:  # noqa: BLE001 - huggingface_hub missing or cache layout changed
        pass
    for path in candidates:
        match = _SNAPSHOT_RE.search(path)
        if match:
            return match.group(1)
    return "unknown"


class DenseRetriever(BaseRetriever):
    name = "dense"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        encoder: Encoder | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        device: str = "auto",
        revision: str = "",
        offline: str | bool = "auto",
        cache_dir: str | Path | None = None,
        fields: Sequence[str] = ("title", "text"),
        show_progress: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self._encoder = encoder
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self.revision = revision
        self.offline = offline
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.fields = tuple(fields)
        self.show_progress = show_progress
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.cache_hit = False
        self.fingerprint = ""

    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = load_sentence_transformer(
                self.model_name, self.device, self.revision, self.offline
            )
        return self._encoder

    def _encode(self, texts: list[str], *, progress: bool = False) -> np.ndarray:
        vectors = self.encoder.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=progress
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(vectors) if self.normalize else vectors

    def _cache_paths(self) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "__", self.model_name)
        folder = self.cache_dir / slug
        return folder / "embeddings.npy", folder / "embeddings_meta.json"

    def _fit(self, documents: Sequence[Document]) -> None:
        texts = [document_text(d, self.fields) for d in documents]
        self.fingerprint = corpus_fingerprint(self.document_ids, texts)
        paths = self._cache_paths()
        if paths and paths[0].is_file() and paths[1].is_file():
            meta = json.loads(paths[1].read_text(encoding="utf-8"))
            if (
                meta.get("corpus_fingerprint") == self.fingerprint
                and meta.get("model") == self.model_name
                and meta.get("normalize") == self.normalize
                and meta.get("revision_requested", "") == self.revision
            ):
                self.embeddings = np.load(paths[0])
                self.cache_hit = True
                self.model_revision = meta.get("model_revision", "unknown")
                if self.model_revision == "unknown":
                    self.model_revision = resolve_model_revision(self.model_name)
                    if self.model_revision != "unknown":
                        meta["model_revision"] = self.model_revision
                        paths[1].write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
                        )
                logger.info("Loaded cached embeddings %s", paths[0])
                return
            logger.info("Embedding cache is stale; recomputing")

        logger.info("Encoding %d documents with %s", len(texts), self.model_name)
        self.embeddings = self._encode(texts, progress=self.show_progress)
        self.cache_hit = False
        self.model_revision = resolve_model_revision(self.model_name, self.encoder)
        if paths:
            paths[0].parent.mkdir(parents=True, exist_ok=True)
            np.save(paths[0], self.embeddings)
            meta = {
                "model": self.model_name,
                "model_revision": self.model_revision,
                "revision_requested": self.revision,
                "normalize": self.normalize,
                "dimension": int(self.embeddings.shape[1]),
                "document_count": len(texts),
                "fields": list(self.fields),
                "corpus_fingerprint": self.fingerprint,
            }
            paths[1].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed document texts (normalized if configured), e.g. to fill an external embedding cache."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self._encode(texts, progress=self.show_progress)

    def set_embeddings(self, documents: Sequence[Document], embeddings: np.ndarray) -> DenseRetriever:
        """Use precomputed document embeddings (aligned to ``documents``) instead of encoding them."""
        if len(documents) != len(embeddings):
            raise ValueError("documents and embeddings must have the same length")
        if not documents:
            raise ValueError("Cannot fit a retriever on an empty corpus")
        self.document_ids = [d.document_id for d in documents]
        self._tie_keys = tie_break_keys(self.document_ids)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.cache_hit = True
        self.model_revision = getattr(self, "model_revision", "unknown")
        return self

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        if not queries:
            return np.empty((0, len(self.document_ids)))
        q = self._encode(list(queries))
        return (q @ self.embeddings.T).astype(np.float64)

    def score_all(self, query: str) -> np.ndarray:
        return self.score_many([query])[0]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model_name,
            "model_revision": getattr(self, "model_revision", "unknown"),
            "normalize": self.normalize,
            "similarity": "dot product of l2-normalized embeddings (cosine)" if self.normalize else "dot",
            "dimension": int(self.embeddings.shape[1]) if self.embeddings.size else None,
            "batch_size": self.batch_size,
            "fields": list(self.fields),
            "embedding_cache_hit": self.cache_hit,
        }
