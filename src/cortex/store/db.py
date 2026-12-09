"""SQLite document store: documents, chunks, and cached embeddings.

Uses the standard-library ``sqlite3`` module (no ORM). One database can hold
several scopes; every chunk carries its scope so retrieval can enforce it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    document_id  TEXT PRIMARY KEY,
    scope        TEXT NOT NULL,
    source_root  TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    title        TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    metadata     TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_scope ON documents(scope);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    scope        TEXT NOT NULL,
    ordinal      INTEGER NOT NULL,
    heading      TEXT NOT NULL,
    text         TEXT NOT NULL,
    content_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE TABLE IF NOT EXISTS embeddings (
    content_hash TEXT NOT NULL,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    vector       BLOB NOT NULL,
    PRIMARY KEY (content_hash, model)
);
"""


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    scope: str
    source_root: str
    source_path: str
    title: str
    content_hash: str
    metadata: dict[str, Any]
    updated_at: str


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    document_id: str
    scope: str
    ordinal: int
    heading: str
    text: str
    content_hash: str
    title: str
    source_path: str


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Store:
    """Thin wrapper around a SQLite connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        found = self.conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if found is None:
            self.conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            self.conn.commit()
        elif int(found[0]) != SCHEMA_VERSION:
            raise RuntimeError(f"Database schema {found[0]} != {SCHEMA_VERSION}: {self.path}")

    def close(self) -> None:
        self.conn.close()

    # -- documents -------------------------------------------------------------
    def get_document(self, document_id: str) -> StoredDocument | None:
        row = self.conn.execute(
            "SELECT document_id, scope, source_root, source_path, title, content_hash, metadata, updated_at "
            "FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        return self._doc(row) if row else None

    def list_documents(self, scopes: Sequence[str] | None = None) -> list[StoredDocument]:
        sql = (
            "SELECT document_id, scope, source_root, source_path, title, content_hash, metadata, updated_at "
            "FROM documents"
        )
        params: tuple[Any, ...] = ()
        if scopes:
            sql += f" WHERE scope IN ({','.join('?' * len(scopes))})"
            params = tuple(scopes)
        return [self._doc(r) for r in self.conn.execute(sql + " ORDER BY document_id", params)]

    @staticmethod
    def _doc(row: tuple[Any, ...]) -> StoredDocument:
        doc_id, scope, root, path, title, content_hash, metadata, updated_at = row
        return StoredDocument(
            doc_id, scope, root, path, title, content_hash, json.loads(metadata), updated_at
        )

    def upsert_document(
        self,
        doc: StoredDocument,
        chunks: Iterable[tuple[int, str, str, str]],
    ) -> None:
        """Insert or replace a document and all its chunks ``(ordinal, heading, text, content_hash)``."""
        now = _now()
        with self.conn:
            existing = self.conn.execute(
                "SELECT created_at FROM documents WHERE document_id = ?", (doc.document_id,)
            ).fetchone()
            self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc.document_id,))
            self.conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc.document_id, doc.scope, doc.source_root, doc.source_path, doc.title,
                    doc.content_hash, json.dumps(doc.metadata), existing[0] if existing else now, now,
                ),
            )
            self.conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (f"{doc.document_id}#{ordinal}", doc.document_id, doc.scope, ordinal, heading, text, h)
                    for ordinal, heading, text, h in chunks
                ],
            )

    def delete_documents(self, document_ids: Sequence[str]) -> int:
        with self.conn:
            for doc_id in document_ids:
                self.conn.execute("DELETE FROM documents WHERE document_id = ?", (doc_id,))
        return len(document_ids)

    def delete_scope(self, scope: str) -> int:
        ids = [d.document_id for d in self.list_documents([scope])]
        return self.delete_documents(ids)

    # -- chunks ----------------------------------------------------------------
    def list_chunks(self, scopes: Sequence[str] | None = None) -> list[StoredChunk]:
        sql = (
            "SELECT c.chunk_id, c.document_id, c.scope, c.ordinal, c.heading, c.text, c.content_hash, "
            "d.title, d.source_path FROM chunks c JOIN documents d USING (document_id)"
        )
        params: tuple[Any, ...] = ()
        if scopes:
            sql += f" WHERE c.scope IN ({','.join('?' * len(scopes))})"
            params = tuple(scopes)
        rows = self.conn.execute(sql + " ORDER BY c.document_id, c.ordinal", params)
        return [StoredChunk(*r) for r in rows]

    def scopes(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT scope, COUNT(*) FROM documents GROUP BY scope ORDER BY scope"))

    # -- embeddings ------------------------------------------------------------
    def get_embeddings(self, hashes: Sequence[str], model: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(hashes), 500):
            batch = list(hashes[i : i + 500])
            rows = self.conn.execute(
                f"SELECT content_hash, dim, vector FROM embeddings WHERE model = ? "
                f"AND content_hash IN ({','.join('?' * len(batch))})",
                (model, *batch),
            )
            for h, dim, blob in rows:
                out[h] = np.frombuffer(blob, dtype=np.float32, count=dim)
        return out

    def put_embeddings(self, items: dict[str, np.ndarray], model: str) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                [
                    (h, model, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes())
                    for h, v in items.items()
                ],
            )

    def prune_embeddings(self, keep: Iterable[str], model: str) -> int:
        """Delete cached embeddings for ``model`` whose key is not in ``keep``. Returns rows deleted."""
        keep_set = set(keep)
        stale = [
            h for (h,) in self.conn.execute("SELECT content_hash FROM embeddings WHERE model = ?", (model,))
            if h not in keep_set
        ]
        with self.conn:
            self.conn.executemany(
                "DELETE FROM embeddings WHERE content_hash = ? AND model = ?", [(h, model) for h in stale]
            )
        return len(stale)
