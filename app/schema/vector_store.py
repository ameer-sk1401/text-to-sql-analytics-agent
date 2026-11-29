from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import Settings
from app.schema.catalog import DEMO_SCHEMA, TableSchema
from app.schema.embeddings import build_embedder, cosine_similarity, tokenize

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SchemaHit:
    table: TableSchema
    score: float
    text: str


class InMemorySchemaIndex:
    """Local schema index used for demos, tests, and pgvector fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = build_embedder(
            settings.embedding_provider, settings.embedding_model, settings.embedding_dim
        )
        self.documents: list[tuple[TableSchema, str, list[float]]] = []
        self.reindex()

    def reindex(self) -> int:
        self.documents = []
        for table in DEMO_SCHEMA:
            text = table.to_text()
            self.documents.append((table, text, self.embedder.embed(text)))
        return len(self.documents)

    def search(self, question: str, top_k: int | None = None) -> list[SchemaHit]:
        top_k = top_k or self.settings.schema_top_k
        query_vector = self.embedder.embed(question)
        query_tokens = set(tokenize(question))
        hits: list[SchemaHit] = []
        for table, text, vector in self.documents:
            vector_score = cosine_similarity(query_vector, vector)
            lexical = len(query_tokens.intersection(tokenize(text))) / max(len(query_tokens), 1)
            name_boost = 0.25 if table.name.rstrip("s") in question.lower() else 0.0
            score = vector_score + lexical + name_boost
            hits.append(SchemaHit(table=table, score=score, text=text))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


class PgVectorSchemaIndex:
    """PostgreSQL + pgvector schema index.

    The table stores one embedding per database table. The API can fall back to
    the in-memory index if PostgreSQL is unavailable during local development.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = build_embedder(
            settings.embedding_provider, settings.embedding_model, settings.embedding_dim
        )
        self._fallback = InMemorySchemaIndex(settings)
        self._ensure_schema()
        self.reindex()

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("psycopg is required for pgvector schema retrieval") from exc
        return psycopg.connect(self.settings.postgres_dsn)

    def _ensure_schema(self) -> None:
        dim = int(self.settings.embedding_dim)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS schema_embeddings (
                        id TEXT PRIMARY KEY,
                        table_name TEXT NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({dim}) NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
            conn.commit()

    @staticmethod
    def _vector_literal(vector: list[float]) -> str:
        return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"

    def reindex(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                for table in DEMO_SCHEMA:
                    text = table.to_text()
                    vector = self._vector_literal(self.embedder.embed(text))
                    cur.execute(
                        """
                        INSERT INTO schema_embeddings (id, table_name, content, embedding)
                        VALUES (%s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE
                        SET content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            updated_at = now()
                        """,
                        (table.name, table.name, text, vector),
                    )
            conn.commit()
        self._fallback.reindex()
        return len(DEMO_SCHEMA)

    def search(self, question: str, top_k: int | None = None) -> list[SchemaHit]:
        top_k = top_k or self.settings.schema_top_k
        try:
            vector = self._vector_literal(self.embedder.embed(question))
            by_name = {table.name: table for table in DEMO_SCHEMA}
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT table_name, content, 1 - (embedding <=> %s::vector) AS score
                        FROM schema_embeddings
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (vector, vector, top_k),
                    )
                    rows = cur.fetchall()
            hits = [
                SchemaHit(table=by_name[row[0]], score=float(row[2]), text=row[1])
                for row in rows
                if row[0] in by_name
            ]
            return hits or self._fallback.search(question, top_k)
        except Exception as exc:  # pragma: no cover - exercised only with live pgvector
            logger.warning("pgvector search failed; falling back to memory index: %s", exc)
            return self._fallback.search(question, top_k)


def build_schema_index(settings: Settings):
    if settings.use_pgvector and settings.postgres_dsn:
        try:
            return PgVectorSchemaIndex(settings)
        except Exception as exc:
            logger.warning("pgvector unavailable; using in-memory schema index: %s", exc)
    return InMemorySchemaIndex(settings)
