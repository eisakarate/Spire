"""Embeddings + Qdrant hybrid store (M6, PLAN.md §4.5)."""

from spire.vector.embedder import OllamaEmbedder, chunk_definition
from spire.vector.fake import HashEmbedder, fake_services_enabled
from spire.vector.qdrant_store import (
    DimensionMismatch,
    QdrantStore,
    SearchFilters,
    SearchResult,
    build_documents,
)

__all__ = ["DimensionMismatch", "HashEmbedder", "OllamaEmbedder", "QdrantStore", "SearchFilters", "SearchResult",
           "build_documents", "chunk_definition", "fake_services_enabled"]
