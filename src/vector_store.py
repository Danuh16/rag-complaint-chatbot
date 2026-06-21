"""
src/vector_store.py
ChromaDB and FAISS vector store wrappers for complaint chunk retrieval.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    chunk_text: str
    score: float
    complaint_id: str
    product_category: str
    issue: str
    chunk_index: int
    metadata: dict


# ---------------------------------------------------------------------------
# ChromaDB store
# ---------------------------------------------------------------------------

class ChromaVectorStore:
    """
    Persistent ChromaDB vector store for complaint chunks.

    Parameters
    ----------
    persist_dir : str
        Directory where ChromaDB persists its data.
    collection_name : str
        Name of the ChromaDB collection (default: 'complaints').
    """

    COLLECTION_NAME = 'complaints'

    def __init__(self, persist_dir: str, collection_name: str = COLLECTION_NAME) -> None:
        import chromadb

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={'hnsw:space': 'cosine'},
        )

    # ------------------------------------------------------------------

    def add(
        self,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        documents: list[str],
        metadatas: list[dict],
        batch_size: int = 5000,
    ) -> None:
        """Upsert chunks into the collection in batches."""
        n = len(chunk_ids)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            self._collection.add(
                ids        = chunk_ids[start:end],
                embeddings = embeddings[start:end].tolist(),
                documents  = documents[start:end],
                metadatas  = metadatas[start:end],
            )

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
        product_category: Optional[str] = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-n most similar chunks.

        Parameters
        ----------
        query_embedding : np.ndarray, shape (dim,)
            Normalized query vector.
        n_results : int
            Number of results to return.
        product_category : str, optional
            Filter results to a specific product category.
        """
        where = {'product_category': product_category} if product_category else None

        raw = self._collection.query(
            query_embeddings = [query_embedding.tolist()],
            n_results        = n_results,
            where            = where,
            include          = ['documents', 'metadatas', 'distances'],
        )

        results: list[RetrievalResult] = []
        for doc, meta, dist in zip(
            raw['documents'][0],
            raw['metadatas'][0],
            raw['distances'][0],
        ):
            results.append(RetrievalResult(
                chunk_text       = doc,
                score            = round(1 - dist, 4),   # cosine similarity
                complaint_id     = meta.get('complaint_id', ''),
                product_category = meta.get('product_category', ''),
                issue            = meta.get('issue', ''),
                chunk_index      = int(meta.get('chunk_index', 0)),
                metadata         = meta,
            ))
        return results

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata={'hnsw:space': 'cosine'},
        )


# ---------------------------------------------------------------------------
# FAISS store
# ---------------------------------------------------------------------------

class FAISSVectorStore:
    """
    FAISS inner-product index for complaint chunks.
    Assumes embeddings are L2-normalized (cosine ≡ dot-product).

    Parameters
    ----------
    persist_dir : str
        Directory where the index and metadata parquet are saved.
    """

    INDEX_FILE    = 'complaints.index'
    METADATA_FILE = 'chunk_metadata.parquet'

    def __init__(self, persist_dir: str) -> None:
        try:
            import faiss as _faiss
            self._faiss = _faiss
        except ImportError as exc:
            raise ImportError(
                'faiss-cpu is not installed. Run: pip install faiss-cpu'
            ) from exc

        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self._index: object | None = None
        self._metadata: pd.DataFrame | None = None

    # ------------------------------------------------------------------

    def build(self, embeddings: np.ndarray, metadata_df: pd.DataFrame) -> None:
        """Build a new index from embeddings and a matching metadata DataFrame."""
        dim = embeddings.shape[1]
        self._index = self._faiss.IndexFlatIP(dim)
        self._index.add(embeddings.astype('float32'))
        self._metadata = metadata_df.reset_index(drop=True)

    def save(self) -> None:
        if self._index is None or self._metadata is None:
            raise RuntimeError('Call build() before save().')
        self._faiss.write_index(
            self._index,
            os.path.join(self.persist_dir, self.INDEX_FILE),
        )
        self._metadata.to_parquet(
            os.path.join(self.persist_dir, self.METADATA_FILE),
            index=False,
        )

    def load(self) -> None:
        self._index = self._faiss.read_index(
            os.path.join(self.persist_dir, self.INDEX_FILE)
        )
        self._metadata = pd.read_parquet(
            os.path.join(self.persist_dir, self.METADATA_FILE)
        )

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
        product_category: Optional[str] = None,
    ) -> list[RetrievalResult]:
        if self._index is None:
            raise RuntimeError('Index not loaded. Call load() or build() first.')

        vec = query_embedding.reshape(1, -1).astype('float32')
        # Over-fetch if filtering, then trim after
        fetch = n_results * 10 if product_category else n_results
        scores, indices = self._index.search(vec, fetch)

        results: list[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self._metadata.iloc[idx]
            if product_category and row.get('product_category') != product_category:
                continue
            results.append(RetrievalResult(
                chunk_text       = str(row.get('chunk_text', '')),
                score            = round(float(score), 4),
                complaint_id     = str(row.get('complaint_id', '')),
                product_category = str(row.get('product_category', '')),
                issue            = str(row.get('issue', '')),
                chunk_index      = int(row.get('chunk_index', 0)),
                metadata         = row.to_dict(),
            ))
            if len(results) == n_results:
                break
        return results

    def count(self) -> int:
        return self._index.ntotal if self._index else 0
