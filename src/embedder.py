"""
src/embedder.py
Embedding generation utilities using sentence-transformers.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DEFAULT_BATCH_SIZE = 256


class ComplaintEmbedder:
    """
    Wraps a SentenceTransformer model for batch embedding of text chunks.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (default: all-MiniLM-L6-v2).
    batch_size : int
        Number of texts per encoding batch (default: 256).
    normalize : bool
        Whether to L2-normalize output vectors so cosine similarity equals
        dot-product (default: True).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model: SentenceTransformer | None = None

    # ------------------------------------------------------------------
    # Lazy loader — avoids slow import at module level
    # ------------------------------------------------------------------

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """
        Encode a list of strings into a float32 numpy array.

        Parameters
        ----------
        texts : list[str]
            Texts to encode.
        show_progress : bool
            Display a tqdm progress bar.

        Returns
        -------
        np.ndarray of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype='float32')

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return vectors.astype('float32')

    def embed_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string into a 1-D float32 array.
        """
        return self.embed([query])[0]
