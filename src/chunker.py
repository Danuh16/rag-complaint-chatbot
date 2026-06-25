"""
src/chunker.py
Text chunking utilities for complaint narratives.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    chunk_id: str
    complaint_id: str
    chunk_index: int
    total_chunks: int
    chunk_text: str
    product_category: str
    product: str = ''
    issue: str = ''
    sub_issue: str = ''
    company: str = ''
    state: str = ''
    date_received: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'chunk_id'        : self.chunk_id,
            'complaint_id'    : self.complaint_id,
            'chunk_index'     : self.chunk_index,
            'total_chunks'    : self.total_chunks,
            'chunk_text'      : self.chunk_text,
            'product_category': self.product_category,
            'product'         : self.product,
            'issue'           : self.issue,
            'sub_issue'       : self.sub_issue,
            'company'         : self.company,
            'state'           : self.state,
            'date_received'   : self.date_received,
        }


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class ComplaintChunker:
    """
    Splits complaint narratives into overlapping text chunks suitable for
    embedding and semantic retrieval.

    Parameters
    ----------
    chunk_size : int
        Maximum character length of each chunk (default 500).
    chunk_overlap : int
        Number of characters to overlap between consecutive chunks (default 50).
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=['\n\n', '\n', '. ', ' ', ''],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_text(self, text: str) -> list[str]:
        """Split a single text string into chunks."""
        if not isinstance(text, str) or not text.strip():
            return []
        return self._splitter.split_text(text)

    def chunk_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = 'cleaned_narrative',
        id_col: str = 'complaint_id',
    ) -> pd.DataFrame:
        """
        Chunk all narratives in a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain ``text_col``, ``id_col``, and ``product_category``.
        text_col : str
            Column holding the narrative text to chunk.
        id_col : str
            Column holding the unique complaint identifier.

        Returns
        -------
        pd.DataFrame
            One row per chunk with full metadata.
        """
        optional_meta = ['product', 'issue', 'sub_issue', 'company', 'state', 'date_received']

        records: list[dict[str, Any]] = []

        for _, row in df.iterrows():
            text = str(row[text_col]) if pd.notna(row.get(text_col)) else ''
            if not text.strip():
                continue

            splits = self._splitter.split_text(text)

            for idx, chunk_text in enumerate(splits):
                chunk = TextChunk(
                    chunk_id        = str(uuid.uuid4()),
                    complaint_id    = str(row[id_col]),
                    chunk_index     = idx,
                    total_chunks    = len(splits),
                    chunk_text      = chunk_text,
                    product_category= str(row.get('product_category', '')),
                    **{k: str(row.get(k, '')) for k in optional_meta},
                )
                records.append(chunk.to_dict())

        return pd.DataFrame(records)
