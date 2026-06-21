"""
src/build_vector_store.py
CLI script: stratified sample → chunk → embed → index (ChromaDB + FAISS).

Usage
-----
    python src/build_vector_store.py \
        --input  data/processed/filtered_complaints.csv \
        --output vector_store \
        --sample 12500 \
        --chunk-size 500 \
        --chunk-overlap 50

Run `python src/build_vector_store.py --help` for all options.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

# Allow running from repo root or src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chunker import ComplaintChunker
from src.embedder import ComplaintEmbedder
from src.vector_store import ChromaVectorStore, FAISSVectorStore


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def stratified_sample(df: pd.DataFrame, target: int, seed: int = 42) -> pd.DataFrame:
    """Return a proportionally stratified sample of size ≤ target."""
    counts = df['product_category'].value_counts()
    total  = len(df)

    allocation = (counts / total * target).round().astype(int)
    # Fix rounding drift
    diff = target - allocation.sum()
    allocation.iloc[0] += diff

    frames = []
    for cat, n in allocation.items():
        subset = df[df['product_category'] == cat]
        n_actual = min(int(n), len(subset))
        frames.append(subset.sample(n=n_actual, random_state=seed))

    return (
        pd.concat(frames, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build(
    input_path: str,
    output_dir: str,
    sample_size: int,
    chunk_size: int,
    chunk_overlap: int,
    text_col: str,
    id_col: str,
    use_faiss: bool,
    seed: int,
) -> None:
    print(f'\n[1/5] Loading dataset from {input_path}')
    df = pd.read_csv(input_path, low_memory=False)
    print(f'      Loaded {len(df):,} records')

    # --- auto-detect columns ---
    if text_col not in df.columns:
        fallback = next((c for c in df.columns if 'narrative' in c), None)
        if fallback is None:
            raise ValueError(f'Column "{text_col}" not found and no narrative column detected.')
        text_col = fallback
        print(f'      Using text column: {text_col}')

    if id_col not in df.columns:
        fallback = next((c for c in df.columns if 'complaint_id' in c or c == 'id'), None)
        if fallback is None:
            raise ValueError(f'Column "{id_col}" not found.')
        id_col = fallback
        print(f'      Using ID column: {id_col}')

    print(f'\n[2/5] Stratified sample → {sample_size:,} complaints')
    df_sample = stratified_sample(df, target=sample_size, seed=seed)
    print('      Distribution:')
    for cat, n in df_sample['product_category'].value_counts().items():
        print(f'        {cat:<25} {n:,}')

    print(f'\n[3/5] Chunking  (size={chunk_size}, overlap={chunk_overlap})')
    chunker   = ComplaintChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    df_chunks = chunker.chunk_dataframe(df_sample, text_col=text_col, id_col=id_col)
    print(f'      Total chunks: {len(df_chunks):,}  '
          f'(avg {len(df_chunks)/len(df_sample):.1f} per complaint)')

    print(f'\n[4/5] Embedding  (model: all-MiniLM-L6-v2)')
    embedder   = ComplaintEmbedder()
    embeddings = embedder.embed(df_chunks['chunk_text'].tolist(), show_progress=True)
    print(f'      Shape: {embeddings.shape}')

    print(f'\n[5/5] Indexing')
    chroma_dir = os.path.join(output_dir, 'chroma_db')
    store = ChromaVectorStore(persist_dir=chroma_dir)
    store.reset()
    store.add(
        chunk_ids  = df_chunks['chunk_id'].tolist(),
        embeddings = embeddings,
        documents  = df_chunks['chunk_text'].tolist(),
        metadatas  = df_chunks[[
            'complaint_id', 'chunk_index', 'total_chunks',
            'product_category', 'product', 'issue', 'sub_issue',
            'company', 'state', 'date_received',
        ]].to_dict(orient='records'),
    )
    print(f'      ChromaDB: {store.count():,} chunks → {chroma_dir}')

    if use_faiss:
        faiss_dir = os.path.join(output_dir, 'faiss_index')
        faiss_store = FAISSVectorStore(persist_dir=faiss_dir)
        faiss_store.build(embeddings, df_chunks)
        faiss_store.save()
        print(f'      FAISS   : {faiss_store.count():,} vectors → {faiss_dir}')

    print('\nDone.')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Build vector store from filtered complaints CSV.')
    p.add_argument('--input',         default='data/processed/filtered_complaints.csv')
    p.add_argument('--output',        default='vector_store')
    p.add_argument('--sample',        type=int,   default=12_500)
    p.add_argument('--chunk-size',    type=int,   default=500)
    p.add_argument('--chunk-overlap', type=int,   default=50)
    p.add_argument('--text-col',      default='cleaned_narrative')
    p.add_argument('--id-col',        default='complaint_id')
    p.add_argument('--faiss',         action='store_true', help='Also build a FAISS index')
    p.add_argument('--seed',          type=int,   default=42)
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    build(
        input_path    = args.input,
        output_dir    = args.output,
        sample_size   = args.sample,
        chunk_size    = args.chunk_size,
        chunk_overlap = args.chunk_overlap,
        text_col      = args.text_col,
        id_col        = args.id_col,
        use_faiss     = args.faiss,
        seed          = args.seed,
    )
