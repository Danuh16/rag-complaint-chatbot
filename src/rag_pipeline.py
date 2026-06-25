"""
src/rag_pipeline.py
Retrieval-Augmented Generation pipeline for complaint analysis.

Retrieves relevant complaint chunks from the vector store, builds a
context-aware prompt, and generates answers using a local HuggingFace
model (google/flan-t5-base) or the OpenAI API.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from src.embedder import ComplaintEmbedder
from src.vector_store import ChromaVectorStore, FAISSVectorStore, RetrievalResult

PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. Use the following retrieved complaint excerpts to formulate your answer. If the context doesn't contain the answer, state that you don't have enough information.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievalResult]
    prompt: str


class RAGPipeline:
    """
    End-to-end RAG pipeline: embed query -> retrieve chunks -> generate answer.

    Parameters
    ----------
    vector_store_dir : str
        Path to the vector store directory (contains chroma_db/ subfolder).
    store_type : str
        'chroma' or 'faiss'.
    llm_backend : str
        'huggingface' for local flan-t5-base, 'openai' for OpenAI API.
    top_k : int
        Number of chunks to retrieve per query.
    """

    def __init__(
        self,
        vector_store_dir: str = 'vector_store',
        store_type: str = 'chroma',
        llm_backend: str = 'huggingface',
        top_k: int = 5,
    ) -> None:
        self.top_k = top_k
        self.llm_backend = llm_backend
        self._embedder = ComplaintEmbedder()
        self._generator = None

        if store_type == 'chroma':
            chroma_dir = os.path.join(vector_store_dir, 'chroma_db')
            self._store = ChromaVectorStore(persist_dir=chroma_dir)
        else:
            faiss_dir = os.path.join(vector_store_dir, 'faiss_index')
            self._store = FAISSVectorStore(persist_dir=faiss_dir)
            self._store.load()

    def _get_generator(self):
        if self._generator is not None:
            return self._generator

        if self.llm_backend == 'openai':
            from openai import OpenAI
            self._generator = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        elif self.llm_backend == 'huggingface':
            from transformers import pipeline as hf_pipeline
            self._generator = hf_pipeline(
                'text2text-generation',
                model='google/flan-t5-small',
                max_new_tokens=256,
                do_sample=False,
            )
        else:
            self._generator = 'extractive'
        return self._generator

    def retrieve(
        self,
        question: str,
        product_category: Optional[str] = None,
    ) -> list[RetrievalResult]:
        query_embedding = self._embedder.embed_query(question)
        return self._store.query(
            query_embedding=query_embedding,
            n_results=self.top_k,
            product_category=product_category,
        )

    def build_prompt(self, question: str, sources: list[RetrievalResult]) -> str:
        context_parts = []
        for i, src in enumerate(sources, 1):
            meta_info = f"[Complaint {src.complaint_id} | {src.product_category} | {src.issue}]"
            context_parts.append(f"Source {i} {meta_info}:\n{src.chunk_text}")
        context = '\n\n'.join(context_parts)
        return PROMPT_TEMPLATE.format(context=context, question=question)

    def _extractive_answer(self, sources: list[RetrievalResult], question: str) -> str:
        if not sources:
            return "I don't have enough information to answer this question."
        categories = {}
        issues = {}
        for src in sources:
            cat = src.product_category
            categories[cat] = categories.get(cat, 0) + 1
            if src.issue:
                issues[src.issue] = issues.get(src.issue, 0) + 1

        top_issues = sorted(issues.items(), key=lambda x: -x[1])[:3]
        top_cat = sorted(categories.items(), key=lambda x: -x[1])

        parts = [f"Based on {len(sources)} relevant complaint excerpts"]
        if top_cat:
            cats = ', '.join(f"{c} ({n})" for c, n in top_cat)
            parts[0] += f" across categories: {cats}."
        else:
            parts[0] += "."

        if top_issues:
            issue_str = '; '.join(f"{iss} ({cnt} mentions)" for iss, cnt in top_issues)
            parts.append(f"Key issues identified: {issue_str}.")

        snippets = []
        for src in sources[:3]:
            text = src.chunk_text[:200].strip()
            if text:
                snippets.append(f'- "{text}..."')
        if snippets:
            parts.append("Representative excerpts:\n" + '\n'.join(snippets))

        return '\n\n'.join(parts)

    def generate(self, prompt: str, sources: list[RetrievalResult] | None = None,
                 question: str = '') -> str:
        gen = self._get_generator()

        if self.llm_backend == 'openai':
            response = gen.chat.completions.create(
                model='gpt-3.5-turbo',
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.2,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()
        elif self.llm_backend == 'huggingface':
            result = gen(prompt, max_new_tokens=256)
            return result[0]['generated_text'].strip()
        else:
            return self._extractive_answer(sources or [], question)

    def query(
        self,
        question: str,
        product_category: Optional[str] = None,
    ) -> RAGResponse:
        sources = self.retrieve(question, product_category=product_category)
        prompt = self.build_prompt(question, sources)
        answer = self.generate(prompt, sources=sources, question=question)
        return RAGResponse(answer=answer, sources=sources, prompt=prompt)
