"""
tests/test_rag_pipeline.py
Unit tests for the RAG pipeline module.
"""
from __future__ import annotations

import pytest

from src.rag_pipeline import PROMPT_TEMPLATE, RAGPipeline, RAGResponse
from src.vector_store import RetrievalResult


class TestBuildPrompt:
    def _make_source(self, text='test chunk', complaint_id='C001',
                     category='Credit Card', issue='Billing', score=0.9):
        return RetrievalResult(
            chunk_text=text,
            score=score,
            complaint_id=complaint_id,
            product_category=category,
            issue=issue,
            chunk_index=0,
            metadata={},
        )

    def test_prompt_contains_question(self):
        rag = RAGPipeline.__new__(RAGPipeline)
        question = 'What are credit card complaints about?'
        sources = [self._make_source()]
        prompt = rag.build_prompt(question, sources)
        assert question in prompt

    def test_prompt_contains_context(self):
        rag = RAGPipeline.__new__(RAGPipeline)
        sources = [self._make_source(text='billing dispute chunk')]
        prompt = rag.build_prompt('test?', sources)
        assert 'billing dispute chunk' in prompt

    def test_prompt_contains_metadata(self):
        rag = RAGPipeline.__new__(RAGPipeline)
        sources = [self._make_source(complaint_id='C999', category='Money Transfer')]
        prompt = rag.build_prompt('test?', sources)
        assert 'C999' in prompt
        assert 'Money Transfer' in prompt

    def test_prompt_multiple_sources(self):
        rag = RAGPipeline.__new__(RAGPipeline)
        sources = [
            self._make_source(text='first chunk'),
            self._make_source(text='second chunk'),
        ]
        prompt = rag.build_prompt('test?', sources)
        assert 'Source 1' in prompt
        assert 'Source 2' in prompt
        assert 'first chunk' in prompt
        assert 'second chunk' in prompt

    def test_prompt_uses_template(self):
        rag = RAGPipeline.__new__(RAGPipeline)
        sources = [self._make_source()]
        prompt = rag.build_prompt('test?', sources)
        assert 'financial analyst assistant' in prompt.lower()
        assert 'CrediTrust' in prompt


class TestPromptTemplate:
    def test_template_has_placeholders(self):
        assert '{context}' in PROMPT_TEMPLATE
        assert '{question}' in PROMPT_TEMPLATE

    def test_template_instructs_analyst_role(self):
        assert 'financial analyst' in PROMPT_TEMPLATE.lower()

    def test_template_instructs_context_use(self):
        assert 'context' in PROMPT_TEMPLATE.lower()

    def test_template_handles_no_answer(self):
        assert "don't have enough information" in PROMPT_TEMPLATE.lower()


class TestRAGResponse:
    def test_response_fields(self):
        source = RetrievalResult(
            chunk_text='test', score=0.9, complaint_id='C001',
            product_category='Credit Card', issue='Billing',
            chunk_index=0, metadata={},
        )
        resp = RAGResponse(answer='test answer', sources=[source], prompt='test prompt')
        assert resp.answer == 'test answer'
        assert len(resp.sources) == 1
        assert resp.prompt == 'test prompt'
