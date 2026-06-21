"""
tests/test_chunker.py
Unit tests for src/chunker.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import pytest
from src.chunker import ComplaintChunker, TextChunk


# ---------------------------------------------------------------------------
# ComplaintChunker.chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def setup_method(self):
        self.chunker = ComplaintChunker(chunk_size=100, chunk_overlap=10)

    def test_returns_list(self):
        result = self.chunker.chunk_text('Hello world.')
        assert isinstance(result, list)

    def test_short_text_single_chunk(self):
        text = 'Short complaint.'
        result = self.chunker.chunk_text(text)
        assert len(result) == 1
        assert result[0] == text

    def test_long_text_multiple_chunks(self):
        text = 'word ' * 100  # ~500 chars, well above chunk_size=100
        result = self.chunker.chunk_text(text)
        assert len(result) > 1

    def test_each_chunk_within_size(self):
        text = 'a' * 1000
        result = self.chunker.chunk_text(text)
        # Each chunk must be ≤ chunk_size + small splitter tolerance
        for chunk in result:
            assert len(chunk) <= 150  # generous upper bound

    def test_empty_string_returns_empty(self):
        assert self.chunker.chunk_text('') == []

    def test_whitespace_only_returns_empty(self):
        assert self.chunker.chunk_text('   \n  ') == []

    def test_non_string_returns_empty(self):
        assert self.chunker.chunk_text(None) == []


# ---------------------------------------------------------------------------
# ComplaintChunker.chunk_dataframe
# ---------------------------------------------------------------------------

class TestChunkDataFrame:
    def setup_method(self):
        self.chunker = ComplaintChunker(chunk_size=200, chunk_overlap=20)
        self.df = pd.DataFrame([
            {
                'complaint_id'    : 'C001',
                'cleaned_narrative': 'This is a short complaint about billing.',
                'product_category': 'Credit Card',
                'product'         : 'Visa',
                'issue'           : 'Billing dispute',
                'sub_issue'       : '',
                'company'         : 'Bank A',
                'state'           : 'CA',
                'date_received'   : '2023-01-01',
            },
            {
                'complaint_id'    : 'C002',
                'cleaned_narrative': ('fraud ' * 80).strip(),  # long enough for multiple chunks
                'product_category': 'Personal Loan',
                'product'         : 'Personal loan',
                'issue'           : 'Fraud',
                'sub_issue'       : '',
                'company'         : 'Bank B',
                'state'           : 'TX',
                'date_received'   : '2023-01-02',
            },
        ])

    def test_returns_dataframe(self):
        result = self.chunker.chunk_dataframe(self.df)
        assert isinstance(result, pd.DataFrame)

    def test_output_has_required_columns(self):
        result = self.chunker.chunk_dataframe(self.df)
        required = {'chunk_id', 'complaint_id', 'chunk_index', 'total_chunks',
                    'chunk_text', 'product_category'}
        assert required.issubset(set(result.columns))

    def test_chunk_ids_are_unique(self):
        result = self.chunker.chunk_dataframe(self.df)
        assert result['chunk_id'].nunique() == len(result)

    def test_chunk_index_starts_at_zero(self):
        result = self.chunker.chunk_dataframe(self.df)
        assert result['chunk_index'].min() == 0

    def test_product_category_preserved(self):
        result = self.chunker.chunk_dataframe(self.df)
        cc_chunks = result[result['complaint_id'] == 'C001']
        assert (cc_chunks['product_category'] == 'Credit Card').all()

    def test_empty_narrative_skipped(self):
        df = pd.DataFrame([{
            'complaint_id'    : 'C003',
            'cleaned_narrative': '',
            'product_category': 'Savings Account',
        }])
        result = self.chunker.chunk_dataframe(df)
        assert len(result) == 0

    def test_missing_optional_columns_handled(self):
        df_minimal = pd.DataFrame([{
            'complaint_id'    : 'C004',
            'cleaned_narrative': 'Some complaint text.',
            'product_category': 'Money Transfer',
        }])
        result = self.chunker.chunk_dataframe(df_minimal)
        assert len(result) >= 1
