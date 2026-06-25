"""
scripts/preprocess.py
Standalone preprocessing script: extract CSV from zip, filter to target
products, clean narratives, and save filtered_complaints.csv.
"""
from __future__ import annotations

import os
import re
import sys
import zipfile

import pandas as pd

PRODUCT_MAPPING = {
    'credit card': 'Credit Card',
    'credit card or prepaid card': 'Credit Card',
    'personal loan': 'Personal Loan',
    'consumer loan': 'Personal Loan',
    'payday loan': 'Personal Loan',
    'payday loan, title loan, or personal loan': 'Personal Loan',
    'savings account': 'Savings Account',
    'checking or savings account': 'Savings Account',
    'bank account or service': 'Savings Account',
    'money transfer': 'Money Transfer',
    'money transfers': 'Money Transfer',
    'money transfer, virtual currency, or money service': 'Money Transfer',
    'prepaid card': 'Money Transfer',
    'virtual currency': 'Money Transfer',
}

BOILERPLATE_PATTERNS = [
    r'i am writing to (file|submit|make) a (formal )?complaint',
    r'to whom it may concern[,:]?',
    r'dear (sir|madam|consumer financial protection bureau|cfpb)[,:]?',
    r'i am filing this complaint',
    r'this is a complaint (about|regarding)',
    r'i would like to (file|submit|bring) a complaint',
    r"i'm writing (to complain|about)",
]


def clean_narrative(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.lower()
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bx{2,}\b', '', text)
    text = re.sub(r'\d{1,2}/x{2,4}/\d{2,4}', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-z0-9\s.,;!?\'"-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main(zip_path: str, output_path: str) -> None:
    raw_csv = os.path.join(os.path.dirname(output_path), '..', 'raw', 'complaints.csv')
    os.makedirs(os.path.dirname(raw_csv), exist_ok=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not os.path.exists(raw_csv):
        print(f'Extracting {zip_path} ...')
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(os.path.dirname(raw_csv))
        print(f'Extracted → {raw_csv}')

    USE_COLS = [
        'Complaint ID', 'Product', 'Consumer complaint narrative',
        'Issue', 'Sub-issue', 'Company', 'State', 'Date received',
    ]

    print('Loading dataset in chunks ...')
    frames = []
    total = 0
    for chunk in pd.read_csv(raw_csv, usecols=USE_COLS, chunksize=100_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')
        total += len(chunk)

        chunk['product_category'] = chunk['product'].str.lower().str.strip().map(PRODUCT_MAPPING)
        has_narrative = chunk['consumer_complaint_narrative'].notna() & (chunk['consumer_complaint_narrative'].str.strip() != '')
        mask = chunk['product_category'].notna() & has_narrative
        filtered = chunk[mask].copy()

        if len(filtered):
            filtered['cleaned_narrative'] = filtered['consumer_complaint_narrative'].apply(clean_narrative)
            filtered = filtered[filtered['cleaned_narrative'].str.len() >= 10]
            frames.append(filtered)

        print(f'  Processed {total:,} rows, kept {sum(len(f) for f in frames):,} so far')

    df_filtered = pd.concat(frames, ignore_index=True)
    print(f'Filtered to {len(df_filtered):,} records (from {total:,})')
    print(df_filtered['product_category'].value_counts().to_string())

    keep_cols = ['complaint_id', 'product', 'product_category',
                 'consumer_complaint_narrative', 'cleaned_narrative',
                 'issue', 'sub_issue', 'company', 'state', 'date_received']
    keep_cols = [c for c in keep_cols if c in df_filtered.columns]
    df_out = df_filtered[keep_cols].reset_index(drop=True)
    df_out.to_csv(output_path, index=False)
    print(f'Saved {len(df_out):,} records → {output_path}')


if __name__ == '__main__':
    zip_path = sys.argv[1] if len(sys.argv) > 1 else '/mnt/b/10Academy/Week7/complaints.csv.zip'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'data/processed/filtered_complaints.csv'
    main(zip_path, output_path)
