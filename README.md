# RAG Complaint Chatbot — CrediTrust Financial

A Retrieval-Augmented Generation (RAG) system that transforms raw CFPB customer complaint data into actionable insights for internal product, support, and compliance teams.

## Business Context

CrediTrust Financial receives thousands of complaints per month across four product lines. This tool lets non-technical stakeholders ask plain-English questions (e.g., _"Why are customers unhappy with Credit Cards?"_) and receive synthesized, evidence-backed answers in seconds.

**Target products:** Credit Cards · Personal Loans · Savings Accounts · Money Transfers

---

## Project Structure

```
rag-complaint-chatbot/
├── .vscode/settings.json           # Editor config
├── .github/workflows/
│   └── unittests.yml               # CI pipeline
├── data/
│   ├── raw/                        # Place complaints.csv here
│   └── processed/                  # Filtered & cleaned outputs
├── vector_store/                   # Persisted FAISS/ChromaDB index
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb  # Task 1 — EDA & preprocessing
│   └── 02_chunking_embedding.ipynb # Task 2 — Chunking, embedding & indexing
├── src/                            # Reusable source modules
├── tests/                          # Unit tests
├── app.py                          # Gradio/Streamlit UI (Task 4)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-org>/rag-complaint-chatbot.git
cd rag-complaint-chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the dataset

Download the full CFPB complaint dataset (CSV) from:  
https://www.consumerfinance.gov/data-research/consumer-complaints/#download-the-data

Place it at:

```
data/raw/complaints.csv
```

---

## Tasks

### Task 1 — EDA & Preprocessing

```bash
jupyter lab notebooks/01_eda_preprocessing.ipynb
```

Performs EDA, filters to the four target products, cleans narratives, and saves:

- `data/processed/filtered_complaints.csv`
- Visualisation PNGs in `data/processed/`

### Task 2 — Chunking, Embedding & Vector Store

```bash
jupyter lab notebooks/02_chunking_embedding.ipynb
```

Builds a stratified sample (~10K–15K complaints), chunks narratives, generates embeddings with `all-MiniLM-L6-v2`, and persists the vector store in `vector_store/`.

### Tasks 3 & 4 — RAG Pipeline & UI

Uses the pre-built ChromaDB index (or FAISS from Task 2) to power a retrieval + generation pipeline served via Gradio/Streamlit:

```bash
python app.py
```

---

## Running Tests

```bash
pytest tests/ -v
```

CI runs automatically on every push and pull request via GitHub Actions.

---

## Key Design Decisions

| Decision        | Choice                 | Rationale                                         |
| --------------- | ---------------------- | ------------------------------------------------- |
| Embedding model | `all-MiniLM-L6-v2`     | Strong semantic quality, 384-dim, fast inference  |
| Vector store    | ChromaDB / FAISS       | ChromaDB for ease; FAISS for performance at scale |
| Chunk size      | 500 chars / 50 overlap | Balances context richness and retrieval precision |
| UI framework    | Gradio                 | Rapid prototyping, shareable links                |

---

## Deliverables

- [ ] Task 1: EDA notebook + `filtered_complaints.csv`
- [ ] Task 2: Chunking/embedding script + persisted vector store
- [ ] Task 3: RAG pipeline (retriever + LLM generator)
- [ ] Task 4: Interactive Gradio/Streamlit UI
- [ ] Final report (Medium blog post)

---

## Team

Built as part of 10 Academy Week 7 — _Intelligent Complaint Analysis for Financial Services_.
