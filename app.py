"""
app.py — Gradio RAG chatbot interface for CrediTrust complaint analysis.

Run:
    python app.py
Then open http://localhost:7860 in your browser.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import gradio as gr

from src.rag_pipeline import RAGPipeline

PRODUCT_CATEGORIES = ['All', 'Credit Card', 'Savings Account', 'Money Transfer', 'Personal Loan']

EXAMPLE_QUESTIONS = [
    ["What are the most common complaints about credit cards?", "Credit Card"],
    ["Are there complaints about hidden fees on savings accounts?", "Savings Account"],
    ["What problems do people report with money transfers?", "Money Transfer"],
    ["What issues do borrowers face with personal loan repayment?", "Personal Loan"],
    ["How do customers describe issues with unauthorized transactions?", "All"],
]


def create_app(vector_store_dir: str = 'vector_store') -> gr.Blocks:
    backend = 'openai' if os.getenv('OPENAI_API_KEY') else 'extractive'
    rag = RAGPipeline(
        vector_store_dir=vector_store_dir,
        store_type='chroma',
        llm_backend=backend,
        top_k=5,
    )

    def answer_question(question: str, category: str) -> tuple[str, str]:
        if not question.strip():
            return 'Please enter a question.', ''

        product_filter = None if category == 'All' else category
        response = rag.query(question, product_category=product_filter)

        source_parts = []
        for i, src in enumerate(response.sources, 1):
            source_parts.append(
                f"### Source {i} — Similarity: {src.score:.4f}\n"
                f"| Field | Value |\n"
                f"|-------|-------|\n"
                f"| Product | {src.product_category} |\n"
                f"| Issue | {src.issue} |\n"
                f"| Complaint ID | {src.complaint_id} |\n\n"
                f"> {src.chunk_text[:400]}{'...' if len(src.chunk_text) > 400 else ''}\n"
            )
        sources_md = '\n---\n'.join(source_parts) if source_parts else '_No sources found._'
        return response.answer, sources_md

    with gr.Blocks(title='CrediTrust Complaint Analyst') as app:
        gr.Markdown(
            "# CrediTrust Complaint Analyst\n"
            "Ask questions about customer complaints across **Credit Cards**, "
            "**Savings Accounts**, **Money Transfers**, and **Personal Loans**.\n\n"
            "The system retrieves relevant complaint excerpts from a vector store "
            "of 36,000+ chunks and generates an answer based on the evidence."
        )

        with gr.Row():
            with gr.Column(scale=3):
                question_input = gr.Textbox(
                    label='Your Question',
                    placeholder='e.g., What are the most common credit card complaints?',
                    lines=2,
                )
            with gr.Column(scale=1):
                category_dropdown = gr.Dropdown(
                    choices=PRODUCT_CATEGORIES,
                    value='All',
                    label='Filter by Product Category',
                )

        with gr.Row():
            submit_btn = gr.Button('Ask', variant='primary', scale=2)
            clear_btn = gr.Button('Clear', variant='secondary', scale=1)

        answer_output = gr.Textbox(
            label='Answer',
            lines=8,
            interactive=False,
        )

        with gr.Accordion('Retrieved Sources (click to expand)', open=False):
            sources_output = gr.Markdown(value='_Ask a question to see sources._')

        gr.Markdown("### Try an example question")
        examples = gr.Examples(
            examples=EXAMPLE_QUESTIONS,
            inputs=[question_input, category_dropdown],
            label='',
        )

        submit_btn.click(
            fn=answer_question,
            inputs=[question_input, category_dropdown],
            outputs=[answer_output, sources_output],
        )
        question_input.submit(
            fn=answer_question,
            inputs=[question_input, category_dropdown],
            outputs=[answer_output, sources_output],
        )
        clear_btn.click(
            fn=lambda: ('', 'All', '', '_Ask a question to see sources._'),
            inputs=[],
            outputs=[question_input, category_dropdown, answer_output, sources_output],
        )

    return app


if __name__ == '__main__':
    app = create_app()
    app.launch(server_name='0.0.0.0', server_port=7860, share=False,
               theme=gr.themes.Soft())
