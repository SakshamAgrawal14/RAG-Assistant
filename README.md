# 📚 Multi-Document RAG Assistant

A Retrieval-Augmented Generation (RAG) assistant capable of answering questions from one or more PDF documents using semantic search, FAISS vector retrieval, CrossEncoder reranking, and Google Gemini.

Users can upload their own PDFs through a Streamlit interface and receive grounded answers with source citations.

---

## Features

- 📄 Upload one or more PDF documents
- 🔍 Semantic search using Sentence Transformers
- ⚡ Fast vector retrieval with FAISS
- 🎯 CrossEncoder reranking for improved relevance
- 🤖 Answer generation using Gemini 2.5 Flash
- 📚 Expandable source chunks for transparency
- 📊 Multi-document retrieval support
- 🖥️ Interactive Streamlit interface
- 📈 Retrieval evaluation using Hit@5, Recall@5 and Precision@5

---

## Architecture

```
               PDF Upload
                    │
                    ▼
            Text Extraction
                    │
                    ▼
               Chunking
                    │
                    ▼
          Sentence Embeddings
                    │
                    ▼
               FAISS Index
                    │
                    ▼
          Top-k Chunk Retrieval
                    │
                    ▼
       CrossEncoder Reranking
                    │
                    ▼
          Relevant Context
                    │
                    ▼
         Gemini 2.5 Flash LLM
                    │
                    ▼
        Answer + Source Citations
```

---

## Evaluation

Retrieval performance was evaluated on an automatically generated benchmark dataset.

| Method | Hit@5 | Recall@5 | Precision@5 |
|---------|------:|---------:|------------:|
| FAISS | **0.912** | **0.659** | **0.294** |
| FAISS + CrossEncoder | **0.941** | **0.752** | **0.335** |

The CrossEncoder reranker consistently improved retrieval quality across all evaluation metrics.

---

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- Sentence Transformers
- FAISS
- CrossEncoder (MS MARCO MiniLM)
- Google Gemini 2.5 Flash
- LangChain Text Splitters

---

## Project Structure

```
RAG-Assistant/
│
├── Data/
├── evaluation/
├── notebooks/
├── src/
│   ├── answer_generator.py
│   ├── chunker.py
│   ├── document_loader.py
│   ├── embedder.py
│   ├── indexer.py
│   ├── pipeline.py
│   ├── reranker.py
│   └── retriever.py
│
├── streamlit_app.py
├── requirements.txt
├── .env.example
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository.

```bash
git clone <repository-url>
cd RAG-Assistant
```

Install the dependencies.

```bash
pip install -r requirements.txt
```

Create a `.env` file.

```text
GEMINI_API_KEY=YOUR_API_KEY
```

Run the application.

```bash
streamlit run streamlit_app.py
```

---

## Usage

1. Upload one or more PDF documents.
2. Ask a question about the uploaded documents.
3. View the generated answer.
4. Inspect the retrieved source chunks for transparency.

---

## Acknowledgements

This project was built to explore Retrieval-Augmented Generation from first principles. Instead of relying on high-level frameworks, the retrieval pipeline, reranking workflow and evaluation methodology were implemented manually before exploring framework-based abstractions.