# 📚 PDF RAG Assistant

A Retrieval-Augmented Generation (RAG) system built from scratch using FAISS, Sentence Transformers, CrossEncoder reranking, and Google's Gemini API. The project also includes equivalent implementations using LangChain and LangGraph to compare manual, framework-based, and agentic RAG workflows.

---

## Features

- Multi-document PDF ingestion
- Automatic document chunking
- Semantic retrieval using MiniLM embeddings
- FAISS vector search
- CrossEncoder reranking
- Answer generation with Gemini 2.5 Flash
- Upload custom PDF documents through a Streamlit interface
- Cached pipeline for faster repeated queries
- LangChain implementation
- LangGraph agentic workflow with answer verification and retry

---

## Repository Structure

```
.
├── src/                # Custom RAG implementation
├── langchain_impl/     # LangChain implementation
├── langgraph_impl/     # LangGraph implementation
├── evaluation/         # Retrieval evaluation dataset
├── Data/               # Sample research papers
├── streamlit_app.py    # Streamlit application
├── requirements.txt
└── README.md
```

---

## Custom RAG Pipeline

```
PDFs
   │
   ▼
Chunking
   │
   ▼
MiniLM Embeddings
   │
   ▼
FAISS Retrieval
   │
   ▼
CrossEncoder Reranking
   │
   ▼
Gemini 2.5 Flash
```

---

## LangChain Implementation

The repository also contains an equivalent implementation built using LangChain abstractions, including:

- PyMuPDFLoader
- RecursiveCharacterTextSplitter
- HuggingFaceEmbeddings
- FAISS VectorStore

This demonstrates how the same retrieval pipeline can be implemented using framework components while keeping the underlying retrieval models unchanged.

---

## LangGraph Implementation

The LangGraph version extends the pipeline with a verification step.

```
Retrieve
    │
    ▼
Generate Answer
    │
    ▼
Verify Answer
    │
 ┌──┴──┐
 │     │
Pass  Retry
 │     │
 ▼     ▼
 End Retrieve More
          │
          ▼
      Generate Again
```

The graph performs one additional retrieval if the generated answer is not sufficiently supported by the retrieved context.

---

## Installation

```bash
git clone https://github.com/SakshamAgrawal14/RAG-Assistant.git

cd RAG-Assistant

pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_api_key_here
```

---

## Run

### Streamlit App

```bash
streamlit run streamlit_app.py
```

### LangChain Implementation

```bash
py -3.13 -m langchain_impl.app
```

### LangGraph Implementation

```bash
py -3.13 -m langgraph_impl.app
```

---