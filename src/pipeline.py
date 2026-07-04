from src.document_loader import load_pdf
from src.chunker import chunk_document
from src.embedder import (
    load_embedding_model,
    embed_chunks
)
from src.indexer import (
    build_faiss_index
)
from src.reranker import (
    load_reranker
)


def build_pipeline(pdf_paths):

    all_chunks = []

    for pdf_path in pdf_paths:

        text = load_pdf(pdf_path)

        chunks = chunk_document(
            text,
            pdf_path
        )

        all_chunks.extend(chunks)

    embedding_model = load_embedding_model()

    embeddings = embed_chunks(
        all_chunks,
        embedding_model
    )

    index = build_faiss_index(
        embeddings
    )

    reranker = load_reranker()

    return {
        "chunks": all_chunks,
        "embedding_model": embedding_model,
        "index": index,
        "reranker": reranker
    }