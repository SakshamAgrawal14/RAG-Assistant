from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


def chunk_document(
    text,
    source_file,
    chunk_size=500,
    chunk_overlap=100
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    raw_chunks = splitter.split_text(text)

    chunks = []

    for idx, chunk_text in enumerate(raw_chunks):

        chunks.append(
            {
                "document": os.path.basename(source_file),
                "chunk_id": idx,
                "text": chunk_text
            }
        )

    return chunks