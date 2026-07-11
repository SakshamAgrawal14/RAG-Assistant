from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from sentence_transformers import CrossEncoder


def build_pipeline(pdf_paths):

    documents = []

    for pdf in pdf_paths:

        loader = PyMuPDFLoader(pdf)

        documents.extend(
            loader.load()
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(
        documents
    )

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embedding_model
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 20
        }
    )

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    return {
        "retriever": retriever,
        "reranker": reranker
    }