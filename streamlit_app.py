import streamlit as st

from src.pipeline import build_pipeline
from src.retriever import retrieve_chunks
from src.answer_generator import (
    create_client,
    generate_answer
)
import tempfile

from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚"
)

st.title("📚 PDF RAG Assistant")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if "uploaded_pipeline" not in st.session_state:
    st.session_state.uploaded_pipeline = None

if "uploaded_file_names" not in st.session_state:
    st.session_state.uploaded_file_names = None

# Build default pipeline once
@st.cache_resource
def load_pipeline():

    print("Building default pipeline...")

    return build_pipeline([
        "Data/attention_is_all_you_need.pdf",
        "Data/bert.pdf",
        "Data/rag.pdf"
    ])


# Build uploaded pipeline once per unique upload
@st.cache_resource
def build_uploaded_pipeline(pdf_paths):

    print("Building uploaded pipeline...")

    return build_pipeline(
        list(pdf_paths)
    )


if uploaded_files:

    current_names = tuple(
        file.name
        for file in uploaded_files
    )

    if (
        st.session_state.uploaded_pipeline is None
        or
        st.session_state.uploaded_file_names
        != current_names
    ):

        print("Building uploaded pipeline...")

        pdf_paths = []

        for uploaded_file in uploaded_files:

            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            )

            temp_file.write(
                uploaded_file.getbuffer()
            )

            temp_file.close()

            pdf_paths.append(
                temp_file.name
            )

        st.session_state.uploaded_pipeline = (
            build_pipeline(pdf_paths)
        )

        st.session_state.uploaded_file_names = (
            current_names
        )

    st.sidebar.success(
        "Using cached uploaded pipeline"
    )

    pipeline = (
        st.session_state.uploaded_pipeline
    )

else:

    pipeline = load_pipeline()

client = create_client(API_KEY)

st.sidebar.title("📊 System Information")

st.sidebar.metric(
    "Documents",
    len(
        set(
            chunk["document"]
            for chunk in pipeline["chunks"]
        )
    )
)

st.sidebar.metric(
    "Chunks",
    len(pipeline["chunks"])
)

st.sidebar.divider()

st.sidebar.write("**Embedding Model**")
st.sidebar.code("all-MiniLM-L6-v2")

st.sidebar.write("**Retriever**")
st.sidebar.code("FAISS")

st.sidebar.write("**Reranker**")
st.sidebar.code("cross-encoder/ms-marco-MiniLM-L-6-v2")

st.sidebar.write("**LLM**")
st.sidebar.code("Gemini 2.5 Flash")

query = st.text_input(
    "Ask a question"
)

if query:

    with st.spinner("Searching documents..."):

        results = retrieve_chunks(
            query=query,
            chunks=pipeline["chunks"],
            embedding_model=pipeline["embedding_model"],
            index=pipeline["index"],
            reranker=pipeline["reranker"],
            retrieval_k=20
        )

        answer = generate_answer(
            query=query,
            retrieved_chunks=results,
            client=client
        )

    st.subheader("Answer")

    st.write(answer)


    st.subheader("Sources")

    for result in results:

        with st.expander(
            f"📄 {result['document']} | Chunk {result['chunk_id']}"
        ):
            st.write(result["text"])