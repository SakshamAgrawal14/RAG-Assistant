from sentence_transformers import CrossEncoder


def load_reranker():

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    return reranker