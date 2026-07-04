import faiss
import numpy as np


def build_faiss_index(embeddings):

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    faiss.normalize_L2(
        embeddings
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    return index