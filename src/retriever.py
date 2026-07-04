import faiss


def retrieve_chunks(
    query,
    chunks,
    embedding_model,
    index,
    reranker,
    retrieval_k=20,
    final_k=5
):

    query_embedding = embedding_model.encode(
        [query]
    ).astype("float32")

    faiss.normalize_L2(
        query_embedding
    )

    scores, indices = index.search(
        query_embedding,
        retrieval_k
    )

    candidate_ids = indices[0].tolist()

    candidate_chunks = [
        chunks[i]
        for i in candidate_ids
    ]

    pairs = [
        [query, chunk["text"]]
        for chunk in candidate_chunks
    ]

    rerank_scores = reranker.predict(
        pairs
    )

    ranked = sorted(
        zip(
            candidate_chunks,
            rerank_scores
        ),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for chunk, score in ranked[:final_k]:

        results.append(
            {
                "document": chunk["document"],
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "text": chunk["text"]
            }
        )

    return results