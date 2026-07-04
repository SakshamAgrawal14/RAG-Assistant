def retrieve_chunks(query,
                    retrieval_k=10,
                    final_k=5):

    query_embedding = model.encode(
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
        [query, chunk]
        for chunk in candidate_chunks
    ]

    rerank_scores = reranker.predict(
        pairs
    )

    ranked = sorted(
        zip(
            candidate_ids,
            candidate_chunks,
            rerank_scores
        ),
        key=lambda x: x[2],
        reverse=True
    )

    return ranked[:final_k]