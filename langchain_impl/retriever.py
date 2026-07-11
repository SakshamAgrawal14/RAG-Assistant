from sentence_transformers import CrossEncoder


def retrieve_chunks(
    query,
    retriever,
    reranker
):

    docs = retriever.invoke(query)

    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(
        pairs
    )

    results = []

    for doc, score in zip(
        docs,
        scores
    ):

        results.append({

            "document":
                doc.metadata.get(
                    "source",
                    "Unknown"
                ),

            "chunk_id":
                doc.metadata.get(
                    "page",
                    -1
                ),

            "text":
                doc.page_content,

            "score":
                float(score)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:5]