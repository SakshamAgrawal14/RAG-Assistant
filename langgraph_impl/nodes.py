from src.retriever import retrieve_chunks
from src.answer_generator import generate_answer

from .utils import verify_answer
# print("nodes.py loaded")

def _retrieve(pipeline, state):

    results = retrieve_chunks(
        query=state["query"],
        chunks=pipeline["chunks"],
        embedding_model=pipeline["embedding_model"],
        index=pipeline["index"],
        reranker=pipeline["reranker"],
        retrieval_k=state["retrieval_k"]
    )

    return {
        "results": results
    }


def retrieve_node(pipeline):

    def node(state):

        return _retrieve(
            pipeline,
            state
        )

    return node


def retrieve_more_node(pipeline):

    def node(state):

        state["retrieval_k"] += 20
        state["retries"] += 1

        return _retrieve(
            pipeline,
            state
        )

    return node


def generate_node(client):

    def node(state):

        answer = generate_answer(
            query=state["query"],
            retrieved_chunks=state["results"],
            client=client
        )

        return {
            "answer": answer
        }

    return node


def verify_node(client):

    def node(state):

        decision = verify_answer(
            query=state["query"],
            answer=state["answer"],
            retrieved_chunks=state["results"],
            client=client
        )

        return {
            "verified": decision == "YES"
        }

    return node


def should_retry(state):

    if state["verified"]:

        return "end"

    if state["retries"] >= 1:

        return "end"

    return "retry"