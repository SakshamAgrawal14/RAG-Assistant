print("graph.py imported")

from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from .nodes import (
    retrieve_node,
    generate_node,
    verify_node,
    retrieve_more_node,
    should_retry
)


class GraphState(TypedDict):

    query: str

    results: list

    answer: str

    verified: bool

    retrieval_k: int

    retries: int


def build_graph(
    pipeline,
    client
):

    workflow = StateGraph(
        GraphState
    )

    workflow.add_node(
        "retrieve",
        retrieve_node(
            pipeline
        )
    )

    workflow.add_node(
        "generate",
        generate_node(
            client
        )
    )

    workflow.add_node(
        "verify",
        verify_node(
            client
        )
    )

    workflow.add_node(
        "retrieve_more",
        retrieve_more_node(
            pipeline
        )
    )

    workflow.add_edge(
        START,
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "generate"
    )

    workflow.add_edge(
        "generate",
        "verify"
    )

    workflow.add_conditional_edges(
        "verify",
        should_retry,
        {
            "retry": "retrieve_more",
            "end": END
        }
    )

    workflow.add_edge(
        "retrieve_more",
        "generate"
    )

    return workflow.compile()