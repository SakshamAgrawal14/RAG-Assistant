import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.insert(
    0,
    PROJECT_ROOT
)

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

from src.pipeline import build_pipeline
from src.answer_generator import create_client

from langgraph_impl.graph import build_graph


pipeline = build_pipeline([
    "Data/attention_is_all_you_need.pdf",
    "Data/bert.pdf",
    "Data/rag.pdf"
])

client = create_client(API_KEY)

graph = build_graph(
    pipeline,
    client
)

graph.get_graph().draw_mermaid_png(
    output_file_path="langgraph_workflow.png"
)

state = {
    "query": "What is masked language modeling?",
    "results": [],
    "answer": "",
    "verified": False,
    "retrieval_k": 20,
    "retries": 0
}

final_state = graph.invoke(state)

print("\nRETRIES")
print("-" * 80)
print(final_state["retries"])

print("=" * 80)
print("LANGGRAPH RAG")
print("=" * 80)

print("\nQUESTION")
print("-" * 80)
print(state["query"])

print("\nVERIFICATION")
print("-" * 80)
print("PASSED" if final_state["verified"] else "FAILED")

print("\nFINAL ANSWER")
print("-" * 80)
print(final_state["answer"])