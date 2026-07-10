import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from dotenv import load_dotenv
import os

from pipeline import build_pipeline
from retriever import retrieve_chunks

from src.answer_generator import (
    create_client,
    generate_answer
)

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

pipeline = build_pipeline([
    "Data/attention_is_all_you_need.pdf",
    "Data/bert.pdf",
    "Data/rag.pdf"
])

query = input("Question: ")

results = retrieve_chunks(
    query=query,
    retriever=pipeline["retriever"],
    reranker=pipeline["reranker"]
)

client = create_client(API_KEY)

answer = generate_answer(
    query=query,
    retrieved_chunks=results,
    client=client
)

print("\nANSWER\n")
print(answer)

print("\nSOURCES\n")

for result in results:

    print("=" * 80)

    print(result["document"])
    print("Score:", round(result["score"], 3))
    print()

    print(result["text"][:500])