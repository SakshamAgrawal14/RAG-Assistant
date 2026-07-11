from google import genai


def verify_answer(
    query,
    answer,
    retrieved_chunks,
    client
):

    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\n\nSOURCE [{chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )

    prompt = f"""
You are evaluating a Retrieval-Augmented Generation (RAG) system.

QUESTION:
{query}

ANSWER:
{answer}

CONTEXT:
{context}

Determine whether the answer is completely supported by the provided context.

Reply with ONLY one word:

YES

or

NO
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text.strip().upper()