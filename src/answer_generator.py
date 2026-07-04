from google import genai


def create_client(api_key):

    client = genai.Client(
        api_key=api_key
    )

    return client


def generate_answer(
    query,
    retrieved_chunks,
    client
):

    context = ""

    for result in retrieved_chunks:

        context += (
        f"\n\nSOURCE [{result['chunk_id']}]\n"
        f"{result['text']}"
        )

    prompt = f"""
        You are a helpful assistant.

        Answer the question using ONLY the provided context.

        Cite supporting sources using [chunk_id].

        Example:

        The Transformer uses attention instead of recurrence [1].

        QUESTION:
        {query}

        CONTEXT:
        {context}

        Provide a concise answer with citations.
        """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text