from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from core.llm import get_llm
from core.vector_store import search_similar_chunks

NO_MATCH_MESSAGE = "I could not find relevant information for that question in this recording or document."


def _format_hits(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[Chunk {h['chunk_index'] + 1} | similarity={h['score']:.0%}]\n{h['content']}"
        for h in hits
    )


def ask_question(recording_id: int, question: str) -> dict:
    """Retrieve relevant embedded chunks via similarity search and answer via Gemini."""
    hits = search_similar_chunks(recording_id, question, k=4, min_score=0.15)
    if not hits:
        return {"answer": NO_MATCH_MESSAGE, "sources": []}

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise RAG assistant. Answer the user's question based ONLY on the "
            "retrieved chunks below. Cite chunk numbers like [Chunk 1] when relevant.\n"
            f"If the context does not contain the answer, reply exactly:\n\"{NO_MATCH_MESSAGE}\"\n\n"
            "Retrieved context:\n{context}",
        ),
        ("human", "{question}"),
    ])

    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": _format_hits(hits), "question": question})
    return {"answer": answer, "sources": hits}
