import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")

_embeddings = None


def get_embedding() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


def _collection_name(recording_id: int) -> str:
    return f"recording_{recording_id}"


def index_recording(recording_id: int, chunk_texts: list[str]) -> Chroma:
    """Split, embed, and persist transcribed chunks in ChromaDB."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = []
    for idx, text in enumerate(chunk_texts):
        for piece in splitter.split_text(text):
            docs.append(Document(page_content=piece, metadata={"chunk_index": idx}))

    return Chroma.from_documents(
        documents=docs,
        embedding=get_embedding(),
        collection_name=_collection_name(recording_id),
        persist_directory=CHROMA_DIR,
    )


def get_retriever(recording_id: int, k: int = 4):
    """Load the persisted ChromaDB collection for a recording and return a retriever."""
    store = Chroma(
        collection_name=_collection_name(recording_id),
        embedding_function=get_embedding(),
        persist_directory=CHROMA_DIR,
    )
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def search_similar_chunks(
    recording_id: int,
    query: str,
    k: int = 4,
    min_score: float = 0.15,
) -> list[dict]:
    """Run similarity search with relevance scores and filter out low-relevance matches."""
    store = Chroma(
        collection_name=_collection_name(recording_id),
        embedding_function=get_embedding(),
        persist_directory=CHROMA_DIR,
    )
    results = store.similarity_search_with_relevance_scores(query, k=k)
    hits = []
    for doc, score in results:
        if score >= min_score:
            hits.append({
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "score": round(float(score), 3),
                "content": doc.page_content,
            })
    return hits


def delete_recording_vectors(recording_id: int) -> None:
    """Remove a recording's vector collection from ChromaDB."""
    store = Chroma(
        collection_name=_collection_name(recording_id),
        embedding_function=get_embedding(),
        persist_directory=CHROMA_DIR,
    )
    store.delete_collection()
