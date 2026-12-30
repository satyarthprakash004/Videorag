import os
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm():
    """Return the configured Gemini chat model."""
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
