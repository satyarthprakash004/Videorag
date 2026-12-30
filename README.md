# Replay: meeting and video assistant

Paste a YouTube link or upload audio/video to get a transcript, summary, action items, decisions, open questions, a chat over the content (RAG), and PDF/TXT export.

**Stack:** Python, Streamlit, OpenAI Whisper (local), LangChain LCEL, Mistral AI, ChromaDB, HuggingFace embeddings, yt-dlp

## How it works
audio → 16 kHz WAV → 2-minute chunks → Whisper → map-reduce summary and extraction → embeddings in Chroma → retrieval-augmented answers

## Run (Python 3.11 or 3.12)
    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env         # macOS/Linux: cp; then add your Mistral key
    streamlit run main.py

YouTube downloads also need [Deno](https://deno.com) installed. The first run downloads the Whisper and embedding models.

## Limitations
- Hindi/Hinglish is translated to English by Whisper; accuracy varies with audio quality.
- Results live only for the browser session.
