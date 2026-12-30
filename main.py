import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from core.db import (
    add_message,
    clear_all_recordings,
    clear_messages,
    delete_recording,
    get_recording,
    init_db,
    list_recordings,
    save_recording,
)

load_dotenv()
init_db()
st.set_page_config(page_title="Replay", page_icon="🎙️", layout="wide")


def transcribe_and_store(source: str, title: str, work_dir: str, translate: bool) -> int:
    with st.status("Processing audio...", expanded=True) as status:
        bar = st.progress(0, text="Downloading and preparing audio...")
        from utils.audio_processor import process_input
        from core.transcriber import transcribe_chunks
        from core.vector_store import index_recording

        chunks = process_input(source, work_dir)
        bar.progress(15, text=f"Transcribing 0/{len(chunks)} chunk(s)...")

        def on_progress(done, total):
            bar.progress(15 + int(70 * (done / total)), text=f"Transcribed {done}/{total} chunk(s)...")

        chunk_texts = transcribe_chunks(chunks, translate=translate, on_progress=on_progress)
        if not any(chunk_texts):
            raise ValueError("Transcription returned empty text.")

        bar.progress(88, text="Saving chunks and embeddings to vector DB...")
        recording_id = save_recording(title=title, source=source, chunk_texts=chunk_texts)
        index_recording(recording_id, chunk_texts)
        bar.progress(100, text="Done")
        status.update(label="Saved and indexed", state="complete", expanded=False)

    return recording_id


def index_document_and_store(file_path: str, title: str) -> int:
    with st.status("Reading and indexing document...", expanded=True) as status:
        bar = st.progress(0, text="Extracting text...")
        from utils.doc_processor import process_document
        from core.vector_store import index_recording

        chunk_texts = process_document(file_path)
        bar.progress(65, text=f"Saving {len(chunk_texts)} chunk(s) to vector DB...")
        recording_id = save_recording(title=title, source=title, chunk_texts=chunk_texts)
        index_recording(recording_id, chunk_texts)
        bar.progress(100, text="Done")
        status.update(label="Saved and indexed", state="complete", expanded=False)

    return recording_id


st.session_state.setdefault("recording_id", None)
st.session_state.setdefault("sources_cache", {})

with st.sidebar:
    st.header("Library")
    if st.button("+ New upload", use_container_width=True, type="primary"):
        st.session_state.recording_id = None
        st.rerun()

    st.divider()
    lib_col, clr_col = st.columns([3, 2])
    with lib_col:
        st.caption("Library")
    with clr_col:
        if st.button("Clear all", use_container_width=True, help="Delete all saved items"):
            removed_ids = clear_all_recordings()
            for rid in removed_ids:
                try:
                    from core.vector_store import delete_recording_vectors
                    delete_recording_vectors(rid)
                except Exception:
                    pass
            st.session_state.recording_id = None
            st.session_state.sources_cache.clear()
            st.rerun()

    recordings = list_recordings()
    if not recordings:
        st.caption("No saved items yet.")
    for rec in recordings:
        col1, col2 = st.columns([5, 1])
        label = rec["title"][:30] + ("..." if len(rec["title"]) > 30 else "")
        with col1:
            is_selected = st.session_state.recording_id == rec["id"]
            if st.button(
                f"{label} ({rec['chunk_count']})",
                key=f"open_{rec['id']}",
                use_container_width=True,
                type="secondary" if not is_selected else "primary",
            ):
                st.session_state.recording_id = rec["id"]
                st.rerun()
        with col2:
            if st.button("✕", key=f"del_{rec['id']}", help="Delete"):
                delete_recording(rec["id"])
                try:
                    from core.vector_store import delete_recording_vectors
                    delete_recording_vectors(rec["id"])
                except Exception:
                    pass
                if st.session_state.recording_id == rec["id"]:
                    st.session_state.recording_id = None
                st.rerun()

recording_id = st.session_state.recording_id

if recording_id is None:
    st.title("Replay")
    st.caption("Add a YouTube link, audio/video file, or document to index it and ask questions.")

    tab_yt, tab_audio, tab_doc = st.tabs(["YouTube Link", "Audio / Video", "Document (PDF, Word, TXT)"])

    with tab_yt:
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...").strip()
        yt_lang = st.radio(
            "Spoken language",
            ["English", "Hindi or Hinglish (translate to English)"],
            horizontal=True,
            key="yt_lang",
        )
        if st.button("Process YouTube Video", type="primary", disabled=not url):
            try:
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work_dir:
                    st.session_state.recording_id = transcribe_and_store(
                        url, url, work_dir, yt_lang != "English"
                    )
                st.rerun()
            except Exception as e:
                st.error("Could not process the YouTube link. Check the URL and try again.")
                with st.expander("Error details"):
                    st.exception(e)

    with tab_audio:
        uploaded = st.file_uploader(
            "Choose an audio or video file",
            type=["mp3", "wav", "m4a", "mp4", "mkv", "mov", "webm"],
        )
        audio_lang = st.radio(
            "Spoken language",
            ["English", "Hindi or Hinglish (translate to English)"],
            horizontal=True,
            key="audio_lang",
        )
        if st.button("Process Audio / Video", type="primary", disabled=uploaded is None):
            temp_path = None
            try:
                suffix = os.path.splitext(uploaded.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getbuffer())
                    temp_path = tmp.name
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work_dir:
                    st.session_state.recording_id = transcribe_and_store(
                        temp_path, uploaded.name, work_dir, audio_lang != "English"
                    )
                st.rerun()
            except Exception as e:
                st.error("Could not process the uploaded file.")
                with st.expander("Error details"):
                    st.exception(e)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    with tab_doc:
        doc_uploaded = st.file_uploader(
            "Choose a document",
            type=["pdf", "docx", "txt", "md", "csv"],
        )
        if st.button("Process Document", type="primary", disabled=doc_uploaded is None):
            temp_path = None
            try:
                suffix = os.path.splitext(doc_uploaded.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(doc_uploaded.getbuffer())
                    temp_path = tmp.name
                st.session_state.recording_id = index_document_and_store(temp_path, doc_uploaded.name)
                st.rerun()
            except Exception as e:
                st.error("Could not read the document.")
                with st.expander("Error details"):
                    st.exception(e)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.stop()

rec = get_recording(recording_id)
if rec is None:
    st.session_state.recording_id = None
    st.rerun()

full_text = "\n\n".join(c["text"] for c in rec["chunks"])
words = len(full_text.split())

st.subheader(rec["title"])
st.caption(f"{len(rec['chunks'])} chunk(s) · {words:,} words")

ask_tab, content_tab = st.tabs(["Ask Questions", "Transcript / Text"])

with ask_tab:
    if rec["messages"]:
        _, clear_col = st.columns([5, 1])
        with clear_col:
            if st.button("Clear chat", use_container_width=True):
                clear_messages(recording_id)
                st.session_state.sources_cache = {
                    k: v for k, v in st.session_state.sources_cache.items() if k[0] != recording_id
                }
                st.rerun()
    else:
        st.info("Ask anything about this recording or document using the input box below.")

    for idx, msg in enumerate(rec["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            cached_sources = st.session_state.sources_cache.get((recording_id, idx))
            if cached_sources:
                with st.expander(f"Sources ({len(cached_sources)} matched chunk(s))"):
                    for src in cached_sources:
                        st.markdown(f"**Chunk {src['chunk_index'] + 1}** · `{src['score']:.0%} match`")
                        st.caption(src["content"])

    question = st.chat_input("Ask a question about this content...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching chunks..."):
                    from core.rag_engine import ask_question
                    result = ask_question(recording_id, question)

                answer = result["answer"]
                sources = result["sources"]
                st.markdown(answer)
                if sources:
                    with st.expander(f"Sources ({len(sources)} matched chunk(s))"):
                        for src in sources:
                            st.markdown(f"**Chunk {src['chunk_index'] + 1}** · `{src['score']:.0%} match`")
                            st.caption(src["content"])

                add_message(recording_id, "user", question)
                add_message(recording_id, "assistant", answer)
                assistant_msg_idx = len(rec["messages"]) + 1
                if sources:
                    st.session_state.sources_cache[(recording_id, assistant_msg_idx)] = sources
            except Exception as e:
                st.error(f"Could not generate an answer: {e}")

with content_tab:
    for chunk in rec["chunks"]:
        with st.expander(f"Chunk {chunk['chunk_index'] + 1}", expanded=len(rec["chunks"]) <= 5):
            st.write(chunk["text"])
    st.download_button("Download text (.txt)", full_text, file_name="transcript.txt")
