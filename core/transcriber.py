  
import os
import wave
import numpy as np
import whisper
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model():
    global _model

    if _model is None:
        print("Loading model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully")

    return _model


def load_wav_audio(chunk_path: str):
    """Read 16 kHz 16-bit PCM WAV directly so Whisper doesn't need ffmpeg on PATH."""
    with wave.open(chunk_path, "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            return chunk_path
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def transcribe_chunk(chunk_path: str, translate: bool = False) -> str:
    model = load_model()
    task = "translate" if translate else "transcribe"
    audio = load_wav_audio(chunk_path)
    result = model.transcribe(audio, task=task, fp16=False, language=None if translate else "en")
    return result["text"]


def transcribe_chunks(chunks: list, translate: bool = False, on_progress=None) -> list[str]:
    """Transcribe each audio chunk and return a list of chunk texts."""
    results = []
    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}")
        text = transcribe_chunk(chunk, translate=translate).strip()
        results.append(text)
        if on_progress:
            on_progress(i + 1, len(chunks))

    print("Transcription completed")
    return results


def transcribe_all(chunks: list, translate: bool = False, on_progress=None) -> str:
    return " ".join(transcribe_chunks(chunks, translate=translate, on_progress=on_progress)).strip()
