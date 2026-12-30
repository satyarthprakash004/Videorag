import os
import imageio_ffmpeg
import yt_dlp
from pydub import AudioSegment

AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()


def download_youtube_audio(url: str, run_dir: str) -> str:
    output_path = os.path.join(run_dir, "%(title).120B.%(ext)s")

    ydl_opts = {
        "format": "bestaudio[abr<=64]/worstaudio/bestaudio/best",
        "outtmpl": output_path,
        "windowsfilenames": True,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        # Output 16 kHz mono 16-bit PCM directly so we don't have to convert the WAV twice
        "postprocessor_args": {
            "extractaudio": ["-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le"],
        },
        "overwrites": True,
        "noplaylist": True,
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_path = ydl.prepare_filename(info)
        base_path = os.path.splitext(base_path)[0]
        return f"{base_path}.wav"


def convert_to_wav(input_path: str, run_dir: str) -> str:
    """Convert audio/video file to 16 kHz mono 16-bit WAV using pydub."""
    output_path = os.path.join(run_dir, "converted.wav")

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 2) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    base_path = os.path.splitext(wav_path)[0]

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = f"{base_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str, run_dir: str, chunk_minutes: int = 2) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Downloading YouTube audio...")
        wav_path = download_youtube_audio(source, run_dir)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source, run_dir)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path, chunk_minutes=chunk_minutes)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")

    return chunks
