"""
dubber.py — Core Khmer Dubbing Pipeline
Whisper → Google Translate → gTTS → ffmpeg merge
"""

import os
import subprocess
import tempfile
import json
import time
from pathlib import Path

# Ensure winget-installed ffmpeg is on PATH even before shell restart
_FFMPEG_WINGET = r"C:\Users\kemsi\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin"
if os.path.isdir(_FFMPEG_WINGET):
    os.environ["PATH"] = _FFMPEG_WINGET + os.pathsep + os.environ.get("PATH", "")

import whisper
from deep_translator import GoogleTranslator
from gtts import gTTS
from pydub import AudioSegment


# ─────────────────────────────────────────────────────────
# STEP 1: Extract audio from video
# ─────────────────────────────────────────────────────────
def extract_audio(video_path: str, out_dir: str) -> str:
    """Rip the audio track out of the video as a WAV."""
    audio_path = os.path.join(out_dir, "original_audio.wav")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # raw PCM for Whisper
        "-ar", "16000",           # 16kHz sample rate
        "-ac", "1",               # mono
        audio_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extract failed:\n{result.stderr}")
    return audio_path


# ─────────────────────────────────────────────────────────
# STEP 2: Transcribe with Whisper
# ─────────────────────────────────────────────────────────
def transcribe(audio_path: str, model_size: str = "base") -> list[dict]:
    """
    Returns a list of segments:
    [{ 'start': float, 'end': float, 'text': str }, ...]
    """
    print(f"[Whisper] Loading model: {model_size}")
    model = whisper.load_model(model_size)
    print("[Whisper] Transcribing...")
    result = model.transcribe(audio_path, verbose=False)
    segments = [
        {
            "start": seg["start"],
            "end":   seg["end"],
            "text":  seg["text"].strip()
        }
        for seg in result["segments"]
        if seg["text"].strip()
    ]
    print(f"[Whisper] Got {len(segments)} segments. Language: {result.get('language', 'unknown')}")
    return segments


# ─────────────────────────────────────────────────────────
# STEP 3: Translate segments to Khmer
# ─────────────────────────────────────────────────────────
def translate_to_khmer(segments: list[dict]) -> list[dict]:
    """Translate each segment's text into Khmer using Google Translate (free)."""
    translator = GoogleTranslator(source="auto", target="km")
    translated = []
    for i, seg in enumerate(segments):
        try:
            khmer_text = translator.translate(seg["text"])
            if not khmer_text:
                khmer_text = seg["text"]  # fallback to original
        except Exception as e:
            print(f"[Translate] Segment {i} failed: {e} — using original text")
            khmer_text = seg["text"]

        translated.append({
            "start":   seg["start"],
            "end":     seg["end"],
            "original": seg["text"],
            "khmer":   khmer_text
        })
        # Be nice to the free API
        time.sleep(0.15)

    return translated


# ─────────────────────────────────────────────────────────
# STEP 4: Generate Khmer TTS per segment
# ─────────────────────────────────────────────────────────
def generate_tts_segments(segments: list[dict], out_dir: str) -> list[dict]:
    """Generate a gTTS MP3 clip for each Khmer text segment."""
    tts_dir = os.path.join(out_dir, "tts_clips")
    os.makedirs(tts_dir, exist_ok=True)

    result_segs = []
    for i, seg in enumerate(segments):
        clip_path = os.path.join(tts_dir, f"seg_{i:04d}.mp3")
        try:
            tts = gTTS(text=seg["khmer"], lang="km", slow=False)
            tts.save(clip_path)
        except Exception as e:
            print(f"[TTS] Segment {i} failed: {e}")
            # Create a silent clip as fallback
            silent_dur_ms = int((seg["end"] - seg["start"]) * 1000)
            AudioSegment.silent(duration=max(silent_dur_ms, 100)).export(clip_path, format="mp3")

        result_segs.append({**seg, "tts_path": clip_path})

    return result_segs


# ─────────────────────────────────────────────────────────
# STEP 5: Build a full-length Khmer audio track
# ─────────────────────────────────────────────────────────
def build_khmer_audio_track(segments: list[dict], video_duration: float, out_dir: str) -> str:
    """
    Place each TTS clip at its correct timestamp in a silence canvas
    matching the original video duration. Returns path to final WAV.
    """
    total_ms = int(video_duration * 1000) + 1000  # +1s buffer
    track = AudioSegment.silent(duration=total_ms)

    for seg in segments:
        if not os.path.exists(seg["tts_path"]):
            continue
        try:
            clip = AudioSegment.from_mp3(seg["tts_path"])
            start_ms = int(seg["start"] * 1000)

            # Speed-fit: if the TTS is longer than the slot, speed it up
            slot_ms = int((seg["end"] - seg["start"]) * 1000)
            if len(clip) > slot_ms and slot_ms > 100:
                speed_ratio = len(clip) / slot_ms
                # pydub trick: change frame rate to stretch/compress
                clip = clip._spawn(
                    clip.raw_data,
                    overrides={"frame_rate": int(clip.frame_rate * speed_ratio)}
                ).set_frame_rate(clip.frame_rate)

            track = track.overlay(clip, position=start_ms)
        except Exception as e:
            print(f"[Build] Segment overlay failed: {e}")

    khmer_audio_path = os.path.join(out_dir, "khmer_audio.wav")
    track.export(khmer_audio_path, format="wav")
    return khmer_audio_path


# ─────────────────────────────────────────────────────────
# STEP 6: Merge Khmer audio back into video
# ─────────────────────────────────────────────────────────
def merge_audio_to_video(video_path: str, khmer_audio_path: str, output_path: str):
    """Replace the video's audio with the Khmer dubbed track."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", khmer_audio_path,
        "-c:v", "copy",           # copy video stream untouched
        "-map", "0:v:0",          # video from input 0
        "-map", "1:a:0",          # audio from input 1 (our Khmer track)
        "-shortest",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg merge failed:\n{result.stderr}")


# ─────────────────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────────────────
def get_video_duration(video_path: str) -> float:
    """Use ffprobe to get video duration in seconds."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def run_pipeline(video_path: str, output_path: str, model_size: str = "base",
                 progress_callback=None) -> dict:
    """
    Full dubbing pipeline. Returns metadata dict.
    progress_callback(step: int, total: int, message: str)
    """
    def progress(step, msg):
        print(f"[Step {step}/6] {msg}")
        if progress_callback:
            progress_callback(step, 6, msg)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Step 1
        progress(1, "Extracting audio from video...")
        audio_path = extract_audio(video_path, tmp_dir)

        # Step 2
        progress(2, "Transcribing speech with Whisper...")
        segments = transcribe(audio_path, model_size)

        if not segments:
            raise ValueError("No speech detected in video. Cannot dub.")

        # Step 3
        progress(3, "Translating to Khmer...")
        translated = translate_to_khmer(segments)

        # Step 4
        progress(4, "Generating Khmer voice (TTS)...")
        tts_segments = generate_tts_segments(translated, tmp_dir)

        # Step 5
        progress(5, "Building Khmer audio track...")
        duration = get_video_duration(video_path)
        khmer_audio = build_khmer_audio_track(tts_segments, duration, tmp_dir)

        # Step 6
        progress(6, "Merging dubbed audio into video...")
        merge_audio_to_video(video_path, khmer_audio, output_path)

    return {
        "segment_count": len(segments),
        "output": output_path,
        "segments": translated
    }
