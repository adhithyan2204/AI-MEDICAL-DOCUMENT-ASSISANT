"""Speech-to-text using faster-whisper and text-to-speech using gTTS."""
import io
import re
import tempfile

_WHISPER_MODEL = None

def transcribe(audio_bytes):
    global _WHISPER_MODEL
    if not audio_bytes:
        return ""
    from faster_whisper import WhisperModel
    if _WHISPER_MODEL is None:
        _WHISPER_MODEL = WhisperModel("small", device="cpu", compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
        audio_file.write(audio_bytes)
        audio_file.flush()
        segments, _ = _WHISPER_MODEL.transcribe(audio_file.name, vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()

def speak(text, lang_code="en"):
    from gtts import gTTS
    text = (text or "").strip()
    if not text:
        raise ValueError("There is no text to convert into speech.")
    # Remove common Markdown formatting while preserving the spoken content.
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[*_#`>|]", " ", text)
    buffer = io.BytesIO()
    gTTS(text[:4500], lang=lang_code, slow=False).write_to_fp(buffer)
    buffer.seek(0)
    return buffer.getvalue()
