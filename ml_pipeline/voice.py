"""Record a short microphone clip and transcribe it with Gemini."""

import io
import sys
import wave

from ml_pipeline.perception.instruction_parser import InstructionParser, gemini_http_options


def capture_instruction(seconds: float, model_name: str) -> str:
    try:
        import sounddevice
        from google import genai  # noqa: F401  (checked here so the error names the extra)
    except ImportError as exc:
        raise RuntimeError('Install voice support with pip install -e ".[voice]"') from exc

    if not InstructionParser(model_name)._resolve_api_key():
        raise RuntimeError("Set GEMINI_API_KEY before using microphone input")

    rate = 16000
    print(f"Speak now. Recording {seconds:g} seconds for Gemini transcription.", file=sys.stderr, flush=True)
    samples = sounddevice.rec(round(rate * seconds), samplerate=rate, channels=1, dtype="int16")
    if sounddevice.wait():
        raise RuntimeError("Microphone recording dropped samples. Try again.")
    if not samples.any():
        raise RuntimeError("Microphone recording contained no audio")

    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.astype("<i2", copy=False).tobytes())

    return transcribe_audio(audio.getvalue(), "audio/wav", model_name)


def transcribe_audio(data: bytes, mime_type: str, model_name: str) -> str:
    """Transcribe recorded speech with Gemini (also used for browser recordings)."""
    from google import genai
    from google.genai import types

    key = InstructionParser(model_name)._resolve_api_key()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY before using microphone input")
    with genai.Client(api_key=key, http_options=gemini_http_options()) as client:
        response = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=data, mime_type=mime_type),
                "Transcribe only the words spoken in this recording verbatim in the original language. "
                "Return plain text only, or the exact marker NO_SPEECH if there is no intelligible speech.",
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
    transcript = (response.text or "").strip()
    if not transcript or transcript == "NO_SPEECH":
        raise RuntimeError("No intelligible instruction was transcribed")
    return transcript
