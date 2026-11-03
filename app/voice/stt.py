import io
import wave
from pathlib import Path
from typing import Optional
import numpy as np
from faster_whisper import WhisperModel
from app.config import settings
from app.logging_config import audit_logger


class FasterWhisperSTT:
    """
    Servicio de Speech-to-Text híbrido de alta precisión a costo cero ($0.00):
    1. Primario (Cloud): Groq Whisper Large-v3-Turbo (ultrarrápido, ~180ms, 0% CPU).
    2. Fallback (Local): Faster-Whisper int8 en CPU (100% offline, sin dependencias de red).
    """

    _instance: Optional["FasterWhisperSTT"] = None
    _model: Optional[WhisperModel] = None

    def __init__(self, model_name: str | None = None, device: str = "cpu", compute_type: str = "int8"):
        self.model_name = model_name or settings.stt_model
        self.device = device
        self.compute_type = compute_type

    def get_model(self) -> WhisperModel:
        if FasterWhisperSTT._model is None:
            import os
            num_threads = min(4, os.cpu_count() or 4)
            FasterWhisperSTT._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=num_threads,
            )
        return FasterWhisperSTT._model

    def _transcribe_groq(self, wav_bytes: bytes) -> Optional[str]:
        """Intenta transcribir usando la API gratuita de Groq Whisper Large v3 Turbo."""
        api_key = settings.openai_api_key.strip()
        if not api_key:
            return None

        url = f"{settings.openai_base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {api_key}"}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        data = {
            "model": settings.stt_groq_model,
            "language": "es",
            "prompt": "Trattoria Bella Vista, reservas, comensales, horarios, alérgenos, lasaña, risotto, tiramisú, ensalada, mesa, RES-1001, bife de chorizo.",
            "temperature": "0.0",
        }

        try:
            import httpx
            with httpx.Client(timeout=3.5) as client:
                resp = client.post(url, headers=headers, files=files, data=data)
                if resp.status_code == 200:
                    result = resp.json()
                    text = result.get("text", "").strip()
                    if text:
                        return text
                else:
                    audit_logger.warning(
                        f"Groq STT respondió status {resp.status_code}. Activando fallback local."
                    )
        except Exception as e:
            audit_logger.warning(
                f"Falla o timeout en Groq STT ({e}). Activando fallback local Faster-Whisper."
            )

        return None

    def _transcribe_local(self, pcm_bytes: bytes) -> str:
        """Transcribe localmente con Faster-Whisper int8 en CPU."""
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if len(audio_int16) == 0:
            return ""

        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        model = self.get_model()
        segments, _ = model.transcribe(
            audio_float32,
            language="es",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            initial_prompt="Trattoria Bella Vista, reservas, comensales, horarios, alérgenos, lasaña, risotto, tiramisú, ensalada, mesa.",
        )

        transcript_parts = [segment.text.strip() for segment in segments]
        return " ".join(filter(None, transcript_parts))

    def transcribe_audio_bytes(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribe un buffer de audio PCM de 16 bits monoaural a texto en español.
        Prioriza Groq Whisper Large v3 Turbo si está disponible y configurado;
        recurre de manera automática a Faster-Whisper local ante cualquier eventualidad.
        """
        if not pcm_bytes:
            return ""

        if settings.stt_provider in ("hybrid", "groq"):
            wav_bytes = self.pcm_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
            text = self._transcribe_groq(wav_bytes)
            if text is not None:
                return text

        return self._transcribe_local(pcm_bytes)

    @staticmethod
    def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
        """Empaqueta audio PCM 16-bit mono en un archivo WAV en memoria."""
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_bytes)
        return wav_io.getvalue()
