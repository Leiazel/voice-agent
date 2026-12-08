import io
import re
import wave
from pathlib import Path
from typing import Optional
import httpx
import numpy as np
from faster_whisper import WhisperModel
from app.config import settings
from app.logging_config import audit_logger

# Patrones de alucinaciones frecuentes de Whisper ante silencio o ruido de fondo en español
WHISPER_HALLUCINATION_SUBSTRINGS = (
    "subtítulos",
    "subtitulos",
    "subtitulado",
    "amara.org",
    "comunidad de amara",
    "suscríbete",
    "suscribete",
    "gracias por ver",
    "gracias por escuchar",
    "no olvides suscribirte",
    "transcripción",
    "traducido por",
    "todos los derechos reservados",
    "copyright",
    "música de fondo",
    "trattoria bella vista, reservas, comensales",
)

# Palabras aisladas que Whisper suele alucinar ante respiraciones, clics o ruido leve
PHANTOM_SHORT_PHRASES = {
    "gracias",
    "muchas gracias",
    "muchísimas gracias",
    "gracias a todos",
    "bueno gracias",
    "ok gracias",
    "perfecto gracias",
    "hasta luego",
    "adiós",
    "adios",
    "chao",
    "chau",
    "...",
    "eh",
    "ah",
    "mm",
    "hm",
    "sí",
    "si",
    "no",
    "bueno",
    "hola",
}


class FasterWhisperSTT:
    """
    Servicio de Speech-to-Text híbrido de alta precisión a costo cero ($0.00):
    1. Primario (Cloud): Groq Whisper Large-v3-Turbo (ultrarrápido, ~180ms, 0% CPU).
    2. Fallback (Local): Faster-Whisper int8 en CPU (100% offline, sin dependencias de red).
    Incluye compuerta de energía RMS y filtro anti-alucinaciones de Whisper.
    """

    _instance: Optional["FasterWhisperSTT"] = None
    _model: Optional[WhisperModel] = None
    _http_client: Optional[httpx.Client] = None

    def __init__(self, model_name: str | None = None, device: str = "cpu", compute_type: str = "int8"):
        self.model_name = model_name or settings.stt_model
        self.device = device
        self.compute_type = compute_type

    @classmethod
    def _get_http_client(cls) -> httpx.Client:
        if cls._http_client is None or cls._http_client.is_closed:
            cls._http_client = httpx.Client(timeout=3.5)
        return cls._http_client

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

    @staticmethod
    def _compute_audio_stats(pcm_bytes: bytes) -> tuple[float, float]:
        """Calcula energía RMS y proporción de muestras con voz activa (> 0.02)."""
        if not pcm_bytes or len(pcm_bytes) < 2:
            return 0.0, 0.0
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if len(audio_int16) == 0:
            return 0.0, 0.0
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(audio_float32 ** 2)))
        active_ratio = float(np.mean(np.abs(audio_float32) > 0.02))
        return rms, active_ratio

    @staticmethod
    def _filter_hallucination(text: str, rms: float, active_ratio: float, duration_secs: float) -> str:
        """
        Filtra alucinaciones clásicas de Whisper (ej. 'Gracias.' sin que el usuario hable,
        créditos de subtítulos o repeticiones del prompt inicial).
        """
        cleaned = text.strip()
        if not cleaned:
            return ""

        norm = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑ]", "", cleaned.lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        if not norm:
            return ""

        # 1. Alucinaciones de subtítulos de YouTube / Amara / Prompt echo
        lower_raw = cleaned.lower()
        for sub in WHISPER_HALLUCINATION_SUBSTRINGS:
            if sub in lower_raw:
                audit_logger.debug(f"STT descartó alucinación de Whisper: '{cleaned}'")
                return ""

        # 2. Frases fantasma ('gracias', 'muchas gracias', etc.) generadas con baja energía vocal
        if norm in ("gracias", "muchas gracias", "muchisimas gracias", "gracias a todos", "bueno gracias"):
            # Si el usuario no habló fuerte y claro (RMS bajo o poca densidad de voz), es alucinación de Whisper
            if rms < 0.030 or active_ratio < 0.12 or duration_secs < 0.65:
                audit_logger.debug(
                    f"STT descartó 'gracias' fantasma por baja energía (rms={rms:.4f}, ratio={active_ratio:.2f}): '{cleaned}'"
                )
                return ""

        if norm in PHANTOM_SHORT_PHRASES:
            if rms < 0.018 or active_ratio < 0.08:
                audit_logger.debug(
                    f"STT descartó frase corta fantasma (rms={rms:.4f}): '{cleaned}'"
                )
                return ""

        return cleaned

    def _transcribe_groq(self, wav_bytes: bytes) -> Optional[str]:
        """Intenta transcribir usando la API gratuita de Groq Whisper Large v3 Turbo."""
        if not wav_bytes or len(wav_bytes) <= 44:
            return None

        api_key = settings.openai_api_key.strip()
        if not api_key:
            return None

        url = f"{settings.openai_base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {api_key}"}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        data = {
            "model": settings.stt_groq_model,
            "language": "es",
            "temperature": "0.0",
        }

        try:
            client = self._get_http_client()
            resp = client.post(url, headers=headers, files=files, data=data)
            if resp.status_code == 200:
                result = resp.json()
                text = result.get("text", "").strip()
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
            no_speech_threshold=0.6,
            condition_on_previous_text=False,
        )

        transcript_parts = [segment.text.strip() for segment in segments]
        return " ".join(filter(None, transcript_parts))

    def transcribe_audio_bytes(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribe un buffer de audio PCM de 16 bits monoaural a texto en español.
        Verifica primero la energía de señal (RMS) y filtra alucinaciones de silencio.
        """
        if not pcm_bytes:
            return ""

        rms, active_ratio = self._compute_audio_stats(pcm_bytes)
        duration_secs = len(pcm_bytes) / float(sample_rate * 2)

        # Compuerta de energía: descartar silencio o zumbido de micrófono antes de llamar a Whisper
        if rms < 0.008 or active_ratio < 0.04:
            return ""

        raw_text: Optional[str] = None
        if settings.stt_provider in ("hybrid", "groq"):
            wav_bytes = self.pcm_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
            raw_text = self._transcribe_groq(wav_bytes)

        if raw_text is None:
            raw_text = self._transcribe_local(pcm_bytes)

        return self._filter_hallucination(raw_text, rms=rms, active_ratio=active_ratio, duration_secs=duration_secs)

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
