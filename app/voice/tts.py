import asyncio
import concurrent.futures
import io
import re
import weakref
import wave
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.logging_config import audit_logger

_EDGE_MAX_CONCURRENCY = 2


def split_into_sentences(text: str) -> list[str]:
    """
    Divide un texto en oraciones naturales para síntesis progresiva por voz.
    Preserva signos de puntuación y agrupa fragmentos muy cortos.
    """
    if not text or not text.strip():
        return []

    raw_sentences = re.split(r"(?<=[.!?;\n])\s+", text.strip())
    sentences = []
    buffer = ""

    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        if buffer:
            buffer += " " + s
        else:
            buffer = s

        # Si supera 25 caracteres o termina con punto/interrogación/exclamación, consolidar
        if len(buffer) >= 25 or s.endswith((".", "!", "?")):
            sentences.append(buffer)
            buffer = ""

    if buffer:
        if sentences:
            sentences[-1] += " " + buffer
        else:
            sentences.append(buffer)

    return sentences


class LocalTTSService:
    """
    Servicio de Text-to-Speech con arquitectura híbrida a costo cero ($0.00):
    1. Primario: Edge-TTS Neural ('es-AR-ElenaNeural' a 24 kHz, endpoint gratuito no oficial con semáforo de concurrencia).
    2. Fallback local: Piper TTS ONNX ('es_AR-daniela-high' / 100% offline).
    3. Fallback cliente: Web Speech API del navegador si no hay binarios ni red.
    """

    _piper_cache: dict[str, Any] = {}
    _edge_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
        weakref.WeakKeyDictionary()
    )

    def __init__(
        self,
        voice_model_path: Optional[str] = None,
        edge_voice: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        self.voice_model_path = voice_model_path or settings.tts_model
        self.edge_voice = edge_voice or settings.tts_voice_edge
        self.provider = (provider or settings.tts_provider).lower().strip()

    @classmethod
    def _get_edge_semaphore(cls) -> asyncio.Semaphore:
        """Retorna un semáforo acotado al event loop activo para evitar rate-limiting en Edge-TTS."""
        loop = asyncio.get_running_loop()
        sem = cls._edge_semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(_EDGE_MAX_CONCURRENCY)
            cls._edge_semaphores[loop] = sem
        return sem

    def _get_piper(self):
        """Obtiene la instancia cargada de Piper desde la caché o la inicializa."""
        candidates = [
            Path(self.voice_model_path),
            Path(f"{self.voice_model_path}.onnx"),
            Path("models") / f"{self.voice_model_path}.onnx",
            Path("models") / self.voice_model_path,
            Path("data/models") / f"{self.voice_model_path}.onnx",
            Path("data/models") / self.voice_model_path,
            Path("models/es_AR-daniela-high.onnx"),
            Path("models/es_ES-davefx-medium.onnx"),
        ]

        model_file = None
        for cand in candidates:
            if cand.exists() and cand.is_file() and cand.suffix == ".onnx":
                model_file = cand.resolve()
                break

        if model_file is None:
            return None

        cache_key = str(model_file)
        if cache_key in LocalTTSService._piper_cache:
            return LocalTTSService._piper_cache[cache_key]

        try:
            import piper
            voice = piper.PiperVoice.load(str(model_file))
            LocalTTSService._piper_cache[cache_key] = voice
            audit_logger.info(f"Modelo Piper ONNX cargado en memoria [{model_file.name}]")
            return voice
        except Exception as e:
            audit_logger.warning(f"No se pudo cargar modelo Piper [{model_file}]: {e}")
            return None

    def synthesize_piper(self, text: str) -> Optional[bytes]:
        """Sintetiza texto a audio WAV monoaural mediante Piper ONNX local."""
        if not text or not text.strip():
            return None

        voice = self._get_piper()
        if voice is None:
            return None

        try:
            wav_io = io.BytesIO()
            with wave.open(wav_io, "wb") as wav_file:
                voice.synthesize_wav(text.strip(), wav_file)
            return wav_io.getvalue()
        except Exception as e:
            audit_logger.error(f"Error en síntesis Piper: {e}")
            return None

    async def synthesize_edge_tts(self, text: str) -> Optional[bytes]:
        """Sintetiza texto a audio MP3 con Microsoft Edge-TTS limitando concurrencia a 2 streams."""
        if not text or not text.strip():
            return None

        sem = self._get_edge_semaphore()
        try:
            import edge_tts
            async with sem:
                communicate = edge_tts.Communicate(text.strip(), voice=self.edge_voice)
                audio_buffer = bytearray()
                async for chunk in communicate.stream():
                    if chunk.get("type") == "audio" and "data" in chunk:
                        audio_buffer.extend(chunk["data"])

            if audio_buffer:
                return bytes(audio_buffer)
            return None
        except asyncio.CancelledError:
            raise
        except Exception as e:
            audit_logger.warning(
                f"Falla temporal en Edge-TTS ({self.edge_voice}): {e}. Recurriendo a fallback Piper."
            )
            return None

    async def synthesize_async(self, text: str) -> Optional[bytes]:
        """
        Sintetiza texto asíncronamente respetando la estrategia híbrida:
        Intenta Edge-TTS neural; si falla o el proveedor es piper, recurre a Piper local.
        """
        if not text or not text.strip():
            return None

        if self.provider in ("hybrid", "edge", "edge-tts"):
            audio = await self.synthesize_edge_tts(text)
            if audio:
                return audio

        # Fallback a Piper local ejecutado en thread worker para no bloquear el event loop
        return await asyncio.to_thread(self.synthesize_piper, text)

    def synthesize_wav_bytes(self, text: str) -> Optional[bytes]:
        """
        Método síncrono retrocompatible para sintetizar texto a bytes de audio.
        """
        if not text or not text.strip():
            return None

        if self.provider == "piper":
            return self.synthesize_piper(text)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.synthesize_async(text))).result()
        else:
            return asyncio.run(self.synthesize_async(text))
