import asyncio
import base64
import json
import time
from typing import Any
from fastapi import WebSocket, WebSocketDisconnect

from app.agent.core import VoiceReservationAgent
from app.agent.guardrails import format_for_tts
from app.logging_config import audit_logger
from app.voice.metrics import latency_collector
from app.voice.stt import FasterWhisperSTT
from app.voice.tts import LocalTTSService, split_into_sentences
from app.voice.vad import SileroVoiceDetector


class VoiceSession:
    """Sesión de voz interactiva en tiempo real sobre WebSocket con streaming por oraciones, VAD y anti-eco."""

    def __init__(self, websocket: WebSocket, session_id: str):
        self.websocket = websocket
        self.session_id = session_id
        self.agent = VoiceReservationAgent()
        self.vad = SileroVoiceDetector(sample_rate=16000, confidence_threshold=0.45)
        self.stt = FasterWhisperSTT()
        self.tts = LocalTTSService()

        self._audio_buffer = bytearray()
        self._speech_buffer = bytearray()
        self._is_speaking = False
        self._is_bot_speaking = False
        self._silence_frames_count = 0
        self._silence_threshold_frames = 15  # ~480ms de silencio para marcar fin de turno

        # Control de Barge-in con Debounce Anti-Eco
        self._bot_interruption_frames = 0
        self._interruption_threshold_frames = 7  # ~224ms sostenidos con confianza >= 0.60
        self._turn_counter = 0
        self._current_stream_cancelled = False

    async def run(self) -> None:
        """Loop principal de atención por WebSocket."""
        await self.websocket.accept()
        audit_logger.info(f"Cliente de voz conectado [{self.session_id}]")

        # Saludo inicial de bienvenida de Leia
        saludo = "Buenas tardes, bienvenido a Trattoria Bella Vista. Mi nombre es Leia. ¿En qué fecha y horario te gustaría reservar?"
        await self._send_json({
            "type": "transcript",
            "role": "assistant",
            "text": saludo,
        })
        await self._synthesize_and_stream(saludo, stream_sentences=False)

        try:
            while True:
                message = await self.websocket.receive()

                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    audit_logger.info(f"Cliente de voz desconectado limpiamente [{self.session_id}]")
                    break

                # Tráfico de audio binario (PCM 16kHz mono)
                if "bytes" in message and message["bytes"]:
                    await self._handle_audio_chunk(message["bytes"])

                # Tráfico de control de texto JSON
                elif "text" in message and message["text"]:
                    await self._handle_text_control(message["text"])

        except WebSocketDisconnect:
            audit_logger.info(f"Cliente de voz desconectado [{self.session_id}]")
        except Exception as e:
            audit_logger.error(f"Error en sesión de voz [{self.session_id}]: {e}")

    async def _handle_audio_chunk(self, chunk: bytes) -> None:
        """Procesa fragmentos de audio entrantes con Silero VAD y detecta barge-in anti-eco."""
        self._audio_buffer.extend(chunk)

        # Ventanas de 1024 bytes (512 muestras de 16-bit a 16kHz = 32ms)
        while len(self._audio_buffer) >= 1024:
            window = bytes(self._audio_buffer[:1024])
            del self._audio_buffer[:1024]

            conf = self.vad.voice_confidence(window)
            is_voice = conf >= self.vad.confidence_threshold

            # 1. Detección de Barge-in con Debounce Anti-Eco (voz humana sostenida)
            if self._is_bot_speaking:
                if conf >= 0.60:
                    self._bot_interruption_frames += 1
                    if self._bot_interruption_frames >= self._interruption_threshold_frames:
                        self._is_bot_speaking = False
                        self._current_stream_cancelled = True
                        self._bot_interruption_frames = 0
                        await self._send_json({
                            "type": "interruption",
                            "message": "barge-in detectado",
                        })
                        audit_logger.info(f"Barge-in confirmado por voz sostenida en [{self.session_id}]")
                else:
                    self._bot_interruption_frames = max(0, self._bot_interruption_frames - 1)

            # 2. Detección de habla del usuario
            if is_voice:
                self._silence_frames_count = 0
                self._speech_buffer.extend(window)
                if not self._is_speaking:
                    self._is_speaking = True
                    await self._send_json({"type": "status", "state": "listening"})
            else:
                # 3. Silencio continuo para cierre de turno
                if self._is_speaking:
                    self._speech_buffer.extend(window)
                    self._silence_frames_count += 1

                    if self._silence_frames_count >= self._silence_threshold_frames:
                        self._is_speaking = False
                        self._silence_frames_count = 0
                        await self._process_turn_end()

    async def _process_turn_end(self) -> None:
        """Finaliza el turno de habla del usuario, ejecuta STT, LLM y responde."""
        pcm_data = bytes(self._speech_buffer)
        self._speech_buffer.clear()

        # Descartar ruidos ultra cortos (< 300ms de audio)
        if len(pcm_data) < 16000 * 2 * 0.3:
            return

        t_vad_end = time.perf_counter()
        await self._send_json({"type": "status", "state": "thinking"})

        # STT con fallback transparente en background thread
        t_stt_start = time.perf_counter()
        user_transcript = await asyncio.to_thread(self.stt.transcribe_audio_bytes, pcm_data)
        t_stt_done = time.perf_counter()

        if not user_transcript.strip():
            await self._send_json({"type": "status", "state": "listening"})
            return

        await self._send_json({
            "type": "transcript",
            "role": "user",
            "text": user_transcript,
        })

        # LLM + Herramientas de negocio ejecutado en thread sin bloquear async loop
        t_llm_start = time.perf_counter()
        agent_reply = await asyncio.to_thread(self.agent.process_user_message, user_transcript)
        t_llm_done = time.perf_counter()

        # Notificar herramientas ejecutadas
        for te in self.agent.last_tool_executions:
            await self._send_json({
                "type": "tool_executed",
                "name": te.name,
                "args": te.args,
            })

        await self._send_json({
            "type": "transcript",
            "role": "assistant",
            "text": agent_reply,
        })

        # TTS + Streaming progresivo por oraciones
        t_tts_start = time.perf_counter()
        await self._synthesize_and_stream(agent_reply)
        t_tts_done = time.perf_counter()

        stt_ms = round((t_stt_done - t_stt_start) * 1000, 2)
        llm_ms = round((t_llm_done - t_llm_start) * 1000, 2)
        tts_ms = round((t_tts_done - t_tts_start) * 1000, 2)
        total_ms = round((t_tts_done - t_vad_end) * 1000, 2)

        metrics = {
            "stt_ms": stt_ms,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
        }
        latency_collector.record_turn(
            session_id=self.session_id,
            stt_ms=stt_ms,
            llm_ms=llm_ms,
            tts_ms=tts_ms,
            total_ms=total_ms,
        )
        await self._send_json({"type": "metrics", "data": metrics})

        audit_logger.info(
            f"Turno de voz [{self.session_id}]: STT={stt_ms}ms, LLM={llm_ms}ms, TTS={tts_ms}ms | Total={total_ms}ms"
        )

    async def _synthesize_and_stream(self, text: str, stream_sentences: bool = True) -> None:
        """Sintetiza la respuesta progresivamente oración por oración con soporte de cancelación."""
        self._turn_counter += 1
        current_turn = self._turn_counter
        self._current_stream_cancelled = False
        self._is_bot_speaking = True
        self._bot_interruption_frames = 0

        await self._send_json({"type": "status", "state": "speaking"})

        # Normalizar fonéticamente y dividir en oraciones
        text_for_tts = format_for_tts(text)

        if not stream_sentences:
            audio_bytes = await self.tts.synthesize_async(text_for_tts)
            if audio_bytes:
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await self._send_json({
                    "type": "audio",
                    "data": audio_b64,
                    "is_final": True,
                })
            else:
                await self._send_json({
                    "type": "speech",
                    "text": text_for_tts,
                    "is_final": True,
                })
            return

        sentences = split_into_sentences(text_for_tts)
        if not sentences:
            sentences = [text_for_tts] if text_for_tts else []

        if not sentences:
            self._is_bot_speaking = False
            await self._send_json({"type": "status", "state": "listening"})
            return

        total_sentences = len(sentences)
        for idx, sentence in enumerate(sentences):
            if self._current_stream_cancelled or self._turn_counter != current_turn:
                audit_logger.info(f"Streaming de audio abortado por interrupción en turno [{current_turn}]")
                break

            audio_bytes = await self.tts.synthesize_async(sentence)

            if self._current_stream_cancelled or self._turn_counter != current_turn:
                break

            is_final = (idx == total_sentences - 1)

            if audio_bytes:
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await self._send_json({
                    "type": "audio",
                    "data": audio_b64,
                    "sentence_index": idx,
                    "total_sentences": total_sentences,
                    "is_final": is_final,
                })
            else:
                await self._send_json({
                    "type": "speech",
                    "text": sentence,
                    "sentence_index": idx,
                    "total_sentences": total_sentences,
                    "is_final": is_final,
                })

    async def _handle_text_control(self, raw_json: str) -> None:
        """Maneja mensajes de control JSON enviados por el cliente."""
        try:
            data = json.loads(raw_json)
            msg_type = data.get("type")

            if msg_type == "bot_playback_finished":
                self._is_bot_speaking = False
                await self._send_json({"type": "status", "state": "listening"})

            elif msg_type == "text_input":
                user_text = data.get("text", "").strip()
                if user_text:
                    await self._send_json({"type": "status", "state": "thinking"})
                    await self._send_json({"type": "transcript", "role": "user", "text": user_text})

                    reply = await asyncio.to_thread(self.agent.process_user_message, user_text)

                    for te in self.agent.last_tool_executions:
                        await self._send_json({
                            "type": "tool_executed",
                            "name": te.name,
                            "args": te.args,
                        })

                    await self._send_json({"type": "transcript", "role": "assistant", "text": reply})
                    await self._synthesize_and_stream(reply)

            elif msg_type == "ping":
                await self._send_json({"type": "pong"})

        except json.JSONDecodeError:
            pass

    async def _send_json(self, payload: dict[str, Any]) -> None:
        try:
            await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass
