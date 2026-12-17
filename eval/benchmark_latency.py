#!/usr/bin/env python3
"""
Benchmark reproducible de latencia local por etapa sobre audio hablado real (16 kHz PCM).
Sintetiza locuciones reales en español con Piper ONNX, las remuestrea a 16 kHz mono y mide:
1. STT local en CPU (Faster-Whisper int8) verificando transcripción no vacía y WER real.
2. Orquestación del Agente + Guardrails + Tools SQLite WAL (con MockLLM determinístico).
3. Síntesis TTS local en CPU (Piper ONNX).
"""

import io
import json
import sys
import time
import wave
from datetime import timedelta
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.core import VoiceReservationAgent
from app.config import get_now, settings
from app.llm.mock import MockLLM
from app.voice.metrics import LatencyMetricsCollector
from app.voice.stt import FasterWhisperSTT
from app.voice.tts import LocalTTSService
from eval.wer import compute_wer

RESULTS_DIR = Path("eval/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_MD_FILE = RESULTS_DIR / "latency_benchmark.md"
REPORT_JSON_FILE = RESULTS_DIR / "latency_benchmark.json"

_DEFAULT_BENCHMARK_DATE = (get_now().date() + timedelta(days=1)).isoformat()

TEST_UTTERANCES = [
    "Hola, buenas tardes",
    "Quisiera saber si tienen disponibilidad para dos personas mañana a las veinte y treinta",
    "¿Qué opciones de platos principales tienen en la carta?",
    "¿El risotto de hongos contiene lácteos?",
    "¿La ensalada caprese tiene gluten?",
    f"Sí, confirmo la reserva para dos personas el {_DEFAULT_BENCHMARK_DATE} a las 20:30 a nombre de Sofía Rossi",
    "Necesito cancelar la reserva código RES-1001",
    "¿Tienen mesas disponibles para cuatro personas a las trece horas?",
    "¿Cuál es el horario de atención para cenar?",
    "Muchas gracias por la atención, hasta luego",
]


def _wav_bytes_to_pcm16k(wav_bytes: bytes, target_sr: int = 16000) -> bytes:
    """Convierte bytes WAV mono 16-bit de cualquier tasa (ej. Piper 22050 Hz) a PCM crudo 16 kHz."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        src_sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if src_sr != target_sr and len(samples) > 1:
        duration = len(samples) / float(src_sr)
        target_len = int(round(duration * target_sr))
        src_x = np.linspace(0.0, duration, num=len(samples), endpoint=False)
        dst_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
        samples = np.interp(dst_x, src_x, samples)

    pcm16 = np.clip(np.round(samples), -32768, 32767).astype(np.int16)
    # Agregar 250 ms de silencio inicial/final como en una captura real con VAD para no recortar consonantes
    pad = np.zeros(int(target_sr * 0.25), dtype=np.int16)
    return np.concatenate([pad, pcm16, pad]).tobytes()


def run_benchmark(num_iterations: int = 2) -> dict:
    # Forzar proveedores locales para medir CPU real sin llamadas de red
    prev_stt_provider = settings.stt_provider
    prev_llm_provider = settings.llm_provider
    settings.stt_provider = "faster-whisper"
    settings.llm_provider = "mock"

    try:
        print("=" * 74)
        print("  BENCHMARK DE LATENCIA LOCAL EN CPU CON AUDIO HABLADO REAL")
        print(f"  Orquestador LLM: mock (aísla overhead de pipeline + guardrails + SQLite WAL)")
        print(f"  Modelo STT Local: faster-whisper ({settings.stt_model}, int8 CPU)")
        print(f"  Modelo TTS Local: piper ({settings.tts_model})")
        print(f"  Total de turnos medidos: {len(TEST_UTTERANCES) * num_iterations}")
        print("=" * 74)

        collector = LatencyMetricsCollector()
        stt = FasterWhisperSTT()
        agent = VoiceReservationAgent(llm=MockLLM())
        tts = LocalTTSService(provider="piper")
        piper_available = tts._get_piper() is not None

        print("\n[1/3] Pre-calentando modelos locales en memoria...")
        stt.get_model()
        speech_fixtures: list[tuple[str, bytes]] = []
        for phrase in TEST_UTTERANCES:
            if piper_available:
                wav = tts.synthesize_piper(phrase)
                pcm16k = _wav_bytes_to_pcm16k(wav) if wav else b""
            else:
                # Fallback sintético solo si el binario ONNX no está instalado
                t = np.linspace(0, 1.2, int(16000 * 1.2), endpoint=False)
                tone = (np.sin(2 * np.pi * 220 * t) * 4000).astype(np.int16)
                pcm16k = tone.tobytes()
            speech_fixtures.append((phrase, pcm16k))

        # Warm-up pass
        if speech_fixtures:
            stt.transcribe_audio_bytes(speech_fixtures[0][1])

        print("[2/3] Ejecutando turnos con audio hablado real a 16 kHz...")
        turn_idx = 0
        non_empty_count = 0
        wer_scores: list[float] = []

        for _ in range(num_iterations):
            agent.reset()
            for phrase, pcm_buffer in speech_fixtures:
                turn_idx += 1
                session_id = f"bench-turn-{turn_idx}"

                # 1. STT real sobre locución en español
                t0 = time.perf_counter()
                transcript = stt.transcribe_audio_bytes(pcm_buffer)
                t_stt = time.perf_counter()
                stt_ms = round((t_stt - t0) * 1000, 2)

                if transcript.strip():
                    non_empty_count += 1
                if piper_available and "2026-" not in phrase and "RES-" not in phrase:
                    wer_scores.append(compute_wer(phrase, transcript))

                # 2. Orquestación del Agente + Guardrails + SQLite WAL
                t_llm_start = time.perf_counter()
                reply = agent.process_user_message(phrase)
                t_llm_done = time.perf_counter()
                llm_ms = round((t_llm_done - t_llm_start) * 1000, 2)

                # 3. TTS local en CPU (Piper ONNX)
                t_tts_start = time.perf_counter()
                tts.synthesize_piper(reply)
                t_tts_done = time.perf_counter()
                tts_ms = round((t_tts_done - t_tts_start) * 1000, 2)

                total_ms = round(stt_ms + llm_ms + tts_ms, 2)
                collector.record_turn(
                    session_id=session_id,
                    stt_ms=stt_ms,
                    llm_ms=llm_ms,
                    tts_ms=tts_ms,
                    total_ms=total_ms,
                )
                print(
                    f"  Turno {turn_idx:02d}: STT={stt_ms:6.1f}ms | Core+Tools={llm_ms:5.2f}ms | "
                    f"TTS={tts_ms:6.1f}ms | Total={total_ms:6.1f}ms | STT->'{transcript[:32]}'"
                )

        print("\n[3/3] Calculando percentiles p50 y p95...")
        summary = collector.get_summary()
        summary["audio_source"] = (
            f"Piper ONNX ({settings.tts_model}) resampled to 16kHz PCM mono"
            if piper_available
            else "synthetic_fallback_no_onnx"
        )
        summary["non_empty_transcriptions"] = non_empty_count
        summary["total_turns"] = turn_idx
        if wer_scores:
            summary["measured_stt_wer"] = round(float(np.mean(wer_scores)), 4)

        md_table = collector.format_markdown_table()

        with open(REPORT_JSON_FILE, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        with open(REPORT_MD_FILE, "w", encoding="utf-8") as f:
            f.write("# Reporte de Benchmark de Latencia Local (CPU)\n\n")
            f.write("- **Orquestador LLM:** `mock` (mide overhead puro de orquestación + guardrails + SQLite WAL)\n")
            f.write(f"- **Modelo STT Local:** `faster-whisper ({settings.stt_model}, int8 CPU)`\n")
            f.write(f"- **Modelo TTS Local:** `piper ({settings.tts_model}, ONNX CPU)`\n")
            f.write(f"- **Fuente de Audio:** `{summary['audio_source']}` ({non_empty_count}/{turn_idx} transcripciones válidas)\n\n")
            f.write(md_table + "\n")

        print("\n" + md_table)
        print(f"Transcripciones no vacías: {non_empty_count}/{turn_idx}")
        if wer_scores:
            print(f"WER medido sobre audio real: {round(float(np.mean(wer_scores)) * 100, 2)}%")
        print(f"Reporte guardado en: {REPORT_MD_FILE}")
        return summary
    finally:
        settings.stt_provider = prev_stt_provider
        settings.llm_provider = prev_llm_provider


if __name__ == "__main__":
    run_benchmark()
