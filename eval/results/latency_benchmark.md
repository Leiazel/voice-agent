# Reporte de Benchmark de Latencia Local (CPU)

- **Orquestador LLM:** `mock` (mide overhead puro de orquestación + guardrails + SQLite WAL)
- **Modelo STT Local:** `faster-whisper (base, int8 CPU)`
- **Modelo TTS Local:** `piper (es_AR-daniela-high, ONNX CPU)`
- **Fuente de Audio:** `Piper ONNX (es_AR-daniela-high) resampled to 16kHz PCM mono` (20/20 transcripciones válidas)

### Métricas de Latencia (20 turnos registrados)

| Etapa | Mínimo (ms) | Promedio (ms) | p50 (ms) | p95 (ms) | Máximo (ms) |
|---|---|---|---|---|---|
| STT (faster-whisper) | 3551.94 | 3723.59 | **3711.65** | **4081.16** | 4085.75 |
| LLM (Inferencia + Tools) | 0.25 | 8.36 | **1.56** | **64.42** | 73.01 |
| TTS (Síntesis de voz) | 1241.11 | 5524.88 | **4926.55** | **10841.37** | 11294.38 |
| **Punta a Punta (Total)** | 4837.74 | 9256.83 | **8721.97** | **14414.39** | 14895.77 |

