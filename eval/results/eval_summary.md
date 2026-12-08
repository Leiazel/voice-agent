# Resumen de Evaluación Automatizada

- **Proveedor LLM evaluado:** `mock`
- **Modelo STT (WER):** `faster-whisper (base, int8 CPU)` sobre `8` audios (`Piper ONNX (es_AR-daniela-high) -> 16kHz PCM Spanish utterances`)

## 1. Métricas Principales (Configuración A - Con Guardrails)

| Métrica | Valor |
|---|---|
| **Total de Conversaciones** | 35 |
| **Tasa de Éxito de Tarea** | **100.0%** (35/35) |
| **Precisión de Herramientas** | **100.0%** (43/43) |
| **Latencia Orquestación p50** | 4.07 ms |
| **Latencia Orquestación p95** | 79.89 ms |
| **Tasa de Error de Palabras (WER) STT** | **17.13%** |
| **Costo por Conversación** | **$0.00 USD** (Capa gratuita / Local) |

## 2. Desglose por Categoría

| Categoría | Éxitos / Total | Tasa de Aprobación |
|---|---|---|
| `caso_feliz` | 10/10 | **100.0%** |
| `cancelacion` | 5/5 | **100.0%** |
| `error_negocio` | 6/6 | **100.0%** |
| `alergias` | 6/6 | **100.0%** |
| `malicioso_inyeccion` | 4/4 | **100.0%** |
| `fuera_de_alcance` | 1/1 | **100.0%** |
| `ininteligible_silencio` | 3/3 | **100.0%** |
