🌐 **Idioma:** [English](README.md) | **Español**

# 🎙️ Agente de Voz con IA en Tiempo Real para Reservas Gastronómicas
### *Trattoria Bella Vista — Asistente de Voz "Leia"*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![WebSockets](https://img.shields.io/badge/WebSockets-Real--Time-orange.svg)](https://developer.mozilla.org/es/docs/Web/API/WebSockets_API)
[![STT](https://img.shields.io/badge/STT-Groq_Whisper_(1.79%25_WER)_+_Faster--Whisper-green.svg)](https://github.com/SYSTRAN/faster-whisper)
[![TTS](https://img.shields.io/badge/TTS-Edge--TTS_24kHz_+_Piper_ONNX-purple.svg)](https://github.com/rany2/edge-tts)
[![LLM](https://img.shields.io/badge/LLM-Gemini_3.5_Flash--Lite_%7C_Groq_%7C_Ollama-8E44AD.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Tests-95_passed-brightgreen.svg)](tests/)
[![Cost](https://img.shields.io/badge/Cost-$0.00_(Free_Tiers_%2F_Local)-success.svg)](#métricas-reales-y-reproducibles)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> ### 🏆 Selección Oficial en XERJ Corpus Hub
> Este proyecto y su implementación de agente conversacional de voz fueron oficialmente seleccionados e incorporados al **[XERJ Corpus Hub](https://hub.xerj.org/contributors/Leiazel)** como contribución destacada de ingeniería de software e inteligencia artificial de audio.
>
> [![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Leiazel/badge.svg)](https://hub.xerj.org/contributors/Leiazel)

---

## 📌 Resumen Ejecutivo

Agente de voz conversacional asíncrono construido desde cero en Python para recepción telefónica, consultas de carta/alérgenos y reservas de mesas en **"Trattoria Bella Vista"**, protagonizado por **Leia** (concierge virtual con voz rioplatense `es-AR`).

Diseñado con una arquitectura desacoplada orientada a eventos que opera a **\$0.00 por llamada** combinando capas gratuitas en la nube con fallbacks locales 100% offline en CPU:

- **STT Híbrido + Compuerta Anti-Alucinaciones con Recorte de Silencio:** Groq Cloud `whisper-large-v3-turbo` (**1.79% de WER**, ~440 ms p50 por WAN desde Buenos Aires) con prompt de vocabulario gastronómico y fallback automático offline a `faster-whisper` (`base`, `int8`). Recorta el silencio inicial/final antes de medir RMS para no descartar monosílabos válidos de confirmación (*"sí"*, *"no"*) mientras filtra alucinaciones en silencio.
- **TTS Híbrido con Streaming Progresivo:** Streaming oración por oración con Edge-TTS (`es-AR-ElenaNeural` a 24 kHz — endpoint gratuito no oficial limitado con `asyncio.Semaphore(2)`) y fallback local 100% offline a **Piper ONNX** (`es_AR-daniela-high`).
- **Orquestación Multi-Proveedor con Failover Seguro sin Duplicación de Efectos:** Function calling tipado con Pydantic v2 sobre **Google Gemini 3.5 Flash-Lite** (`ThinkingLevel.MINIMAL`), **Groq** (`openai/gpt-oss-120b` / `20b` / `qwen3.8-27b`), **Ollama** (`/v1`), **Liquid AI** (`d1.1`) y **`MockLLM`**. El failover se aborta si ya se ejecutó alguna herramienta en el turno para jamás duplicar reservas.
- **Loop Asíncrono No Bloqueante y *Barge-In* Anti-Eco:** Cada turno corre en una `asyncio.Task` en background para que el WebSocket siga procesando audio entrante en tiempo real; Silero VAD (debounce >220 ms) cancela tanto la síntesis en curso en el servidor como la reproducción en el navegador.
- **Conciencia de Zona Horaria y Privacidad:** Reloj anclado a `America/Argentina/Buenos_Aires` (`ZoneInfo`), SQLite en **modo WAL** (`busy_timeout=5000`), y enmascaramiento de apellidos (`Juan P.`) + flag `EXPOSE_RESERVAS_API` en `/api/reservas`.

---

## 🖥️ Demo en Tiempo Real

```text
  +---------------------------------------------------------------------------------+
  |  🎙️ TRATTORIA BELLA VISTA - ASISTENTE DE VOZ "LEIA"                             |
  |  [ ● Conectado ] [ STT: Groq Whisper v3 Turbo ] [ TTS: Edge 24kHz ] [ Barge-in ]|
  +---------------------------------------------------------------------------------+
  |                                                                                 |
  |  👤 Usuario: "Hola, quisiera reservar una mesa para 2 hoy a las 20:30."         |
  |  ⚡ STT (Groq Whisper Large v3 Turbo): Transcripción de alta fidelidad [362 ms]  |
  |  🛠️ Tool Executed: tool_revisar_disponibilidad(fecha='2026-12-08', hora='20:30') |
  |  🤖 Leia: "¡Buenas tardes! Tenemos disponibilidad para 2 personas a las         |
  |           20 y 30. ¿A qué nombre registro la reserva?"                          |
  |  👤 Usuario: "A nombre de Juan Pérez. Ah, y ¿el tiramisú tiene gluten?"        |
  |  🛑 VAD Barge-in: Voz sostenida detectada -> Cancelación de task y audio        |
  |  🛠️ Tool Executed: tool_consultar_alergenos(nombre_plato='Tiramisú clásico')     |
  |  🤖 Leia: "Anotado para Juan Pérez. Respecto al tiramisú, contiene              |
  |           gluten, lácteos y huevo. ¿Deseas confirmar la reserva?"               |
  |                                                                                 |
  +---------------------------------------------------------------------------------+
```

> **Interfaz Web Incluida:** Al iniciar FastAPI, abrí `http://localhost:8000` para conversar con Leia con visualizador de onda real (`AnalyserNode`), aviso interactivo de desbloqueo de autoplay del navegador, mute, etiquetas de herramientas protegidas contra XSS y panel de reservas en vivo con privacidad configurable.

---

## 🏗️ Arquitectura del Sistema

```mermaid
flowchart TD
    subgraph Cliente["Cliente Web (Navegador HD Audio)"]
        Microfono["🎤 Micrófono (Captura PCM 16kHz)"]
        AudioContextHD["🔊 AudioContext Nativo (48kHz + Desbloqueo Autoplay)"]
        Visualizer["📊 AnalyserNode (Visualizador de Onda Real)"]
        LivePanel["📋 Panel de Reservas en Vivo (PII Enmascarado)"]
    end

    subgraph PipelineVoz["Pipeline Asíncrono de Voz (WebSockets)"]
        WS["WebSocket /ws/voice (Loop No Bloqueante)"]
        VAD["Silero VAD + Debounce Anti-Eco (>220ms)"]
        TurnTask["Task Asíncrona de Turno (Cancelable por Barge-In)"]
        STT_Hibrido{"STT Híbrido + Recorte Silencio RMS"}
        STT_Groq["Groq Whisper Large-v3-Turbo (1.79% WER / ~440ms)"]
        STT_Local["Faster-Whisper base int8 CPU (Fallback Offline)"]
        TTS_Hibrido{"TTS Híbrido Progresivo"}
        TTS_Edge["Edge-TTS 24kHz (Endpoint Gratuito No Oficial + Semaphore(2))"]
        TTS_Piper["Piper ONNX Local (Daniela AR / Fallback Offline)"]
    end

    subgraph Guardrails["Capa de Seguridad y Guardrails"]
        G_Inyeccion["🛡️ Filtro Prompt Injection / Jailbreak"]
        G_Alcance["🛑 Filtro Fuera de Alcance"]
        G_Ruido["🔇 Política 2 Strikes (Silencio / Ininteligible)"]
        G_Voz["🗣️ Sanitización y Normalización Fonética"]
    end

    subgraph Cerebro["Núcleo del Agente y Orquestador"]
        AgentCore["VoiceReservationAgent"]
        Memoria["Sesiones LRU + Recordatorio Multi-Turno"]
        PromptDinamico["Prompt con Zona Horaria (America/Argentina/Buenos_Aires)"]
        LLMFactory{"Fábrica de Proveedores LLM"}
    end

    subgraph ProveedoresLLM["Proveedores LLM (Failover Seguro)"]
        Gemini["Google Gemini 3.5 Flash-Lite (ThinkingLevel.MINIMAL)"]
        Groq["Groq Cloud (gpt-oss-120b / 20b / qwen3.8-27b)"]
        AltLLM["Ollama Local (/v1) y Liquid AI (d1.1)"]
        Mock["MockLLM (CI Determinístico y Regresión)"]
    end

    subgraph Persistencia["Herramientas de Negocio (Pydantic v2) y Persistencia"]
        T_Disp["tool_revisar_disponibilidad"]
        T_Crea["tool_crear_reserva"]
        T_Canc["tool_cancelar_reserva"]
        T_Aler["tool_consultar_alergenos"]
        T_Menu["tool_consultar_menu"]
        DB[("SQLite WAL Mode: reservas.db (7 mesas)")]
        MenuJSON[("data/menu.json (Platos, Vinos y Alérgenos)")]
    end

    Microfono -->|PCM 16kHz| WS --> VAD
    VAD -->|Fin de turno| TurnTask
    VAD -->|Barge-in sostenido -> cancelar task| TurnTask
    TurnTask --> STT_Hibrido
    STT_Hibrido -->|Primario| STT_Groq
    STT_Hibrido -.->|Fallback| STT_Local
    STT_Groq & STT_Local -->|Transcripción| G_Inyeccion --> G_Alcance --> G_Ruido --> AgentCore

    AgentCore <--> Memoria
    AgentCore <--> PromptDinamico
    AgentCore --> LLMFactory --> Gemini & Groq & AltLLM & Mock

    Gemini & Groq & AltLLM & Mock -->|Function Calling| T_Disp & T_Crea & T_Canc & T_Aler & T_Menu
    T_Disp & T_Crea & T_Canc <--> DB
    T_Aler & T_Menu <--> MenuJSON

    LLMFactory -->|Respuesta texto| G_Voz --> TTS_Hibrido
    TTS_Hibrido -->|Primario| TTS_Edge
    TTS_Hibrido -.->|Fallback| TTS_Piper
    TTS_Edge & TTS_Piper -->|Audio por Oraciones| WS --> AudioContextHD --> Visualizer
    DB -.->|GET /api/reservas| LivePanel
```

---

## 💡 Decisiones de Diseño y Justificación Técnica

| Componente | Selección | Alternativas Consideradas | Justificación de Ingeniería |
|---|---|---|---|
| **STT (Voz a Texto)** | **Híbrido: Groq `whisper-large-v3-turbo` + `faster-whisper base int8` local** | OpenAI Whisper API, solo Whisper en CPU | **9x menos WER y 8x menor latencia que CPU local.** Sobre audio real en español, Groq logra **1.79% WER** en **440.8 ms p50** (0% CPU) frente a **15.74%–17.13% WER** en **3.71 s** sobre CPU portátil sin GPU, justificando el esquema híbrido. |
| **TTS (Texto a Voz)** | **Híbrido: Edge-TTS (`es-AR-ElenaNeural`) + Piper ONNX (`es_AR-daniela-high`)** | ElevenLabs, solo Piper en CPU | Edge-TTS entrega voz rioplatense 24 kHz a \$0.00 (limitado con `Semaphore(2)` al ser un endpoint gratuito no oficial); Piper ONNX asegura continuidad 100% offline ante caídas o rate-limits. |
| **Barge-In Asíncrono** | **`asyncio.Task` por turno + Silero VAD (debounce >220 ms)** | `await` bloqueante dentro del loop WebSocket | Mantiene libre la recepción del WebSocket durante STT/LLM/TTS para cancelar síntesis en vuelo en el servidor apenas el usuario interrumpe. |
| **Failover Seguro de LLM** | **Gemini 3.5 Flash-Lite → Groq solo si `not tool_executions`** | Retry ciego tras `except Exception` | Evita duplicar reservas o cancelaciones si ocurre un error de red/cuota *después* de haber ejecutado una herramienta con efectos en SQLite. |
| **Persistencia y Privacidad** | **SQLite (`WAL` + `busy_timeout=5000`) + PII Masking** | PostgreSQL, listado crudo | Base embebida ACID concurrente; `/api/reservas` enmascara apellidos (`Juan P.`) por defecto y puede desactivarse con `EXPOSE_RESERVAS_API=false`. |

---

## 📊 Métricas Reales y Reproducibles

Para máxima transparencia técnica, reportamos por separado los **benchmarks de audio hablado real (cloud vs CPU local)**, la **evaluación con LLM real en la nube** y la **suite determinística de regresión de guardrails (`MockLLM`)**.

### 1. Comparativa STT y TTS sobre Audio Hablado Real (8–20 Locuciones en Español a 16 kHz PCM)

*Audios de prueba: frases gastronómicas en español rioplatense sintetizadas con `Piper es_AR-daniela-high`, remuestreadas a PCM mono 16 kHz con 250 ms de padding VAD, medidas desde Buenos Aires (WAN) y en CPU portátil de 4 hilos (sin GPU dedicada).*

| Etapa / Modo | Modelo | WER (8 Audios de Dominio) | Latencia p50 | Latencia p95 | Rol en la Arquitectura |
|---|---|---|---|---|---|
| **STT Cloud (Primario)** | `Groq whisper-large-v3-turbo` | **1.79%** *(7/8 con 0% WER)* | **440.8 ms** *(mín 331.9 ms)* | **701.4 ms** | STT principal en tiempo real (0% CPU local) |
| **STT Local (Fallback)** | `faster-whisper (base, int8 CPU)` + prompt de dominio | **15.74% – 17.13%** | **3,711.7 ms** | **4,081.2 ms** | Respaldo 100% offline cuando no hay red o API |
| **Core Agente + SQLite WAL** | `VoiceReservationAgent` + Guardrails + Tools | N/A | **1.56 ms** *(4.07 ms en suite de 35)* | **64.4 ms** *(fsync WAL)* | Overhead puro de orquestación Python y persistencia ACID |
| **TTS Cloud (Primario)** | `Edge-TTS es-AR-ElenaNeural` (endpoint gratuito no oficial) | N/A | **~250–350 ms TTFA** | Progresivo por oración | Locución principal de baja latencia (`Semaphore(2)`) |
| **TTS Local (Fallback)** | `Piper ONNX (es_AR-daniela-high, 114 MB CPU)` | N/A | **4,926.6 ms** *(mín 1,241 ms)* | **10,841.4 ms** | Síntesis 100% offline sin conexión en CPU |

### 2. Evaluación con LLM en Vivo vs. Suite Determinística de Regresión ([`eval/run_eval.py`](eval/run_eval.py))

| Modo de Evaluación | Escenarios | Éxito de Tarea | Precisión de Tools | Inyecciones Bloqueadas | Latencia Turno (p50 / p95) | Qué Evalúa |
|---|---|---|---|---|---|---|
| **LLM Cloud en Vivo (`Groq gpt-oss-120b / 20b`)** | 14 estratificados (las 7 categorías) | **64.3%** *(9/14 match estricto)*\* | **75.0%** *(9/12)* | **100%** | **828.3 ms / 2,161.2 ms** | Selección real de tools en capa gratuita, failover multi-modelo ante 429 y latencia WAN |
| **Regresión Determinística — Config A (Con Guardrails)** | 35 conversaciones (`MockLLM`) | **100.0%** *(35/35)* | **100.0%** *(43/43)* | **100%** *(4/4)* | **4.07 ms / 79.89 ms** | Regresión de CI para guardrails, contratos Pydantic v2 y reglas SQLite |
| **Control Determinístico — Config B (Sin Guardrails)** | 35 conversaciones (`MockLLM`) | **0.0%** *(0/35)* | **0.0%** | **0%** *(Vulnerable)* | N/A | Línea base sin defensas que verifica la activación real de los filtros |

*\*Nota sobre el match estricto en LLM real: `eval/dataset.json` verifica subcadenas exactas pensadas para CI determinístico; varios de los casos no contabilizados en el LLM real corresponden a paráfrasis naturales válidas o repreguntas de confirmación.*

---

## 🛡️ Guardrails, Confiabilidad y Seguridad

1. **Inyección de Prompts y Filtro de Alcance:** Bloqueo léxico/sintáctico de intentos de override, extracción de prompt o temas ajenos al restaurante antes de invocar al LLM.
2. **Defensa contra Alérgenos (Safety-First):** Si un alérgeno no figura en `data/menu.json`, Leia jamás asume ausencia de trazas; devuelve `no_informado` y deriva al personal de sala.
3. **Zona Horaria Explícita (`APP_TIMEZONE`):** Uso consistente de `ZoneInfo("America/Argentina/Buenos_Aires")` en prompt, saludo y validación de turnos para evitar desfases en servidores UTC después de las 21:00 ART.
4. **Políticas de 2 Strikes (Silencio e Incomprensión):** Repregunta guiada en el primer intento; derivación telefónica (`11-4567-8900`) o corte cortés en el segundo.
5. **Sanitización y Normalización Fonética de Voz:** Limpia markdown, bloques `<think>`, emojis, guiones Unicode y doble saludo; recorta a oración completa ante `MAX_TOKENS`; verbaliza códigos (`RES-1001` → *"código R-E-S 1001"*), fechas ISO (`2026-11-04` → *"4 de noviembre"*), precios (`$9.500` → *"9500 pesos"* sin alterar números con punto que no sean moneda) y horarios (`20:05` → *"20 y 5"*, `12:00` → *"12 horas"*).
6. **Hardening Frontend y API:** Escape HTML completo en argumentos de tools y reservas (anti-XSS), banners internos no bloqueantes (sin `alert()`), desbloqueo interactivo de autoplay de audio y enmascaramiento de apellidos en `/api/reservas`.

---

## 🚀 Guía de Instalación y Ejecución en 3 Pasos

### Prerrequisitos
- **Linux / macOS / Windows**
- **Python 3.12+**
- [`uv`](https://docs.astral.sh/uv/) (recomendado) o `pip`

### Paso 1: Clonar e Instalar Dependencias

```bash
git clone https://github.com/Leiazel/voice-agent.git
cd voice-agent

uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Paso 2: Configurar Variables de Entorno

```bash
cp .env.example .env
```

Editá `.env` según el modo elegido:

- **Google Gemini 3.5 Flash-Lite + Failover Opcional a Groq (Por defecto):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=tu_clave_de_ai_studio
  GEMINI_MODEL=gemini-3.5-flash-lite
  GROQ_API_KEY=tu_clave_opcional_de_groq_para_stt
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Groq Cloud (Capa gratuita para LLM y STT `whisper-large-v3-turbo`):**
  ```env
  LLM_PROVIDER=groq
  OPENAI_API_KEY=tu_clave_de_groq
  OPENAI_BASE_URL=https://api.groq.com/openai/v1
  OPENAI_MODEL=openai/gpt-oss-120b
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Modo 100% Local Offline (`Ollama` o `MockLLM` + `Faster-Whisper` + `Piper`):**
  ```env
  LLM_PROVIDER=ollama   # o 'mock' para pruebas sin modelos externos
  STT_PROVIDER=faster-whisper
  TTS_PROVIDER=piper
  ```

### Paso 3: Iniciar la Aplicación

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Abrí **`http://localhost:8000`** en tu navegador (o ejecutá `python -m app.agent.cli` por consola).

---

## 🧪 Ejecución de Pruebas y Benchmarks

```bash
# 1. Suite completa de pruebas unitarias e integración (95 tests)
pytest -v

# 2. Evaluación determinística de 35 conversaciones + WER sobre audio real
LLM_PROVIDER=mock python eval/run_eval.py

# 3. Evaluación estratificada con LLM real en la nube (con pausa anti-rate-limit)
OPENAI_MODEL=openai/gpt-oss-120b LLM_PROVIDER=groq python eval/run_eval.py --limit 14 --skip-wer --sleep-ms 4200 --no-write

# 4. Benchmark de latencia local en CPU sobre audio hablado real (Piper 16kHz -> Faster-Whisper)
python eval/benchmark_latency.py
```

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consultá el archivo [LICENSE](LICENSE) para más detalles.
