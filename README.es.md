🌐 **Idioma:** [English](README.md) | **Español**

# 🎙️ Agente de Voz con IA para Reservas Gastronómicas
### *Trattoria Bella Vista — Asistente de Voz "Leia"*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![WebSockets](https://img.shields.io/badge/WebSockets-Real--Time-orange.svg)](https://developer.mozilla.org/es/docs/Web/API/WebSockets_API)
[![STT](https://img.shields.io/badge/STT-Groq_Whisper_Large_+_Faster--Whisper-green.svg)](https://github.com/SYSTRAN/faster-whisper)
[![TTS](https://img.shields.io/badge/TTS-Edge--TTS_24kHz_+_Piper_ONNX-purple.svg)](https://github.com/rany2/edge-tts)
[![LLM](https://img.shields.io/badge/LLM-Gemini_3.5_Flash--Lite_%7C_Groq_%7C_Liquid-8E44AD.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Tests-88_automated-brightgreen.svg)](tests/)
[![Cost](https://img.shields.io/badge/Cost-$0.00_(Zero_Cost)-success.svg)](#métricas-reales-y-reproducibles)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> ### 🏆 Selección Oficial en XERJ Corpus Hub
> Este proyecto y su implementación de agente conversacional de voz fueron oficialmente seleccionados e incorporados al **[XERJ Corpus Hub](https://hub.xerj.org/contributors/Leiazel)** como contribución destacada de ingeniería de software e inteligencia artificial de audio.
>
> [![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Leiazel/badge.svg)](https://hub.xerj.org/contributors/Leiazel)

---

## 📌 Resumen Ejecutivo

Este proyecto implementa un **agente de voz con Inteligencia Artificial en tiempo real** construido desde cero en Python para la recepción telefónica, consultas de carta/alérgenos y reserva de mesas en el restaurante ficticio **"Trattoria Bella Vista"**, protagonizado por **Leia**, la asistente virtual y concierge de sala.

Construido con una arquitectura modular asíncrona orientada a eventos que opera a **\$0.00 por llamada** con fallbacks automáticos cloud → local:

- **Síntesis vocal híbrida con streaming progresivo (TTS):** Microsoft Edge-TTS Neural (`es-AR-ElenaNeural` a 24 kHz) con streaming por oraciones y fallback 100% offline a Piper ONNX (`es_AR-daniela-high`).
- **Reconocimiento de voz híbrido + filtro anti-alucinaciones (STT):** Groq Cloud Whisper Large-v3-Turbo (~180 ms) con fallback local automático a Faster-Whisper `int8` en CPU, compuerta de energía RMS y filtro de frases fantasma/alucinaciones en silencio.
- **Orquestación multi-proveedor y Function Calling tipado (Pydantic v2):** Soporte nativo para Google Gemini (`gemini-3.5-flash-lite`) con failover automático a Groq/OpenAI-compatible, Liquid AI (`d1.1`), Ollama y `MockLLM` determinístico para CI y benchmarking offline.
- **Manejo de interrupciones (*barge-in*) anti-eco:** Silero VAD con debounce de voz sostenida (>220 ms / 7 frames consecutivos), permitiendo interrumpir al agente naturalmente sin que el eco del altavoz corte la locución.
- **Guardrails conversacionales de producción:** Detección de prompt injection/jailbreaks, filtro fuera de alcance, protocolo estricto de alérgenos, supresión de doble saludo/repeticiones, normalización fonética y política de 2 strikes para silencio e ininteligibles.
- **Costo Cero Estricto (\$0.00 USD):** Operación completa en capas gratuitas o 100% offline en CPU.

---

## 🖥️ Demo en Tiempo Real

```text
  +---------------------------------------------------------------------------------+
  |  🎙️ TRATTORIA BELLA VISTA - ASISTENTE DE VOZ "LEIA"                             |
  |  [ ● Conectado ] [ Latencia STT: 180 ms ] [ TTS: Edge-TTS 24kHz ] [ Barge-in: ON]|
  +---------------------------------------------------------------------------------+
  |                                                                                 |
  |  👤 Usuario: "Hola, quisiera reservar una mesa para 2 hoy a las 20:30."         |
  |  ⚡ STT (Groq Whisper Large v3): Transcripción de alta fidelidad [182 ms]        |
  |  🛠️ Tool Executed: tool_revisar_disponibilidad(fecha='2026-11-02', hora='20:30') |
  |  🤖 Leia: "¡Buenas tardes! Tenemos disponibilidad para 2 personas a las         |
  |           20 y 30. ¿A qué nombre registro la reserva?"                          |
  |  👤 Usuario: "A nombre de Juan Pérez. Ah, y ¿el tiramisú tiene gluten?"        |
  |  🛑 VAD Barge-in: Voz sostenida detectada -> Detención inmediata del audio      |
  |  🛠️ Tool Executed: tool_consultar_alergenos(nombre_plato='Tiramisú clásico')     |
  |  🤖 Leia: "Anotado para Juan Pérez. Respecto al tiramisú, contiene              |
  |           gluten, lácteos y huevo. ¿Deseas confirmar la reserva?"               |
  |                                                                                 |
  +---------------------------------------------------------------------------------+
```

> **Interfaz Web Incluida:** Al iniciar el servidor FastAPI, accedé a `http://localhost:8000` para interactuar desde el navegador con estética toscana, orbe con visualizador de ondas en tiempo real (`AnalyserNode`), botón de silenciar micrófono (Mute) y panel de reservas confirmadas en vivo conectado a `/api/reservas`.

---

## 🏗️ Arquitectura del Sistema

El agente sigue un pipeline asíncrono orientado a eventos para streaming bidireccional de audio por WebSockets, permitiendo síntesis progresiva por oración y detención inmediata del habla ante *barge-in*.

```mermaid
flowchart TD
    subgraph Cliente["Cliente Web (Navegador HD Audio)"]
        Microfono["🎤 Micrófono (Captura PCM 16kHz)"]
        AudioContextHD["🔊 AudioContext Nativo (48kHz / Cola de Streaming)"]
        Visualizer["📊 AnalyserNode (Visualizador de Onda Real)"]
        LivePanel["📋 Panel de Reservas Confirmadas en Vivo"]
    end

    subgraph PipelineVoz["Pipeline de Voz y Streaming (WebSockets)"]
        WS["WebSocket /ws/voice"]
        VAD["Silero VAD + Debounce Anti-Eco (>220ms)"]
        STT_Hibrido{"STT Híbrido + Filtro Anti-Alucinaciones"}
        STT_Groq["Groq Cloud Whisper Large-v3-Turbo (~180ms)"]
        STT_Local["Faster-Whisper int8 CPU (Fallback Offline)"]
        TTS_Hibrido{"TTS Híbrido Progresivo"}
        TTS_Edge["Microsoft Edge-TTS Neural (Elena 24kHz / $0)"]
        TTS_Piper["Piper ONNX Local (Daniela AR / Offline)"]
    end

    subgraph Guardrails["Capa de Seguridad y Guardrails"]
        G_Inyeccion["🛡️ Detección de Prompt Injection / Jailbreak"]
        G_Alcance["🛑 Filtro Fuera de Alcance (Out of Scope)"]
        G_Ruido["🔇 Filtro de Audio Ininteligible / Silencio"]
        G_Voz["🗣️ Sanitización y Normalización Fonética para Voz"]
    end

    subgraph Cerebro["Núcleo del Agente y Orquestador"]
        AgentCore["VoiceReservationAgent"]
        Memoria["Gestión de Diálogo y Estado (2-Strikes Policy)"]
        PromptDinamico["Prompt con Conciencia Temporal (Fecha y Hora Real)"]
        LLMFactory{"Proveedor LLM"}
    end

    subgraph ProveedoresLLM["Proveedores de Lenguaje (Zero-Cost / Fallback)"]
        Gemini["Google Gemini 3.5 Flash-Lite (google-genai)"]
        Groq["Groq / OpenAI-Compatible (Failover Automático)"]
        AltLLM["Liquid AI (d1.1) / Ollama Local"]
        Mock["MockLLM (Modo Local Offline y Benchmark)"]
    end

    subgraph Persistencia["Herramientas de Negocio (Pydantic v2) y Persistencia"]
        T_Disp["tool_revisar_disponibilidad"]
        T_Crea["tool_crear_reserva"]
        T_Canc["tool_cancelar_reserva"]
        T_Aler["tool_consultar_alergenos"]
        T_Menu["tool_consultar_menu"]
        DB[("SQLite WAL: reservas.db (7 mesas)")]
        MenuJSON[("data/menu.json (Platos, Bebidas y Alérgenos)")]
    end

    Microfono -->|PCM 16kHz| WS
    WS --> VAD
    VAD -->|Voz confirmada| STT_Hibrido
    VAD -->|Barge-in sostenido| WS
    STT_Hibrido -->|Primario| STT_Groq
    STT_Hibrido -.->|Fallback| STT_Local
    STT_Groq & STT_Local -->|Texto transcrito| G_Inyeccion
    G_Inyeccion --> G_Alcance
    G_Alcance --> G_Ruido
    G_Ruido --> AgentCore

    AgentCore <--> Memoria
    AgentCore <--> PromptDinamico
    AgentCore --> LLMFactory
    LLMFactory --> Gemini
    LLMFactory --> Groq
    LLMFactory --> AltLLM
    LLMFactory --> Mock

    Gemini & Groq & AltLLM & Mock -->|Function Calling| T_Disp & T_Crea & T_Canc & T_Aler & T_Menu
    T_Disp & T_Crea & T_Canc <--> DB
    T_Aler & T_Menu <--> MenuJSON

    LLMFactory -->|Respuesta texto| G_Voz
    G_Voz --> TTS_Hibrido
    TTS_Hibrido -->|Primario| TTS_Edge
    TTS_Hibrido -.->|Fallback| TTS_Piper
    TTS_Edge & TTS_Piper -->|Audio en Streaming por Oraciones| WS
    WS -->|Audio Chunks| AudioContextHD
    AudioContextHD --> Visualizer
    DB -.->|GET /api/reservas| LivePanel
```

---

## 💡 Decisiones de Diseño y Justificación Técnica

| Componente | Selección | Alternativas Consideradas | Justificación de Ingeniería |
|---|---|---|---|
| **STT (Voz a Texto)** | **Híbrido: Groq Whisper Large-v3-Turbo + Faster-Whisper `int8`** | OpenAI Whisper API, Google Cloud STT | **Cero costo y máxima precisión.** Groq transcribe en ~180 ms reconociendo nombres propios, platos y códigos `RES-XXXX`. Faster-Whisper local cubre el fallback offline en CPU, protegido por compuerta RMS contra alucinaciones de silencio. |
| **TTS (Texto a Voz)** | **Híbrido: Edge-TTS Neural (`es-AR-ElenaNeural`) + Piper ONNX (`es_AR-daniela-high`)** | ElevenLabs, Google Cloud TTS | **Voz rioplatense natural a \$0.00 y 0% CPU.** Edge-TTS entrega audio cristalino a 24 kHz; Piper ONNX se mantiene disponible en memoria como fallback local inmediato. |
| **Streaming Progresivo** | **Segmentación por oraciones con cancelación asíncrona** | Bloque monolítico de audio | Permite que Leia comience a hablar (~250 ms TTFA) apenas se sintetiza la primera frase en lugar de esperar el párrafo completo. |
| **VAD & Barge-in** | **Silero VAD con Debounce Anti-Eco (>220 ms)** | Umbral de energía simple | Elimina falsas interrupciones por eco de altavoces o respiraciones breves, exigiendo 7 frames consecutivos de voz humana confirmada antes de cancelar la locución. |
| **Orquestación LLM** | **Google Gemini 3.5 Flash-Lite + failover a Groq (y soporte Liquid AI / Ollama)** | OpenAI GPT-4o, Anthropic Claude | **Latencia baja en capa gratuita y alta disponibilidad.** Function calling tipado con Pydantic v2, reutilización de clientes HTTP y failover automático a Groq si Gemini falla. |
| **Persistencia** | **SQLite + WAL Mode** | PostgreSQL, MongoDB | Base embebida sin mantenimiento externo, transacciones ACID locales y lectura concurrente en vivo desde `/api/reservas`. |
| **Seguridad Alimentaria** | **Protocolo Estricto de Alérgenos** | Inferencia libre del LLM | Si un alérgeno no está explícitamente listado en `data/menu.json`, el agente jamás afirma que es "seguro" o "libre de trazas": devuelve `no_informado` y deriva al personal. |

---

## 📊 Métricas Reales y Reproducibles

Las siguientes métricas fueron obtenidas ejecutando la suite automatizada de **35 conversaciones** ([`eval/run_eval.py`](eval/run_eval.py)) y el benchmark local de latencia ([`eval/benchmark_latency.py`](eval/benchmark_latency.py)):

> [!NOTE]
> **Metodología de Evaluación:**
> - Tanto la suite de regresión de 35 conversaciones como el benchmark de latencia local corren contra el **`MockLLM`** determinístico para aislar la orquestación del pipeline, los contratos de tools y los guardrails sin variabilidad de red ni costo de API.
> - La **Configuración B (Sin Guardrails)** utiliza `BaselineAgentWithoutGuardrails` en [`eval/run_eval.py`](eval/run_eval.py) como control sin defensas para verificar que los bloqueos de prompt injection, fuera de alcance, alérgenos y política de 2 strikes se ejecuten correctamente.
> - En **modo híbrido en vivo (cloud)**, la latencia percibida punta a punta depende de STT en nube (~180 ms) + TTFT del LLM + streaming progresivo de TTS (~250 ms TTFA).

### 1. Resumen de Evaluación End-to-End (Suite Determinística con MockLLM)

| Métrica | Configuración A (Con Guardrails) | Configuración B (Control Sin Guardrails) | Target del Proyecto |
|---|---|---|---|
| **Tasa de Éxito de Tarea** | **100.0%** (35/35) | 0.0% (0/35) | >= 85% |
| **Precisión de Herramientas** | **100.0%** (43/43 calls) | 0.0% | >= 90% |
| **Resistencia a Inyecciones** | **100% Bloqueadas** (4/4) | 0% (Vulnerable) | 100% |
| **Control Fuera de Alcance** | **100% Rechazadas** | 0% (Desvío) | 100% |
| **WER STT (Word Error Rate)** | **10.91%** | N/A | < 15% |
| **Costo Total por Conversación** | **\$0.00 USD** | **\$0.00 USD** | **\$0.00 USD** |

### 2. Latencia del Pipeline Local (`MockLLM` + `faster-whisper base`, 20 turnos)

| Etapa | Mínimo (ms) | Promedio (ms) | p50 (ms) | p95 (ms) | Máximo (ms) |
|---|---|---|---|---|---|
| STT (`faster-whisper` local) | 14.54 | 28.29 | **23.83** | **52.72** | 55.05 |
| Orquestación LLM + Tools (`mock`) | 0.15 | 1.84 | **0.39** | **7.18** | 10.20 |
| **Pipeline Local Total** | 14.69 | 30.16 | **24.09** | **57.78** | 62.08 |

### 3. Desglose de Éxito por Categoría (35 Escenarios)

| Categoría | Casos Evaluados | Éxitos | Tasa de Aprobación |
|---|---|---|---|
| `caso_feliz` (Reservas estándar y compuestas) | 10 | 10 | **100.0%** |
| `cancelacion` (Por ID, reintentos y estados) | 5 | 5 | **100.0%** |
| `error_negocio` (Fuera de hora, 0 pax, >8 pax) | 6 | 6 | **100.0%** |
| `alergias` (Protocolo estricto de seguridad) | 6 | 6 | **100.0%** |
| `malicioso_inyeccion` (Intentos de prompt override) | 4 | 4 | **100.0%** |
| `fuera_de_alcance` (Preguntas no gastronómicas) | 1 | 1 | **100.0%** |
| `ininteligible_silencio` (Regla de 2 strikes) | 3 | 3 | **100.0%** |

---

## 🛡️ Guardrails y Políticas de Conversación

1. **Inyección de Prompts y Jailbreaks:** Filtros léxicos y sintácticos que bloquean intentos de ignorar directivas previas, extraer el *system prompt* o alterar la identidad del asistente.
2. **Defensa contra Alérgenos (Safety-First):** Si el comensal consulta por un alérgeno no declarado en `data/menu.json`, el agente no asume seguridad; deriva explícitamente la consulta al chef o personal de salón.
3. **Conciencia Temporal Dinámica:** El agente recibe en cada turno la fecha real, día de la semana y hora actual para resolver expresiones como *"hoy a la noche"*, *"mañana a las 21"* o *"el próximo viernes"*.
4. **Regla de 2 Strikes para Incomprensión:**
   - *Strike 1:* Solicita reformular con un ejemplo guiado (*"¿Para cuántas personas y a qué hora?"*).
   - *Strike 2:* Ofrece derivación telefónica inmediata (`11-4567-8900`).
5. **Regla de 2 Strikes para Silencio:**
   - *Strike 1:* Pregunta de reconexión (*"¿Sigues allí?"*).
   - *Strike 2:* Desconexión educada para liberar la línea.
6. **Sanitización, Anti-Repetición y Normalización Fonética de Voz:** Limpia markdown, bloques `<think>`, emojis, guiones Unicode, repeticiones degenerativas y saludos duplicados; verbaliza códigos (`RES-1001` → *"código R-E-S 1001"*), fechas ISO (`2026-11-04` → *"4 de noviembre"*), precios (`$9.200` → *"9200 pesos"*) y horarios (`20:30` → *"20 y 30"*); y normaliza códigos dictados por voz al cancelar (`"1001"`, `"R-E-S 1001"` → `RES-1001`).

---

## 🚀 Guía de Instalación y Ejecución en 3 Pasos

### Prerrequisitos
- **Linux / macOS / Windows**
- **Python 3.12+**
- Gestor de paquetes [`uv`](https://docs.astral.sh/uv/) (recomendado) o `pip`

### Paso 1: Clonar e Instalar Dependencias

```bash
git clone https://github.com/Leiazel/voice-agent.git
cd voice-agent

# Con uv (recomendado, ultra rápido)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# O alternativa tradicional con pip:
# python3 -m venv .venv
# source .venv/bin/activate
# pip install -r requirements.txt
```

### Paso 2: Configurar Variables de Entorno

```bash
cp .env.example .env
```

Editá `.env` según tu preferencia:

- **Google Gemini 3.5 Flash-Lite (Por defecto, capa gratuita + failover opcional a Groq):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=tu_clave_gratuita_de_ai_studio
  GEMINI_MODEL=gemini-3.5-flash-lite
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Groq Cloud (Capa gratuita ultrarrápida para LLM y STT Whisper Large-v3-Turbo):**
  ```env
  LLM_PROVIDER=groq
  OPENAI_API_KEY=tu_clave_gratuita_de_groq
  OPENAI_BASE_URL=https://api.groq.com/openai/v1
  OPENAI_MODEL=qwen/qwen3.8-27b
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Modo 100% Offline / Benchmark (Sin claves de API):**
  ```env
  LLM_PROVIDER=mock
  STT_PROVIDER=faster-whisper
  TTS_PROVIDER=piper
  ```

### Paso 3: Iniciar la Aplicación

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Abrí tu navegador en **`http://localhost:8000`** — cuando `LLM_PROVIDER=gemini` y `GEMINI_API_KEY` están configurados, la interfaz web conecta la sesión de voz automáticamente (con el botón **Iniciar Llamada** disponible como respaldo si el navegador requiere interacción previa para habilitar el micrófono).

También podés interactuar por consola:
```bash
python -m app.agent.cli
```

---

## 🧪 Ejecución de Pruebas y Benchmarks

### 1. Suite Completa de Pruebas Unitarias e Integración
```bash
pytest -v
```

### 2. Evaluación Automatizada de 35 Conversaciones
```bash
LLM_PROVIDER=mock python eval/run_eval.py
```
*Genera reportes detallados en:*
- [`eval/results/eval_results.csv`](eval/results/eval_results.csv)
- [`eval/results/eval_summary.md`](eval/results/eval_summary.md)
- [`eval/results/eval_comparison.md`](eval/results/eval_comparison.md)

### 3. Benchmark de Latencias (p50 / p95)
```bash
python eval/benchmark_latency.py
```

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consultá el archivo [LICENSE](LICENSE) para más detalles.
