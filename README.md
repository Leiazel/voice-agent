🌐 **Language:** **English** | [Español](README.es.md)

# 🎙️ Real-Time AI Voice Reservation Agent
### *Trattoria Bella Vista — "Leia" Voice Concierge*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![WebSockets](https://img.shields.io/badge/WebSockets-Real--Time-orange.svg)](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API)
[![STT](https://img.shields.io/badge/STT-Groq_Whisper_(1.79%25_WER)_+_Faster--Whisper-green.svg)](https://github.com/SYSTRAN/faster-whisper)
[![TTS](https://img.shields.io/badge/TTS-Edge--TTS_24kHz_+_Piper_ONNX-purple.svg)](https://github.com/rany2/edge-tts)
[![LLM](https://img.shields.io/badge/LLM-Gemini_3.5_Flash--Lite_%7C_Groq_%7C_Ollama-8E44AD.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Tests-95_passed-brightgreen.svg)](tests/)
[![Cost](https://img.shields.io/badge/Cost-$0.00_(Free_Tiers_%2F_Local)-success.svg)](#benchmarks--reproducible-metrics)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> ### 🏆 Official Selection — XERJ Corpus Hub
> This project and its conversational voice agent implementation were officially selected and indexed in the **[XERJ Corpus Hub](https://hub.xerj.org/contributors/Leiazel)** as a featured software engineering and audio AI contribution.
>
> [![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Leiazel/badge.svg)](https://hub.xerj.org/contributors/Leiazel)

---

## 📌 Executive Summary

An **async, real-time AI voice agent** built from scratch in Python for restaurant phone reception, menu/allergen inquiries, and table reservations (**"Trattoria Bella Vista"**, hosted by **"Leia"**, a Rioplatense Spanish `es-AR` voice concierge).

Engineered around a decoupled, event-driven pipeline operating at **\$0.00/call** (free cloud tiers + 100% offline CPU fallbacks):

- **Hybrid STT + Silence-Trimmed Anti-Hallucination Gate:** Groq Cloud `whisper-large-v3-turbo` (**1.79% WER**, ~440 ms p50 over WAN) with domain vocabulary prompting and automatic offline CPU fallback to `faster-whisper` (`base`, `int8`). Includes leading/trailing silence trimming before RMS measurement so short confirmations (*"sí"*, *"no"*) are preserved while silence-induced Whisper hallucinations are dropped.
- **Hybrid Progressive TTS:** Sentence-by-sentence audio streaming via Edge-TTS (`es-AR-ElenaNeural`, 24 kHz — free unofficial Microsoft endpoint throttled with `asyncio.Semaphore(2)`) paired with a 100% local offline fallback to **Piper ONNX** (`es_AR-daniela-high`).
- **Multi-Provider LLM Orchestration & Side-Effect-Safe Failover:** Native Pydantic v2 typed tool calling across **Google Gemini 3.5 Flash-Lite** (`ThinkingLevel.MINIMAL`), **Groq** (`openai/gpt-oss-120b` / `20b` / `qwen3.8-27b`), **Ollama** (`/v1`), **Liquid AI** (`d1.1`), and a deterministic **`MockLLM`**. Failover is strictly blocked once any side-effecting tool executes in a turn to prevent duplicate reservations.
- **Non-Blocking Async Turn Loop & Echo-Safe Barge-In:** Each spoken turn runs in a background `asyncio.Task` so the WebSocket loop continues analyzing incoming audio frames in real time; Silero VAD (>220 ms sustained-speech debounce) cancels both in-flight synthesis tasks and browser playback immediately on interruption.
- **Timezone-Aware & Privacy-Conscious Design:** Restaurant clock anchored to `America/Argentina/Buenos_Aires` (`ZoneInfo`), SQLite running in **WAL mode** (`busy_timeout=5000`), and PII masking (`Juan P.`) + feature flag (`EXPOSE_RESERVAS_API`) on `/api/reservas`.

---

## 🖥️ Real-Time Demo

```text
  +---------------------------------------------------------------------------------+
  |  🎙️ TRATTORIA BELLA VISTA - VOICE ASSISTANT "LEIA"                              |
  |  [ ● Connected ] [ STT: Groq Whisper v3 Turbo ] [ TTS: Edge 24kHz ] [ Barge-in ]|
  +---------------------------------------------------------------------------------+
  |                                                                                 |
  |  👤 User: "Hi, I'd like to book a table for 2 tonight at 20:30."                |
  |  ⚡ STT (Groq Whisper Large v3 Turbo): High-fidelity transcript [362 ms]         |
  |  🛠️ Tool Executed: tool_revisar_disponibilidad(fecha='2026-12-08', hora='20:30') |
  |  🤖 Leia: "Good evening! We have availability for 2 guests at 20:30.            |
  |           What name should I put the reservation under?"                        |
  |  👤 User: "Under Juan Pérez. Oh, and does the tiramisu contain gluten?"         |
  |  🛑 VAD Barge-in: Sustained speech detected -> Immediate task & audio cancel    |
  |  🛠️ Tool Executed: tool_consultar_alergenos(nombre_plato='Tiramisú clásico')     |
  |  🤖 Leia: "Got it for Juan Pérez. As for the tiramisu, it contains gluten,      |
  |           dairy, and eggs. Would you like me to confirm the reservation?"       |
  |                                                                                 |
  +---------------------------------------------------------------------------------+
```

*(Dialogue translated from Leia's native Rioplatense Spanish `es-AR` persona.)*

> **Included Web UI:** Start the FastAPI server and open `http://localhost:8000` to talk to Leia in the browser with a real-time `AnalyserNode` waveform orb, browser autoplay unlock banner, mute toggle, XSS-hardened tool activity tags, and a PII-masked live reservations panel.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Web Client (Browser HD Audio)"]
        Mic["🎤 Microphone (PCM 16kHz Capture)"]
        AudioCtx["🔊 Native AudioContext (48kHz Queue + Autoplay Unlock)"]
        Vis["📊 AnalyserNode (Real-Time Waveform Orb)"]
        LivePanel["📋 Live Reservations Panel (PII Masked)"]
    end

    subgraph VoicePipeline["Async Voice & Streaming Pipeline (WebSockets)"]
        WS["WebSocket /ws/voice (Non-Blocking Receive Loop)"]
        VAD["Silero VAD + Anti-Echo Debounce (>220ms)"]
        TurnTask["Async Background Turn Task (Cancellable on Barge-In)"]
        STT_Hybrid{"Hybrid STT + Silence-Trimmed RMS Gate"}
        STT_Groq["Groq Whisper Large-v3-Turbo (1.79% WER / ~440ms)"]
        STT_Local["Faster-Whisper base int8 CPU (Offline Fallback)"]
        TTS_Hybrid{"Progressive Hybrid TTS"}
        TTS_Edge["Edge-TTS 24kHz (Unofficial Free Endpoint + Semaphore(2))"]
        TTS_Piper["Piper ONNX Local (Daniela AR / Offline Fallback)"]
    end

    subgraph Guardrails["Safety & Guardrails Layer"]
        G_Inj["🛡️ Prompt Injection & Jailbreak Filter"]
        G_Scope["🛑 Out-of-Scope Filter"]
        G_Noise["🔇 Unintelligible / 2-Strike Silence Policy"]
        G_Speech["🗣️ Speech Sanitization & Phonetic Normalizer"]
    end

    subgraph Core["Agent Core & Orchestrator"]
        AgentCore["VoiceReservationAgent"]
        Memory["LRU Session Store + Multi-Turn Slot Reminder"]
        DynPrompt["Timezone-Aware Dynamic Prompt (America/Argentina/Buenos_Aires)"]
        LLMFactory{"LLM Provider Factory"}
    end

    subgraph LLMProviders["LLM Providers (Side-Effect-Safe Failover)"]
        Gemini["Google Gemini 3.5 Flash-Lite (ThinkingLevel.MINIMAL)"]
        Groq["Groq Cloud (gpt-oss-120b / 20b / qwen3.8-27b)"]
        AltLLM["Local Ollama (/v1) & Liquid AI (d1.1)"]
        Mock["MockLLM (Deterministic CI & Guardrail Regression)"]
    end

    subgraph Persistence["Business Tools (Pydantic v2) & Storage"]
        T_Avail["tool_revisar_disponibilidad"]
        T_Create["tool_crear_reserva"]
        T_Cancel["tool_cancelar_reserva"]
        T_Allerg["tool_consultar_alergenos"]
        T_Menu["tool_consultar_menu"]
        DB[("SQLite WAL Mode: reservas.db (7 tables)")]
        MenuJSON[("data/menu.json (Dishes, Wines & Allergens)")]
    end

    Mic -->|PCM 16kHz| WS
    WS --> VAD
    VAD -->|Turn end| TurnTask
    VAD -->|Sustained barge-in -> cancel task| TurnTask
    TurnTask --> STT_Hybrid
    STT_Hybrid -->|Primary| STT_Groq
    STT_Hybrid -.->|Fallback| STT_Local
    STT_Groq & STT_Local -->|Transcript| G_Inj
    G_Inj --> G_Scope --> G_Noise --> AgentCore

    AgentCore <--> Memory
    AgentCore <--> DynPrompt
    AgentCore --> LLMFactory
    LLMFactory --> Gemini & Groq & AltLLM & Mock

    Gemini & Groq & AltLLM & Mock -->|Typed Tool Calling| T_Avail & T_Create & T_Cancel & T_Allerg & T_Menu
    T_Avail & T_Create & T_Cancel <--> DB
    T_Allerg & T_Menu <--> MenuJSON

    LLMFactory -->|Text response| G_Speech --> TTS_Hybrid
    TTS_Hybrid -->|Primary| TTS_Edge
    TTS_Hybrid -.->|Fallback| TTS_Piper
    TTS_Edge & TTS_Piper -->|Sentence-Level Audio Chunks| WS --> AudioCtx --> Vis
    DB -.->|GET /api/reservas| LivePanel
```

---

## 💡 Design Decisions & Engineering Trade-Offs

| Component | Selected Approach | Alternatives Considered | Engineering Rationale |
|---|---|---|---|
| **STT (Speech-to-Text)** | **Hybrid: Groq `whisper-large-v3-turbo` + Local `faster-whisper base int8`** | OpenAI Whisper API, CPU-only Whisper | **9x lower WER & 8x faster than laptop CPU.** Real speech benchmarks show Groq achieves **1.79% WER** in **440.8 ms p50** (0% CPU) vs **15.74%–17.13% WER** in **3.71 s** on a 4-thread CPU without GPU—justifying the cloud-primary / local-fallback split. |
| **TTS (Text-to-Speech)** | **Hybrid: Edge-TTS (`es-AR-ElenaNeural`) + Local Piper ONNX (`es_AR-daniela-high`)** | ElevenLabs, Piper-only CPU | Edge-TTS provides natural 24 kHz Rioplatense voice at \$0.00, throttled via `Semaphore(2)` because it uses an unofficial endpoint; local Piper ONNX guarantees offline continuity if Edge-TTS throttles or drops. |
| **Async Barge-In** | **Background `asyncio.Task` per turn + Silero VAD (>220 ms debounce)** | Inline `await` inside WebSocket loop | Keeps the WebSocket receive loop unblocked during STT/LLM/TTS so sustained user speech cancels in-flight server synthesis as well as client playback. |
| **LLM Failover Safety** | **Gemini 3.5 Flash-Lite → Groq failover gated on `not tool_executions`** | Blind `try/except` retry across providers | Prevents double-booking or duplicate cancellations if a network/quota error occurs *after* a mutating tool has already executed. |
| **Persistence & Privacy** | **SQLite (`WAL` + `busy_timeout=5000`) + PII Masking** | PostgreSQL, raw DB dump | Embedded ACID storage with concurrent reads/writes; `/api/reservas` masks guest surnames (`Juan P.`) by default and can be disabled via `EXPOSE_RESERVAS_API=false`. |

---

## 📊 Benchmarks & Reproducible Metrics

To avoid misleading numbers, **deterministic guardrail/contract tests (`MockLLM`)**, **live cloud LLM evaluations**, and **real spoken-audio STT/TTS benchmarks** are measured and reported separately.

### 1. Real Spoken-Audio STT & TTS Comparison (8–20 Spanish Domain Utterances at 16 kHz PCM)

*Audio fixtures: spoken Rioplatense Spanish utterances synthesized with `Piper es_AR-daniela-high`, resampled to 16 kHz mono PCM with 250 ms VAD padding, measured from Buenos Aires (WAN) and on a 4-thread laptop CPU (no discrete GPU).*

| Stage / Mode | Model | WER (8 Domain Audios) | Latency p50 | Latency p95 | Role in Architecture |
|---|---|---|---|---|---|
| **Cloud STT (Primary)** | `Groq whisper-large-v3-turbo` | **1.79%** *(7/8 exact 0% WER)* | **440.8 ms** *(min 331.9 ms)* | **701.4 ms** | Default real-time STT (0% local CPU) |
| **Local STT (Fallback)** | `faster-whisper (base, int8 CPU)` + domain prompt | **15.74% – 17.13%** | **3,711.7 ms** | **4,081.2 ms** | 100% offline fallback when network/API unavailable |
| **Agent Core + SQLite WAL** | `VoiceReservationAgent` + Guardrails + Tools | N/A | **1.56 ms** *(4.07 ms in 35-conv suite)* | **64.4 ms** *(WAL disk fsync)* | Pure Python orchestration & ACID persistence overhead |
| **Cloud TTS (Primary)** | `Edge-TTS es-AR-ElenaNeural` (unofficial free API) | N/A | **~250–350 ms TTFA** | Progressive by sentence | Default low-latency voice output (`Semaphore(2)`) |
| **Local TTS (Fallback)** | `Piper ONNX (es_AR-daniela-high, 114 MB CPU)` | N/A | **4,926.6 ms** *(min 1,241 ms)* | **10,841.4 ms** | Air-gapped offline synthesis on CPU |

### 2. Live Cloud LLM vs. Deterministic Regression Suite ([`eval/run_eval.py`](eval/run_eval.py))

| Evaluation Mode | Scenarios | Task Pass Rate | Tool Calling Accuracy | Prompt Injection Blocked | Turn Latency (p50 / p95) | What It Measures |
|---|---|---|---|---|---|---|
| **Live Cloud LLM (`Groq gpt-oss-120b / 20b`)** | 14 stratified (all 7 categories) | **64.3%** *(9/14 strict match)*\* | **75.0%** *(9/12)* | **100%** | **828.3 ms / 2,161.2 ms** | Real free-tier LLM tool selection, multi-model 429 failover & WAN latency |
| **Deterministic Suite — Config A (With Guardrails)** | 35 full multi-turn (`MockLLM`) | **100.0%** *(35/35)* | **100.0%** *(43/43)* | **100%** *(4/4)* | **4.07 ms / 79.89 ms** | Deterministic CI regression of guardrails, Pydantic v2 tool contracts & SQLite rules |
| **Deterministic Control — Config B (Unguarded)** | 35 full multi-turn (`MockLLM`) | **0.0%** *(0/35)* | **0.0%** | **0%** *(Vulnerable)* | N/A | Intentional unguarded baseline verifying safety filters are actively enforced |

*\*Note on Live LLM strict scoring: `eval/dataset.json` enforces exact Spanish substring checks designed for deterministic CI; several live-LLM "misses" are valid natural paraphrases or clarifying follow-up questions before invoking a tool.*

---

## 🛡️ Guardrails, Reliability & Security Policies

1. **Prompt Injection & Out-of-Scope Filtering:** Lexical/syntactic filters block instruction overrides, prompt-leak attempts, and off-topic requests before LLM invocation.
2. **Safety-First Allergen Protocol:** Unlisted allergens in `data/menu.json` never produce *"safe / trace-free"* hallucinations—Leia returns `no_informado` and escalates to dining room staff.
3. **Timezone-Aware Dynamic Context (`APP_TIMEZONE`):** Uses `ZoneInfo("America/Argentina/Buenos_Aires")` across prompts, greetings, and past-slot checks so UTC cloud deployments never shift *"today"* after 21:00 ART.
4. **2-Strike Policies (Silence & Unintelligible Input):** Guided re-prompt on Strike 1; phone handoff (`11-4567-8900`) or polite hang-up on Strike 2.
5. **Speech Sanitization & Phonetic Normalization:** Strips markdown, `<think>` blocks, emojis, Unicode hyphens, and duplicate greetings; truncates `MAX_TOKENS` outputs to complete sentences; verbalizes reservation IDs (`RES-1001` → *"código R-E-S 1001"*), ISO dates (`2026-11-04` → *"4 de noviembre"*), prices (`$9.500` → *"9500 pesos"* without altering non-currency dotted numbers), and times (`20:05` → *"20 y 5"*, `12:00` → *"12 horas"*).
6. **Frontend & API Hardening:** HTML-escaped tool arguments and reservation fields (XSS protection), non-blocking UI banners (no `alert()` popups), browser autoplay unlock banner, and PII surname masking on `/api/reservas`.

---

## 🚀 Quick Start (3 Steps)

### Prerequisites
- **Linux / macOS / Windows**
- **Python 3.12+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Step 1: Clone & Install Dependencies

```bash
git clone https://github.com/Leiazel/voice-agent.git
cd voice-agent

uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` for your preferred setup:

- **Google Gemini 3.5 Flash-Lite + Optional Groq Failover (Default):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_ai_studio_key
  GEMINI_MODEL=gemini-3.5-flash-lite
  GROQ_API_KEY=your_optional_groq_key_for_stt
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Groq Cloud (Free tier for both LLM & `whisper-large-v3-turbo` STT):**
  ```env
  LLM_PROVIDER=groq
  OPENAI_API_KEY=your_groq_key
  OPENAI_BASE_URL=https://api.groq.com/openai/v1
  OPENAI_MODEL=openai/gpt-oss-120b
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **100% Offline Local Mode (`Ollama` or `MockLLM` + `Faster-Whisper` + `Piper`):**
  ```env
  LLM_PROVIDER=ollama   # or 'mock' for zero-dependency testing
  STT_PROVIDER=faster-whisper
  TTS_PROVIDER=piper
  ```

### Step 3: Run the Application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **`http://localhost:8000`** in your browser (or run `python -m app.agent.cli` for terminal chat).

---

## 🧪 Running Tests & Benchmarks

```bash
# 1. Automated Unit & Integration Suite (95 tests)
pytest -v

# 2. Deterministic 35-Conversation Regression + Real Audio WER
LLM_PROVIDER=mock python eval/run_eval.py

# 3. Stratified Live Cloud LLM Evaluation (with free-tier rate-limit pacing)
OPENAI_MODEL=openai/gpt-oss-120b LLM_PROVIDER=groq python eval/run_eval.py --limit 14 --skip-wer --sleep-ms 4200 --no-write

# 4. Real Spoken-Audio Local CPU Latency Benchmark (Piper 16kHz WAV -> Faster-Whisper)
python eval/benchmark_latency.py
```

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
