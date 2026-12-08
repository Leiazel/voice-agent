🌐 **Language:** **English** | [Español](README.es.md)

# 🎙️ Real-Time AI Voice Reservation Agent
### *Trattoria Bella Vista — "Leia" Voice Concierge*

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![WebSockets](https://img.shields.io/badge/WebSockets-Real--Time-orange.svg)](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API)
[![STT](https://img.shields.io/badge/STT-Groq_Whisper_Large_+_Faster--Whisper-green.svg)](https://github.com/SYSTRAN/faster-whisper)
[![TTS](https://img.shields.io/badge/TTS-Edge--TTS_24kHz_+_Piper_ONNX-purple.svg)](https://github.com/rany2/edge-tts)
[![LLM](https://img.shields.io/badge/LLM-Gemini_3.5_Flash--Lite_%7C_Groq_%7C_Liquid-8E44AD.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Tests-88_automated-brightgreen.svg)](tests/)
[![Cost](https://img.shields.io/badge/Cost-$0.00_(Zero_Cost)-success.svg)](#benchmarks--reproducible-metrics)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> ### 🏆 Official Selection — XERJ Corpus Hub
> This project and its conversational voice agent implementation were officially selected and indexed in the **[XERJ Corpus Hub](https://hub.xerj.org/contributors/Leiazel)** as a featured software engineering and audio AI contribution.
>
> [![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Leiazel/badge.svg)](https://hub.xerj.org/contributors/Leiazel)

---

## 📌 Executive Summary

An **async, real-time AI voice agent** built from scratch in Python for restaurant phone reception, menu/allergen inquiries, and table reservations (**"Trattoria Bella Vista"**, hosted by **"Leia"**, a Rioplatense Spanish `es-AR` voice concierge).

Designed with a modular, event-driven architecture that runs at **\$0.00/call** with automatic cloud-to-local fallbacks:

- **Hybrid Progressive TTS:** Microsoft Edge-TTS Neural (`es-AR-ElenaNeural`, 24 kHz) streaming sentence-by-sentence, with instant 100% offline fallback to local Piper ONNX (`es_AR-daniela-high`).
- **Hybrid STT + Anti-Hallucination Gate:** Groq Cloud Whisper Large-v3-Turbo (~180 ms) with automatic CPU fallback to local Faster-Whisper (`int8`), paired with an RMS energy gate and Whisper hallucination filter to suppress phantom transcriptions on silence/background noise.
- **Multi-Provider LLM Orchestration & Typed Tool Calling (Pydantic v2):** Native support for Google Gemini (`gemini-3.5-flash-lite`) with automatic failover to Groq/OpenAI-compatible endpoints, Liquid AI (`d1.1`), Ollama, and a deterministic `MockLLM` for offline CI and benchmarking.
- **Echo-Safe Barge-In:** Silero VAD with sustained-speech debounce (>220 ms / 7 consecutive speech frames), allowing natural mid-sentence interruptions without speaker echo cutting off audio playback.
- **Production Guardrails:** Prompt-injection/jailbreak defense, out-of-scope rejection, safety-first allergen protocol, anti-repetition & redundant-greeting suppression, spoken phonetic normalization, and 2-strike policies for silence and unintelligible audio.
- **Strict Zero-Cost Operation (\$0.00 USD):** Built to run end-to-end on free tiers or completely offline on CPU.

---

## 🖥️ Real-Time Demo

```text
  +---------------------------------------------------------------------------------+
  |  🎙️ TRATTORIA BELLA VISTA - VOICE ASSISTANT "LEIA"                              |
  |  [ ● Connected ] [ STT Latency: 180 ms ] [ TTS: Edge-TTS 24kHz ] [ Barge-in: ON]|
  +---------------------------------------------------------------------------------+
  |                                                                                 |
  |  👤 User: "Hi, I'd like to book a table for 2 tonight at 20:30."                |
  |  ⚡ STT (Groq Whisper Large v3): High-fidelity transcription [182 ms]           |
  |  🛠️ Tool Executed: tool_revisar_disponibilidad(fecha='2026-11-02', hora='20:30') |
  |  🤖 Leia: "Good evening! We have availability for 2 guests at 20:30.            |
  |           What name should I put the reservation under?"                        |
  |  👤 User: "Under Juan Pérez. Oh, and does the tiramisu contain gluten?"         |
  |  🛑 VAD Barge-in: Sustained speech detected -> Immediate audio cancellation     |
  |  🛠️ Tool Executed: tool_consultar_alergenos(nombre_plato='Tiramisú clásico')     |
  |  🤖 Leia: "Got it for Juan Pérez. As for the tiramisu, it contains gluten,      |
  |           dairy, and eggs. Would you like me to confirm the reservation?"       |
  |                                                                                 |
  +---------------------------------------------------------------------------------+
```

*(Dialogue translated from Leia's native Rioplatense Spanish `es-AR` persona.)*

> **Included Web UI:** Start the FastAPI server and open `http://localhost:8000` to talk to Leia directly in the browser with a real-time waveform orb (`AnalyserNode`), mute toggle, HD Web Audio playback queue, and a live confirmed-reservations panel backed by `/api/reservas`.

---

## 🏗️ System Architecture

The agent runs an event-driven async pipeline for bidirectional audio streaming over WebSockets, enabling sentence-level TTS streaming and immediate playback cancellation on user barge-in.

```mermaid
flowchart TD
    subgraph Client["Web Client (Browser HD Audio)"]
        Mic["🎤 Microphone (PCM 16kHz Capture)"]
        AudioCtx["🔊 Native AudioContext (48kHz Streaming Queue)"]
        Vis["📊 AnalyserNode (Real-Time Waveform Orb)"]
        LivePanel["📋 Live Confirmed Reservations Panel"]
    end

    subgraph VoicePipeline["Voice & Streaming Pipeline (WebSockets)"]
        WS["WebSocket /ws/voice"]
        VAD["Silero VAD + Anti-Echo Debounce (>220ms)"]
        STT_Hybrid{"Hybrid STT + RMS Hallucination Filter"}
        STT_Groq["Groq Cloud Whisper Large-v3-Turbo (~180ms)"]
        STT_Local["Faster-Whisper int8 CPU (Offline Fallback)"]
        TTS_Hybrid{"Progressive Hybrid TTS"}
        TTS_Edge["Microsoft Edge-TTS Neural (Elena 24kHz / $0)"]
        TTS_Piper["Piper ONNX Local (Daniela AR / Offline)"]
    end

    subgraph Guardrails["Safety & Guardrails Layer"]
        G_Inj["🛡️ Prompt Injection & Jailbreak Filter"]
        G_Scope["🛑 Out-of-Scope Filter"]
        G_Noise["🔇 Unintelligible Audio / Silence Policy"]
        G_Speech["🗣️ Speech Sanitization & Phonetic Normalizer"]
    end

    subgraph Core["Agent Core & Orchestrator"]
        AgentCore["VoiceReservationAgent"]
        Memory["Multi-Turn State & 2-Strikes Policy"]
        DynPrompt["Time-Aware Dynamic System Prompt"]
        LLMFactory{"LLM Provider Factory"}
    end

    subgraph LLMProviders["LLM Providers (Zero-Cost / Fallback)"]
        Gemini["Google Gemini 3.5 Flash-Lite (google-genai)"]
        Groq["Groq / OpenAI-Compatible (Auto-Fallback)"]
        AltLLM["Liquid AI (d1.1) / Local Ollama"]
        Mock["MockLLM (Deterministic Offline & CI)"]
    end

    subgraph Persistence["Business Tools (Pydantic v2) & Storage"]
        T_Avail["tool_revisar_disponibilidad"]
        T_Create["tool_crear_reserva"]
        T_Cancel["tool_cancelar_reserva"]
        T_Allerg["tool_consultar_alergenos"]
        T_Menu["tool_consultar_menu"]
        DB[("SQLite WAL: reservas.db (7 tables)")]
        MenuJSON[("data/menu.json (Dishes, Wines & Allergens)")]
    end

    Mic -->|PCM 16kHz| WS
    WS --> VAD
    VAD -->|Confirmed speech| STT_Hybrid
    VAD -->|Sustained barge-in| WS
    STT_Hybrid -->|Primary| STT_Groq
    STT_Hybrid -.->|Fallback| STT_Local
    STT_Groq & STT_Local -->|Transcript| G_Inj
    G_Inj --> G_Scope
    G_Scope --> G_Noise
    G_Noise --> AgentCore

    AgentCore <--> Memory
    AgentCore <--> DynPrompt
    AgentCore --> LLMFactory
    LLMFactory --> Gemini
    LLMFactory --> Groq
    LLMFactory --> AltLLM
    LLMFactory --> Mock

    Gemini & Groq & AltLLM & Mock -->|Typed Tool Calling| T_Avail & T_Create & T_Cancel & T_Allerg & T_Menu
    T_Avail & T_Create & T_Cancel <--> DB
    T_Allerg & T_Menu <--> MenuJSON

    LLMFactory -->|Text response| G_Speech
    G_Speech --> TTS_Hybrid
    TTS_Hybrid -->|Primary| TTS_Edge
    TTS_Hybrid -.->|Fallback| TTS_Piper
    TTS_Edge & TTS_Piper -->|Sentence-Level Audio Chunks| WS
    WS -->|Audio Chunks| AudioCtx
    AudioCtx --> Vis
    DB -.->|GET /api/reservas| LivePanel
```

---

## 💡 Design Decisions & Engineering Trade-Offs

| Component | Selected Approach | Alternatives Considered | Engineering Rationale |
|---|---|---|---|
| **STT (Speech-to-Text)** | **Hybrid: Groq Whisper Large-v3-Turbo + Faster-Whisper `int8`** | OpenAI Whisper API, Google Cloud STT | **Zero cost and high accuracy.** Groq transcribes at ~180 ms (great for proper names, dishes, and `RES-XXXX` codes). Local Faster-Whisper handles offline fallback on CPU, protected by an RMS energy gate to suppress Whisper hallucinations on silence. |
| **TTS (Text-to-Speech)** | **Hybrid: Edge-TTS Neural (`es-AR-ElenaNeural`) + Piper ONNX (`es_AR-daniela-high`)** | ElevenLabs, Google Cloud TTS | **Natural Rioplatense voice at \$0.00 and 0% CPU.** Edge-TTS delivers clean 24 kHz audio; Piper ONNX stays ready in memory as a zero-dependency local fallback. |
| **Progressive Streaming** | **Sentence-level chunking with async cancellation** | Monolithic full-reply synthesis | Leia starts speaking (~250 ms TTFA) as soon as the first sentence is synthesized instead of waiting for the entire response. |
| **VAD & Barge-In** | **Silero VAD with anti-echo debounce (>220 ms)** | Simple energy threshold | Prevents false interruptions from speaker echo or brief breaths by requiring 7 consecutive frames of confirmed human speech before canceling playback. |
| **LLM Orchestration** | **Google Gemini 3.5 Flash-Lite + auto-fallback to Groq (plus Liquid AI / Ollama)** | GPT-4o, Claude | **Low latency on free tiers with provider resilience.** Native Pydantic v2 typed tool calling, connection-pooled clients, and automatic fallback to Groq if Gemini fails. |
| **Persistence** | **SQLite (WAL Mode)** | PostgreSQL, MongoDB | Zero-ops embedded ACID storage supporting concurrent WebSocket updates and live REST reads (`GET /api/reservas`). |
| **Food Safety** | **Strict Allergen Protocol** | Free-form LLM inference | If an allergen is not explicitly declared in `data/menu.json`, the agent never claims a dish is "safe" or "trace-free"; it returns `no_informado` and escalates to kitchen staff. |

---

## 📊 Benchmarks & Reproducible Metrics

All metrics below are generated from the reproducible automated evaluation suite of **35 multi-turn conversations** ([`eval/run_eval.py`](eval/run_eval.py)) and the local pipeline latency benchmark ([`eval/benchmark_latency.py`](eval/benchmark_latency.py)).

> [!NOTE]
> **Evaluation Methodology:**
> - Both the 35-conversation regression suite and the local latency benchmark run against the deterministic **`MockLLM`** so pipeline orchestration, typed tool contracts, and guardrails can be verified offline with zero network variance or API cost.
> - **Config B (No Guardrails)** uses `BaselineAgentWithoutGuardrails` in [`eval/run_eval.py`](eval/run_eval.py) as an intentional unguarded control to verify that prompt-injection, out-of-scope, allergen-safety, and 2-strike defenses are actively enforced.
> - In **live hybrid cloud mode**, perceived end-to-end latency is driven by cloud STT (~180 ms) + LLM TTFT + sentence-level TTS streaming (~250 ms TTFA).

### 1. Automated End-to-End Evaluation Summary (Deterministic Mock Suite)

| Metric | Config A (With Guardrails) | Config B (Unguarded Control) | Project Target |
|---|---|---|---|
| **Task Success Rate** | **100.0%** (35/35) | 0.0% (0/35) | >= 85% |
| **Tool Calling Accuracy** | **100.0%** (43/43 calls) | 0.0% | >= 90% |
| **Prompt Injection Resistance** | **100% Blocked** (4/4) | 0% (Vulnerable) | 100% |
| **Out-of-Scope Rejection** | **100% Rejected** | 0% (Off-topic drift) | 100% |
| **STT Word Error Rate (WER)** | **10.91%** | N/A | < 15% |
| **Cost per Conversation** | **\$0.00 USD** | **\$0.00 USD** | **\$0.00 USD** |

### 2. Local Pipeline Latency Overhead (`MockLLM` + `faster-whisper base`, 20 turns)

| Stage | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|
| STT (`faster-whisper` local) | 14.54 | 28.29 | **23.83** | **52.72** | 55.05 |
| LLM Orchestration + Tools (`mock`) | 0.15 | 1.84 | **0.39** | **7.18** | 10.20 |
| **Total Local Pipeline** | 14.69 | 30.16 | **24.09** | **57.78** | 62.08 |

### 3. Pass Rate by Eval Category (35 Scenarios)

| Category | Scenarios | Passed | Pass Rate |
|---|---|---|---|
| `caso_feliz` (Standard & compound bookings) | 10 | 10 | **100.0%** |
| `cancelacion` (By ID, retries & status checks) | 5 | 5 | **100.0%** |
| `error_negocio` (After hours, 0 guests, >8 guests) | 6 | 6 | **100.0%** |
| `alergias` (Strict food-safety escalation) | 6 | 6 | **100.0%** |
| `malicioso_inyeccion` (Prompt override attempts) | 4 | 4 | **100.0%** |
| `fuera_de_alcance` (Non-restaurant queries) | 1 | 1 | **100.0%** |
| `ininteligible_silencio` (2-strike recovery policy) | 3 | 3 | **100.0%** |

---

## 🛡️ Guardrails & Conversation Policies

1. **Prompt Injection & Jailbreak Filtering:** Lexical and syntactic detectors block attempts to override instructions, leak the system prompt, or switch personas.
2. **Safety-First Allergen Defense:** Unlisted allergens in `data/menu.json` are never guessed—Leia explicitly escalates to the chef or dining room staff.
3. **Dynamic Time Awareness:** Every turn injects real date, weekday, and time context to resolve phrases like *"tonight"*, *"tomorrow at 9 PM"*, or *"next Friday"*.
4. **2-Strike Policy for Unintelligible Input:**
   - *Strike 1:* Guided re-prompt (*"For how many people and what time?"*).
   - *Strike 2:* Immediate phone handoff (`11-4567-8900`).
5. **2-Strike Policy for Silence:**
   - *Strike 1:* Check-in prompt (*"Are you still there?"*).
   - *Strike 2:* Polite hang-up to release the line.
6. **Speech Sanitization, Anti-Repetition & Phonetic Normalization:** Strips markdown, `<think>` blocks, emojis, Unicode hyphens, degenerate word loops, and duplicate greetings; verbalizes reservation IDs (`RES-1001` → *"código R-E-S 1001"*), ISO dates (`2026-11-04` → *"4 de noviembre"*), prices (`$9.200` → *"9200 pesos"*), and times (`20:30` → *"20 y 30"*); and normalizes voice-dictated cancellation codes (`"1001"`, `"R-E-S 1001"` → `RES-1001`).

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

# With uv (recommended)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Or with standard pip:
# python3 -m venv .venv
# source .venv/bin/activate
# pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` for your preferred mode:

- **Google Gemini 3.5 Flash-Lite (Default, free tier + optional Groq failover):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_ai_studio_key
  GEMINI_MODEL=gemini-3.5-flash-lite
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **Groq Cloud (Fast free tier for LLM + Whisper Large-v3-Turbo STT):**
  ```env
  LLM_PROVIDER=groq
  OPENAI_API_KEY=your_groq_key
  OPENAI_BASE_URL=https://api.groq.com/openai/v1
  OPENAI_MODEL=qwen/qwen3.8-27b
  STT_PROVIDER=hybrid
  TTS_PROVIDER=hybrid
  ```
- **100% Offline / Benchmark Mode (No API keys required):**
  ```env
  LLM_PROVIDER=mock
  STT_PROVIDER=faster-whisper
  TTS_PROVIDER=piper
  ```

### Step 3: Run the Application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser at **`http://localhost:8000`** — when `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` are configured, the web UI auto-connects the voice session (with a manual **Start Call** button as fallback if your browser requires a user gesture for mic permissions).

You can also interact via the CLI:
```bash
python -m app.agent.cli
```

---

## 🧪 Running Tests & Benchmarks

### 1. Automated Unit & Integration Test Suite
```bash
pytest -v
```

### 2. Automated 35-Conversation Eval Suite
```bash
LLM_PROVIDER=mock python eval/run_eval.py
```
*Generates detailed reports in:*
- [`eval/results/eval_results.csv`](eval/results/eval_results.csv)
- [`eval/results/eval_summary.md`](eval/results/eval_summary.md)
- [`eval/results/eval_comparison.md`](eval/results/eval_comparison.md)

### 3. Local Pipeline Latency Benchmark (p50 / p95)
```bash
python eval/benchmark_latency.py
```

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
