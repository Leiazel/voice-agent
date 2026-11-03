from datetime import datetime
from pathlib import Path
from fastapi.testclient import TestClient

from app.agent.guardrails import format_for_tts
from app.agent.prompts import get_system_prompt
from app.agent.tools_adapter import AGENT_TOOLS, tool_consultar_menu
from app.main import app
from app.tools.menu import consultar_menu
from app.voice.stt import FasterWhisperSTT
from app.voice.tts import LocalTTSService, split_into_sentences

client = TestClient(app)


def test_split_into_sentences() -> None:
    text = "Buenas tardes, bienvenido a Trattoria Bella Vista. Mi nombre es Leia. ¿En qué horario te gustaría reservar?"
    sentences = split_into_sentences(text)
    assert len(sentences) == 3
    assert "Bella Vista" in sentences[0]
    assert "Leia" in sentences[1]
    assert "¿En qué horario" in sentences[2]


def test_format_for_tts() -> None:
    raw = "Reserva confirmada con código RES-1001 para las 20:30. Cada plato cuesta $9500 y abrimos a las 12:00."
    phonetic = format_for_tts(raw)
    assert "código R-E-S 1001" in phonetic
    assert "20 y 30" in phonetic
    assert "9500 pesos" in phonetic
    assert "12 horas" in phonetic
    assert "$" not in phonetic


def test_consultar_menu_completo_y_categorias() -> None:
    # 1. Menú completo
    menu_todo = consultar_menu()
    assert menu_todo.total_platos >= 12
    nombres = [p.nombre for p in menu_todo.platos]
    assert "Chianti Classico DOCG" in nombres
    assert "Risotto de hongos" in nombres

    # 2. Filtrado por bebidas / vinos
    menu_bebidas = consultar_menu(categoria="bebidas")
    assert menu_bebidas.total_platos >= 4
    for p in menu_bebidas.platos:
        assert p.categoria == "bebidas"

    # 3. Filtrado por postres
    menu_postres = consultar_menu(categoria="postres")
    assert menu_postres.total_platos >= 3
    for p in menu_postres.platos:
        assert p.categoria == "postres"


def test_tool_consultar_menu_registered() -> None:
    assert tool_consultar_menu in AGENT_TOOLS
    res = tool_consultar_menu(categoria="bebidas")
    assert "platos" in res
    assert res["total_platos"] >= 4


def test_hybrid_tts_service() -> None:
    tts = LocalTTSService(provider="piper")
    # Texto vacío retorna None
    assert tts.synthesize_wav_bytes("") is None

    # Piper local sintetiza audio monoaural
    audio = tts.synthesize_wav_bytes("Hola, soy Leia.")
    assert audio is not None
    assert len(audio) > 0


def test_hybrid_stt_empty_and_fallback() -> None:
    stt = FasterWhisperSTT()
    assert stt.transcribe_audio_bytes(b"") == ""

    # Con audio nulo o fallback simulado
    res = stt._transcribe_groq(b"")
    assert res is None


def test_api_reservas_activas_endpoint() -> None:
    response = client.get("/api/reservas")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if data:
        r = data[0]
        assert "id" in r
        assert "nombre" in r
        assert "fecha" in r
        assert "hora" in r
        assert r["estado"] == "activa"


def test_dynamic_system_prompt_temporal_awareness() -> None:
    ref_dt = datetime(2026, 11, 25, 20, 30)
    prompt = get_system_prompt(now_datetime=ref_dt)
    assert "2026-11-25" in prompt
    assert "20:30" in prompt
    assert "Leia" in prompt
    assert "consultar_menu" in prompt

