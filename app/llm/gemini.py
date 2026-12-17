import functools
import re
import threading
from typing import Any, Callable
import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import settings
from app.llm.base import BaseLLM, LLMResponse, ToolExecution
from app.logging_config import audit_logger


def _trim_to_complete_sentence(text: str) -> str:
    """Recorta una respuesta truncada por límite de tokens hasta la última oración completa."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if cleaned.endswith((".", "!", "?")):
        return cleaned
    match = re.search(r"^(.+[.!?])[^.!?]*$", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def _build_thinking_config(model_name: str) -> types.ThinkingConfig | None:
    """Configura el nivel de razonamiento mínimo soportado según la generación del modelo Gemini."""
    m = model_name.lower().strip()
    # Modelos Gemini 3.x Flash/Flash-Lite soportan ThinkingLevel.MINIMAL (latencia mínima casi sin overhead)
    if any(m.startswith(prefix) for prefix in (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3-flash",
    )):
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)

    # Modelos Gemini 3.8, Gemini 4 y variantes Pro soportan ThinkingLevel.LOW como mínimo
    if any(m.startswith(prefix) for prefix in (
        "gemini-3.8-",
        "gemini-4-",
        "gemini-3.1-pro",
        "gemini-3-pro",
    )):
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)

    # Retrocompatibilidad con serie legacy 2.5
    if m.startswith("gemini-2.5-"):
        return types.ThinkingConfig(thinking_budget=0)

    return None


class GeminiProvider(BaseLLM):
    """Proveedor LLM para Google Gemini utilizando el SDK oficial google-genai."""

    _clients: dict[str, genai.Client] = {}
    _clients_lock = threading.Lock()

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or settings.gemini_api_key
        self.model = (model or settings.gemini_model).strip()
        if any(self.model.startswith(f"gemini-{v}") for v in ("1.5", "2.0", "2.5")):
            audit_logger.warning(
                f"GEMINI_MODEL='{self.model}' pertenece a una serie deprecada; "
                "considera actualizar a 'gemini-3.5-flash-lite' o 'gemini-3.8-flash'."
            )

    def _get_client(self) -> genai.Client:
        """Reutiliza el cliente HTTP para evitar el coste de conexión en cada turno."""
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY no configurada. Configure GEMINI_API_KEY en el archivo .env"
            )

        with self._clients_lock:
            client = self._clients.get(self.api_key)
            if client is None:
                client = genai.Client(api_key=self.api_key)
                self._clients[self.api_key] = client
            return client

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        """Determina si una excepción de cuota, saldo o red amerita failover a proveedor secundario."""
        if isinstance(exc, (TimeoutError, ConnectionError, httpx.HTTPError)):
            return True
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()
            return code in (402, 429, 500, 502, 503, 504) or "RESOURCE_EXHAUSTED" in status
        return False

    def send_message(
        self,
        message: str,
        conversation_history: list[dict[str, str]],
        system_instruction: str,
        tools: list[Callable] | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY no configurada. Configure GEMINI_API_KEY en el archivo .env"
            )

        client = self._get_client()
        tool_executions: list[ToolExecution] = []

        # Envolver herramientas para registrar llamadas y argumentos
        wrapped_tools = []
        if tools:
            for tool_fn in tools:
                wrapped_tools.append(self._wrap_tool(tool_fn, tool_executions))

        # Construir historial en formato types.Content
        history_contents: list[types.Content] = []
        for turn in conversation_history:
            role = turn.get("role", "user")
            sdk_role = "model" if role in ("assistant", "model") else "user"
            content = turn.get("content", "")
            if content:
                history_contents.append(
                    types.Content(
                        role=sdk_role,
                        parts=[types.Part.from_text(text=content)],
                    )
                )

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "tools": wrapped_tools if wrapped_tools else None,
            "temperature": 0.2,
            "max_output_tokens": 280,
        }
        thinking_cfg = _build_thinking_config(self.model)
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        config = types.GenerateContentConfig(**config_kwargs)

        try:
            chat = client.chats.create(
                model=self.model,
                config=config,
                history=history_contents,
            )

            response = chat.send_message(message)
            text_output = response.text or ""

            # Si la respuesta se cortó por MAX_TOKENS, recortar a la última oración completa
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                finish_reason = str(getattr(candidates[0], "finish_reason", "") or "")
                if "MAX_TOKENS" in finish_reason.upper():
                    text_output = _trim_to_complete_sentence(text_output)

            return LLMResponse(
                text=text_output,
                tool_executions=tool_executions,
            )
        except Exception as e:
            # Nunca hacer failover si ya se ejecutaron herramientas en este turno (evita duplicar reservas)
            if tool_executions:
                audit_logger.error(
                    f"Gemini falló tras ejecutar herramientas {[t.name for t in tool_executions]}: {e}. "
                    "Se aborta el failover para evitar efectos secundarios duplicados."
                )
                raise

            if self._is_transient_error(e) and settings.openai_api_key.strip():
                from app.llm.openai_compatible import OpenAICompatibleProvider

                audit_logger.warning(
                    f"Inferencia Gemini falló por error transitorio ({e}). "
                    "Activando failover automático a proveedor OpenAI-compatible..."
                )
                groq_provider = OpenAICompatibleProvider()
                return groq_provider.send_message(
                    message=message,
                    conversation_history=conversation_history,
                    system_instruction=system_instruction,
                    tools=tools,
                )
            raise

    @staticmethod
    def _wrap_tool(tool_fn: Callable, tracking_list: list[ToolExecution]) -> Callable:
        """Envuelve una función de herramienta para capturar sus invocaciones."""
        @functools.wraps(tool_fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = tool_fn(*args, **kwargs)
            tracking_list.append(
                ToolExecution(
                    name=tool_fn.__name__,
                    args=kwargs,
                    output=result,
                )
            )
            return result

        return wrapper
