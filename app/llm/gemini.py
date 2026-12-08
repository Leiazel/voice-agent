import functools
import threading
from typing import Any, Callable
from google import genai
from google.genai import types

from app.config import settings
from app.llm.base import BaseLLM, LLMResponse, ToolExecution
from app.logging_config import audit_logger


class GeminiProvider(BaseLLM):
    """Proveedor LLM para Google Gemini utilizando el SDK oficial google-genai."""

    _clients: dict[str, genai.Client] = {}
    _clients_lock = threading.Lock()

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or settings.gemini_api_key
        target_model = model or settings.gemini_model
        # Actualización automática si se especifica un modelo deprecado (ej. gemini-2.5-*, gemini-2.0-*, etc.)
        if any(dep in target_model for dep in ("2.5", "2.0", "1.5")):
            target_model = "gemini-3.5-flash-lite"
        self.model = target_model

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
            # En el SDK genai los roles esperados son 'user' o 'model'
            sdk_role = "model" if role in ("assistant", "model") else "user"
            content = turn.get("content", "")
            if content:
                history_contents.append(
                    types.Content(
                        role=sdk_role,
                        parts=[types.Part.from_text(text=content)],
                    )
                )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=wrapped_tools if wrapped_tools else None,
            temperature=0.2,
            max_output_tokens=160,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

        try:
            chat = client.chats.create(
                model=self.model,
                config=config,
                history=history_contents,
            )

            response = chat.send_message(message)
            text_output = response.text or ""

            return LLMResponse(
                text=text_output,
                tool_executions=tool_executions,
            )
        except Exception as e:
            if settings.openai_api_key.strip():
                from app.llm.openai_compatible import OpenAICompatibleProvider

                audit_logger.warning(
                    f"Inferencia Gemini falló ({e}). Activando fallback automático a Groq/OpenAI..."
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
