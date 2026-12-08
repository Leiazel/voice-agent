import inspect
import json
import re
from typing import Any, Callable, Optional
import httpx

from app.config import settings
from app.llm.base import BaseLLM, LLMResponse, ToolExecution
from app.logging_config import audit_logger


class OpenAICompatibleProvider(BaseLLM):
    """
    Proveedor para APIs compatibles con OpenAI (Groq, OpenRouter, etc.).
    Permite correr modelos abiertos de alta velocidad en la nube de forma gratuita (ej. Qwen 3 / Llama 3.3 en Groq).
    """

    _http_client: Optional[httpx.Client] = None

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model

    @classmethod
    def _get_http_client(cls) -> httpx.Client:
        if cls._http_client is None or cls._http_client.is_closed:
            cls._http_client = httpx.Client(timeout=6.5)
        return cls._http_client

    def send_message(
        self,
        message: str,
        conversation_history: list[dict[str, str]],
        system_instruction: str,
        tools: list[Callable] | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY (o clave de Groq/OpenRouter) no configurada. Configure OPENAI_API_KEY en .env"
            )

        messages = [{"role": "system", "content": system_instruction}]
        # Conservar los últimos 8 turnos de historial para optimizar tokens y latencia
        for turn in conversation_history[-8:]:
            role = turn.get("role", "user")
            # En APIs compatibles con OpenAI (Groq, OpenRouter) el rol del modelo debe ser 'assistant'
            api_role = "assistant" if role in ("model", "assistant") else role
            messages.append({"role": api_role, "content": turn.get("content", "")})
        messages.append({"role": "user", "content": message})

        tool_defs = []
        tool_map: dict[str, Callable] = {}
        if tools:
            for tool_fn in tools:
                tool_map[tool_fn.__name__] = tool_fn
                short_name = tool_fn.__name__.removeprefix("tool_")
                tool_map[short_name] = tool_fn
                tool_defs.append(self._convert_tool_schema(tool_fn))

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        tool_executions: list[ToolExecution] = []
        current_messages = list(messages)
        active_model = self.model
        fallback_models = [
            m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")
            if m != active_model
        ]

        # Loop de ejecución de function calling (hasta 5 iteraciones)
        for _ in range(5):
            payload: dict[str, Any] = {
                "model": active_model,
                "messages": current_messages,
                "temperature": 0.2,
                "max_tokens": 180,
                "presence_penalty": 0.3,
                "frequency_penalty": 0.3,
            }
            if tool_defs:
                payload["tools"] = tool_defs
                payload["tool_choice"] = "auto"

            client = self._get_http_client()
            resp = None
            while True:
                try:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                except httpx.TimeoutException:
                    if fallback_models:
                        next_model = fallback_models.pop(0)
                        audit_logger.warning(
                            f"Timeout en modelo '{active_model}'. Conmutando a '{next_model}'..."
                        )
                        active_model = next_model
                        self.model = active_model
                        payload["model"] = active_model
                        continue
                    raise

                # Si se alcanza el límite de tokens por minuto (429) o error temporal (503) en un modelo de Groq,
                # conmutar inmediatamente al siguiente modelo disponible con cuota independiente.
                if resp.status_code in (429, 503) and fallback_models:
                    next_model = fallback_models.pop(0)
                    audit_logger.warning(
                        f"Modelo '{active_model}' alcanzó límite de tasa ({resp.status_code}). Conmutando a '{next_model}'..."
                    )
                    active_model = next_model
                    self.model = active_model
                    payload["model"] = active_model
                    continue
                break

            # Recuperación inteligente si el servidor (ej. Groq) rechaza un argumento null o nombre sin prefijo en tool_use_failed
            if resp.status_code == 400 and tool_defs:
                try:
                    err_json = resp.json().get("error", {})
                    if err_json.get("code") == "tool_use_failed" and err_json.get("failed_generation"):
                        failed_gen = json.loads(err_json["failed_generation"])
                        fn_name = failed_gen.get("name", "")
                        raw_args = failed_gen.get("arguments") or {}
                        clean_args = {k: v for k, v in raw_args.items() if v is not None}
                        fn = tool_map.get(fn_name)
                        if fn:
                            canonical_name = fn.__name__
                            output = fn(**clean_args)
                            tool_executions.append(ToolExecution(name=canonical_name, args=clean_args, output=output))
                            output_str = self._serialize_tool_output(output)
                            current_messages.append({
                                "role": "user",
                                "content": f"[Resultado de herramienta {canonical_name}]: {output_str}",
                            })
                            tool_defs = []  # Continuar sin volver a invocar herramientas en este turno
                            continue
                except Exception:
                    pass

            if resp.status_code >= 400:
                audit_logger.error(
                    f"Error respuesta HTTP {resp.status_code} desde {self.base_url}: {resp.text}"
                )
            resp.raise_for_status()
            data = resp.json()

            choice = data["choices"][0]
            msg = choice["message"]

            if not msg.get("tool_calls"):
                return LLMResponse(
                    text=msg.get("content") or "",
                    tool_executions=tool_executions,
                )

            current_messages.append(msg)

            for tc in msg["tool_calls"]:
                fn_name = tc["function"]["name"]
                try:
                    raw_args = json.loads(tc["function"]["arguments"]) or {}
                    args = {k: v for k, v in raw_args.items() if v is not None}
                except Exception:
                    args = {}

                fn = tool_map.get(fn_name)
                canonical_name = fn.__name__ if fn else fn_name
                output = fn(**args) if fn else {"error": f"Herramienta {fn_name} desconocida"}
                tool_executions.append(
                    ToolExecution(name=canonical_name, args=args, output=output)
                )

                current_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": self._serialize_tool_output(output),
                })

        return LLMResponse(
            text="Se excedió el límite de iteraciones de herramientas.",
            tool_executions=tool_executions,
        )

    @staticmethod
    def _serialize_tool_output(output: Any) -> str:
        """Serializa el resultado de una herramienta de forma compacta para ahorrar tokens de entrada."""
        output_data = output.model_dump() if hasattr(output, "model_dump") else output
        if isinstance(output_data, dict) and "platos" in output_data and isinstance(output_data["platos"], list):
            compact_platos = [
                {
                    "nombre": p.get("nombre"),
                    "categoria": p.get("categoria"),
                    "precio": p.get("precio"),
                    "alergenos": p.get("alergenos", []),
                    "descripcion": p.get("descripcion", ""),
                }
                for p in output_data["platos"]
            ]
            output_data = {
                "total_platos": output_data.get("total_platos"),
                "categoria": output_data.get("categoria"),
                "platos": compact_platos,
            }
        return json.dumps(output_data, ensure_ascii=False, default=str)

    @staticmethod
    def _convert_tool_schema(fn: Callable) -> dict[str, Any]:
        """Convierte una función Python anotada a formato JSON Schema extrayendo descripciones de su docstring."""
        sig = inspect.signature(fn)
        doc = fn.__doc__ or fn.__name__
        doc_lines = doc.strip().splitlines()
        summary = doc_lines[0].strip() if doc_lines else fn.__name__

        # Extraer descripciones de parámetros desde la sección Args del docstring
        param_descriptions: dict[str, str] = {}
        for line in doc_lines[1:]:
            match = re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.+)$", line)
            if match:
                param_descriptions[match.group(1)] = match.group(2).strip()

        props: dict[str, Any] = {}
        required: list[str] = []

        for name, param in sig.parameters.items():
            py_type = param.annotation
            type_str = "string"
            if py_type is int:
                type_str = "integer"
            elif py_type is bool:
                type_str = "boolean"

            desc = param_descriptions.get(name, f"Parámetro {name}")
            props[name] = {"type": type_str, "description": desc}
            if param.default is inspect.Parameter.empty:
                required.append(name)

        return {
            "type": "function",
            "function": {
                "name": fn.__name__,
                "description": summary,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
            },
        }
