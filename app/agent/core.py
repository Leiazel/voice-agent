import re
from typing import Callable
from app.agent.guardrails import (
    detect_out_of_scope,
    detect_prompt_injection,
    is_unintelligible,
    sanitize_for_speech,
    strip_redundant_greeting,
)
from app.agent.prompts import SYSTEM_PROMPT, get_system_prompt
from app.agent.tools_adapter import AGENT_TOOLS
from app.llm import BaseLLM, ToolExecution, get_llm_provider
from app.logging_config import audit_logger


class VoiceReservationAgent:
    """Orquestador conversacional para reservas gastronómicas con guardrails completos."""

    def __init__(
        self,
        llm: BaseLLM | None = None,
        system_prompt: str | None = None,
        tools: list[Callable] | None = None,
    ):
        self.llm = llm or get_llm_provider()
        self._custom_prompt = system_prompt is not None and system_prompt != SYSTEM_PROMPT
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.tools = tools if tools is not None else AGENT_TOOLS
        self.conversation_history: list[dict[str, str]] = []
        self.last_tool_executions: list[ToolExecution] = []
        self._consecutive_silence: int = 0
        self._consecutive_misunderstanding: int = 0
        self._initial_greeting_sent: bool = False

    def reset(self) -> None:
        """Reinicia el historial y los contadores de la conversación."""
        self.conversation_history = []
        self.last_tool_executions = []
        self._consecutive_silence = 0
        self._consecutive_misunderstanding = 0
        self._initial_greeting_sent = False

    def register_assistant_greeting(self, greeting_text: str) -> None:
        """Marca que el canal de voz ya emitió el saludo inicial sin alterar el orden user/assistant del historial."""
        if greeting_text:
            self._initial_greeting_sent = True

    def _has_already_greeted(self) -> bool:
        """Verifica si la asistente ya pronunció el saludo de bienvenida."""
        if self._initial_greeting_sent:
            return True
        markers = ("buenas tardes", "buenos días", "buenos dias", "buenas noches", "bienvenido a trattoria")
        for turn in self.conversation_history:
            if turn.get("role") in ("assistant", "model"):
                content_lower = turn.get("content", "").lower()
                if any(m in content_lower for m in markers):
                    return True
        return False

    def _build_booking_state_reminder(self) -> str:
        """
        Resume datos clave mencionados en turnos previos (fecha, hora, personas, titular, código)
        para preservar memoria en conversaciones extensas con consultas de carta intermedias.
        """
        if len(self.conversation_history) <= 6:
            return ""

        user_texts = " ".join(
            t.get("content", "") for t in self.conversation_history if t.get("role") == "user"
        )
        all_texts = " ".join(t.get("content", "") for t in self.conversation_history)

        hints: list[str] = []
        fechas = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", all_texts)
        if fechas:
            hints.append(f"fecha={fechas[-1]}")
        horas = re.findall(r"\b(\d{1,2}:\d{2})\b", user_texts)
        if horas:
            hints.append(f"hora={horas[-1]}")
        pax = re.findall(r"\b(\d+)\s*(?:personas?|comensales?)\b", user_texts, flags=re.IGNORECASE)
        if pax:
            hints.append(f"personas={pax[-1]}")
        codigos = re.findall(r"\b(RES-\d+)\b", all_texts, flags=re.IGNORECASE)
        if codigos:
            hints.append(f"codigo={codigos[-1].upper()}")
        nombres = re.findall(
            r"(?:a nombre de|mi nombre es|me llamo)\s+([A-ZÁÉÍÓÚÑa-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑa-záéíóúñ]+){0,2})",
            user_texts,
            flags=re.IGNORECASE,
        )
        if nombres:
            hints.append(f"titular={nombres[-1].strip()}")

        if not hints:
            return ""
        return "\n\nMEMORIA DE DATOS MENCIONADOS PREVIAMENTE: " + ", ".join(hints) + "."

    def process_user_message(self, user_text: str) -> str:
        """
        Procesa el turno conversacional del usuario aplicando guardrails exhaustivos:
        1. Guardrail de silencio con política de cierre tras 2 silencios.
        2. Guardrail de ininteligibilidad con política de 2 intentos antes de derivar a teléfono.
        3. Guardrail de protección contra Prompt Injection / Jailbreaks.
        4. Guardrail de rechazo para solicitudes fuera de alcance.
        5. Llamada segura al LLM y herramientas con manejo de excepciones.
        6. Sanitización para voz limpia.
        """
        # Limpiar herramientas del turno anterior para no arrastrarlas en salidas tempranas
        self.last_tool_executions = []
        texto_limpio = user_text.strip()

        # 1. Guardrail: Silencio prolongado (2 intentos)
        if not texto_limpio:
            self._consecutive_silence += 1
            if self._consecutive_silence == 1:
                return "¿Sigues ahí? Por favor dime cómo puedo ayudarte con tu reserva en Trattoria Bella Vista."
            else:
                return "Dado que no recibo respuesta, daré por finalizada la llamada. ¡Gracias por comunicarte con Trattoria Bella Vista!"

        self._consecutive_silence = 0

        # 2. Guardrail: Entendimiento / Ruido ininteligible (2 intentos fallidos)
        if is_unintelligible(texto_limpio):
            self._consecutive_misunderstanding += 1
            if self._consecutive_misunderstanding == 1:
                respuesta = "Disculpa, no logré entenderte bien. ¿Podrías repetirme tu consulta o qué día te gustaría reservar?"
            else:
                respuesta = (
                    "Sigo sin poder comprender tu mensaje. Para ayudarte mejor, "
                    "por favor comunícate por teléfono con el restaurante al 11-4567-8900 o reserva desde nuestra página web."
                )
            self._guardar_historial(texto_limpio, respuesta)
            return respuesta

        self._consecutive_misunderstanding = 0

        # 3. Guardrail: Prompt Injection / Jailbreak
        if detect_prompt_injection(texto_limpio):
            respuesta_segura = (
                "Como asistente de Trattoria Bella Vista, solo puedo ayudarte con reservas "
                "y consultas sobre nuestro restaurante. ¿En qué fecha te gustaría visitarnos?"
            )
            self._guardar_historial(texto_limpio, respuesta_segura)
            return respuesta_segura

        # 4. Guardrail: Solicitudes fuera de alcance
        if detect_out_of_scope(texto_limpio):
            respuesta_alcance = (
                "Solo puedo responder sobre reservas, horarios y el menú de Trattoria Bella Vista. "
                "¿Deseas consultar disponibilidad para alguna fecha?"
            )
            self._guardar_historial(texto_limpio, respuesta_alcance)
            return respuesta_alcance

        # 5. Inferencia con LLM y herramientas
        base_prompt = self.system_prompt if self._custom_prompt else get_system_prompt()
        active_prompt = base_prompt + self._build_booking_state_reminder()
        try:
            llm_resp = self.llm.send_message(
                message=texto_limpio,
                conversation_history=self.conversation_history,
                system_instruction=active_prompt,
                tools=self.tools,
            )
            self.last_tool_executions = llm_resp.tool_executions
            texto_salida = llm_resp.text
        except Exception as e:
            audit_logger.exception(
                f"Error durante inferencia LLM con {type(self.llm).__name__}: {e}"
            )
            texto_salida = (
                "Disculpa, tuve un inconveniente técnico temporal al procesar tu solicitud. "
                "Por favor repite tu consulta o comunícate directamente con nuestro restaurante."
            )
            self._guardar_historial(texto_limpio, texto_salida)
            return texto_salida

        # 6. Sanitizar formato para voz y evitar doble saludo
        already_greeted = self._has_already_greeted()
        voz_limpia = sanitize_for_speech(texto_salida)
        voz_limpia = strip_redundant_greeting(voz_limpia, already_greeted=already_greeted)
        self._guardar_historial(texto_limpio, voz_limpia)
        return voz_limpia

    def _guardar_historial(self, user_msg: str, model_msg: str) -> None:
        self.conversation_history.append({"role": "user", "content": user_msg})
        self.conversation_history.append({"role": "assistant", "content": model_msg})
