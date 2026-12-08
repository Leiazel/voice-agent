from collections import OrderedDict
import threading
import uuid
from app.agent.core import VoiceReservationAgent


class SessionManager:
    """Administrador en memoria de sesiones conversacionales con límite LRU acotado."""

    def __init__(self, max_sessions: int = 500) -> None:
        self.max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, VoiceReservationAgent] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None = None) -> tuple[str, VoiceReservationAgent]:
        """Obtiene una sesión existente o inicializa una nueva con desalojo LRU si se alcanza el límite."""
        sid = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
                return sid, self._sessions[sid]

            if len(self._sessions) >= self.max_sessions:
                self._sessions.popitem(last=False)

            agent = VoiceReservationAgent()
            self._sessions[sid] = agent
            return sid, agent

    def remove(self, session_id: str) -> bool:
        """Elimina una sesión activa."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear(self) -> None:
        """Limpia todas las sesiones en memoria."""
        with self._lock:
            self._sessions.clear()


session_manager = SessionManager()
