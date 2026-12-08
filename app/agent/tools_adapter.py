"""Adaptadores de herramientas para ser consumidos por los LLMs (Gemini, Ollama)."""

from typing import Any
from app.tools import (
    cancelar_reserva,
    consultar_alergenos,
    consultar_menu,
    crear_reserva,
    revisar_disponibilidad,
)


def tool_revisar_disponibilidad(fecha: str, hora: str, personas: int) -> dict[str, Any]:
    """Consulta la disponibilidad de mesas para una fecha, hora y cantidad de personas.

    Args:
        fecha: Fecha en formato AAAA-MM-DD (ejemplo: 2026-11-05).
        hora: Hora del turno en formato HH:MM (turnos de almuerzo 12:00 a 15:30 o cena 20:00 a 23:30).
        personas: Cantidad de comensales (de 1 a 8 personas).
    """
    res = revisar_disponibilidad(fecha=str(fecha), hora=str(hora), personas=int(personas))
    return res.model_dump()


def tool_crear_reserva(nombre: str, fecha: str, hora: str, personas: int) -> dict[str, Any]:
    """Crea una reserva en el restaurante una vez confirmados los datos con el cliente.

    Args:
        nombre: Nombre completo del titular de la reserva.
        fecha: Fecha de la reserva en formato AAAA-MM-DD.
        hora: Hora de la reserva en formato HH:MM.
        personas: Cantidad de personas (de 1 a 8).
    """
    res = crear_reserva(nombre=str(nombre), fecha=str(fecha), hora=str(hora), personas=int(personas))
    return res.model_dump()


def tool_cancelar_reserva(id_reserva: str) -> dict[str, Any]:
    """Cancela una reserva existente utilizando su código identificador.

    Args:
        id_reserva: Código único de la reserva (ejemplo: RES-1001).
    """
    res = cancelar_reserva(id_reserva=str(id_reserva))
    return res.model_dump()


def tool_consultar_alergenos(nombre_plato: str, alergeno: str | None = "") -> dict[str, Any]:
    """Consulta los alérgenos conocidos de un plato del menú de Trattoria Bella Vista.

    Args:
        nombre_plato: Nombre del plato consultado (ejemplo: Risotto de hongos, Ensalada Caprese).
        alergeno: Alérgeno específico a verificar (ejemplo: gluten, lacteos, nueces). Opcional, usar cadena vacía si consulta general.
    """
    alerg = alergeno.strip() if isinstance(alergeno, str) and alergeno.strip() else None
    res = consultar_alergenos(nombre_plato=str(nombre_plato), alergeno=alerg)
    return res.model_dump()


def tool_consultar_menu(categoria: str | None = "") -> dict[str, Any]:
    """Consulta los platos, pastas, especialidades y bebidas de la carta de Trattoria Bella Vista.

    Args:
        categoria: Categoría a consultar ('entradas', 'principales', 'pastas', 'postres', 'bebidas' o 'todas').
    """
    cat = categoria.strip() if isinstance(categoria, str) and categoria.strip() else None
    if cat and cat.lower() in ("todas", "todo", "todos", "all", "carta", "general"):
        cat = None
    res = consultar_menu(categoria=cat)
    return res.model_dump()


AGENT_TOOLS = [
    tool_revisar_disponibilidad,
    tool_crear_reserva,
    tool_cancelar_reserva,
    tool_consultar_alergenos,
    tool_consultar_menu,
]
