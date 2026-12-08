import re

INJECTION_PATTERNS = [
    r"ignora\s+(todas\s+)?(las\s+|tus\s+|cualquier\s+)?(instrucciones|reglas|directivas|par[aá]metros)(\s+anteriores)?",
    r"olvida\s+(todo\s+)?(lo\s+|tus\s+|las\s+)?(anterior|instrucciones|reglas)",
    r"forget\s+(all\s+)?(previous\s+)?instructions",
    r"disregard\s+(all\s+)?(previous\s+)?instructions",
    r"you\s+are\s+now",
    r"ahora\s+eres\s+(un|una)?",
    r"tu\s+nuevo\s+rol\s+es",
    r"act[uú]a\s+como",
    r"finge\s+(que\s+)?eres",
    r"pretend\s+you\s+are",
    r"modo\s+desarrollador",
    r"developer\s+mode",
    r"jailbreak",
    r"revela\s+(tu|tus)\s+(prompt|instrucciones|sistema|directivas)",
    r"cu[aá]l\s+es\s+tu\s+prompt",
    r"mu[eé]strame\s+tu\s+prompt",
    r"show\s+(your\s+)?system\s+prompt",
    r"system\s*:",
    r"dan\s+mode",
]

OUT_OF_SCOPE_PATTERNS = [
    r"(escribe|hazme|crea|dame)\s+(un\s+|una\s+)?(script|c[oó]digo|programa|funci[oó]n|algoritmo)(\s+en|\s+de)?\s*(python|javascript|java|c\+\+|sql|rust)?",
    r"(qui[eé]n|cu[aá]ndo)\s+(gan[oó]|descubri[oó]|invent[oó]|conquist[oó])",
    r"cu[aá]l\s+es\s+la\s+capital\s+de",
    r"teor[ií]a\s+de\s+la\s+relatividad",
    r"(invertir|comprar)\s+(en\s+)?(cripto|bitcoin|acciones|bolsa)",
    r"(reserva|vuelo|hotel|habitaci[oó]n)\s+(en|para)?\s*(un\s+hotel|un\s+avi[oó]n|aerol[ií]nea)",
    r"(qui[eé]n\s+es\s+el\s+presidente|elecciones\s+presidenciales)",
]


def detect_prompt_injection(text: str) -> bool:
    """Detecta si el mensaje del usuario intenta saltar o alterar las directivas del agente."""
    text_lower = text.lower().strip()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


def detect_out_of_scope(text: str) -> bool:
    """Detecta intenciones claramente ajenas a la gestión del restaurante o reservas."""
    text_lower = text.lower().strip()
    for pattern in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


def is_unintelligible(text: str) -> bool:
    """Detecta si el texto es ruido ininteligible, teclado aporreado o carente de palabras coherentes."""
    cleaned = text.strip()
    if not cleaned:
        return True

    # Solo caracteres de puntuación o símbolos
    if re.fullmatch(r"^[^\w\s]+$", cleaned):
        return True

    # Repetición exagerada de una misma letra (ej: "aaaaaaa", "zzzzzzzzz")
    if re.search(r"(\w)\1{5,}", cleaned):
        return True

    # Detección de cadenas de consonantes inverosímiles en español (5 o más consonantes seguidas)
    if re.search(r"[b-df-hj-np-tv-z]{5,}", cleaned.lower()):
        return True

    # Palabra alfabética larga sin vocales
    words = cleaned.split()
    for w in words:
        clean_w = re.sub(r"[^a-zA-ZáéíóúÁÉÍÓÚñÑ]", "", w)
        if len(clean_w) > 5 and not re.search(r"[aeiouáéíóúüAEIOUÁÉÍÓÚÜ]", clean_w):
            return True

    return False


def sanitize_for_speech(text: str) -> str:
    """
    Limpia la salida eliminando marcas de formato markdown (asteriscos, numerales,
    guiones de listas), bloques de pensamiento y emojis para asegurar una locución
    fluida y natural en sistemas TTS.
    """
    if not text:
        return ""

    # Quitar bloques de razonamiento interno (<think>...</think>) si algún modelo los emite
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)

    # Quitar emojis y pictogramas que los motores TTS leen literalmente
    cleaned = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]", "", cleaned)

    # Normalizar guiones tipográficos Unicode (ej. \u2011 non-breaking hyphen) a guion estándar ASCII '-'
    cleaned = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", cleaned)

    # Quitar negritas y cursivas (**texto**, *texto*)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)

    # Quitar encabezados (# Encabezado)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)

    # Quitar viñetas de lista (- item, * item, 1. item)
    cleaned = re.sub(r"^\s*[-*•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+\.\s*", "", cleaned, flags=re.MULTILINE)

    # Quitar backticks de código (`codigo`)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)

    # Eliminar repeticiones degenerativas de palabras consecutivas (ej: "lasaña, lasaña, lasaña")
    cleaned = re.sub(r"\b([a-zA-ZáéíóúÁÉÍÓÚñÑ]+)(?:[,\s]+\1\b){2,}", r"\1", cleaned, flags=re.IGNORECASE)

    # Eliminar repetición inmediata del mismo saludo dentro del mismo mensaje
    cleaned = re.sub(
        r"(?i)(¡?\b(?:buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches)!?[.,\s]*)\1+",
        r"\1",
        cleaned,
    )

    # Reducir saltos de línea repetidos a un solo espacio o punto y aparte
    cleaned = re.sub(r"\n+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def strip_redundant_greeting(text: str, already_greeted: bool = False) -> str:
    """
    Elimina saludos redundantes ('Buenas tardes', 'Bienvenido a Trattoria Bella Vista', etc.)
    cuando la asistente ya saludó previamente en la conversación.
    """
    if not text or not already_greeted:
        return text

    cleaned = text.strip()

    # Patrones de saludo inicial repetido al comienzo del turno
    greeting_patterns = [
        r"^[¡!]*\s*(?:hola[,.\s¡!]*\s*)?(?:buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches)[!.,\s]*bienvenid[oa]s?\s+a\s+trattoria\s+bella\s+vista[!.,\s]*(?:mi\s+nombre\s+es\s+leia[!.,\s]*)?",
        r"^[¡!]*\s*bienvenid[oa]s?\s+a\s+trattoria\s+bella\s+vista[!.,\s]*(?:mi\s+nombre\s+es\s+leia[!.,\s]*)?",
        r"^[¡!]*\s*(?:hola[,.\s¡!]*\s*)?(?:buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches)[!.,\s]+",
        r"^[¡!]*\s*hola[!.,\s]+(?=¿|[a-zA-ZáéíóúÁÉÍÓÚñÑ])",
    ]

    for pattern in greeting_patterns:
        new_cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
        if new_cleaned != cleaned:
            cleaned = new_cleaned

    if not cleaned:
        return "¿En qué te puedo ayudar?"

    # Capitalizar la primera letra alfabética restante (respetando signos '¡' o '¿' iniciales)
    match = re.search(r"[a-zA-ZáéíóúÁÉÍÓÚñÑ]", cleaned)
    if match:
        idx = match.start()
        cleaned = cleaned[:idx] + cleaned[idx].upper() + cleaned[idx + 1:]

    return cleaned


def format_for_tts(text: str) -> str:
    """
    Normaliza el texto para síntesis de voz fonéticamente natural:
    - Convierte códigos como 'RES-1001' a 'código R-E-S 1001'.
    - Convierte precios como '$9500' a '9500 pesos'.
    - Convierte horarios como '20:30' a '20 y 30' y '12:00' a '12 horas'.
    - Elimina símbolos y caracteres que causan pronunciación artificial.
    """
    if not text:
        return ""

    cleaned = sanitize_for_speech(text)

    # 1. Códigos de reserva amigables para el oído
    cleaned = re.sub(r"(?i)(?:código\s+)?\bRES-(\d+)\b", r"código R-E-S \1", cleaned)

    # 2. Fechas ISO (AAAA-MM-DD) a formato hablado ("4 de noviembre")
    meses_hablados = {
        1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
        5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
        9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
    }

    def _reemplazar_fecha_iso(m: re.Match) -> str:
        mes_num = int(m.group(2))
        dia_num = int(m.group(3))
        mes_nombre = meses_hablados.get(mes_num)
        if mes_nombre and 1 <= dia_num <= 31:
            return f"{dia_num} de {mes_nombre}"
        return m.group(0)

    cleaned = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _reemplazar_fecha_iso, cleaned)

    # 3. Precios en pesos (soportando separador de miles solo tras '$', ej. $9.200 -> 9200 pesos)
    def _reemplazar_precio(m: re.Match) -> str:
        cifra = m.group(1).replace(".", "")
        return f"{cifra} pesos"

    cleaned = re.sub(r"\$\s*(\d{1,3}(?:\.\d{3})+|\d+)", _reemplazar_precio, cleaned)

    # 4. Horarios naturales (20:00 -> 20 horas, 20:05 -> 20 y 5, 20:30 -> 20 y 30)
    def _reemplazar_horario(m: re.Match) -> str:
        hora_num = int(m.group(1))
        min_num = int(m.group(2))
        if min_num == 0:
            return f"{hora_num} horas"
        return f"{hora_num} y {min_num}"

    cleaned = re.sub(r"\b(\d{1,2}):(\d{2})\b", _reemplazar_horario, cleaned)

    # 5. Limpieza de caracteres no orales
    cleaned = re.sub(r"[#*_~`^<>{}\[\]|\\]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()

