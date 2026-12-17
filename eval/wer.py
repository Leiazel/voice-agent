import unicodedata

_NUMBER_WORDS_ES = {
    "0": "cero",
    "1": "uno",
    "2": "dos",
    "3": "tres",
    "4": "cuatro",
    "5": "cinco",
    "6": "seis",
    "7": "siete",
    "8": "ocho",
    "9": "nueve",
    "10": "diez",
    "12": "doce",
    "13": "trece",
    "15": "quince",
    "20": "veinte",
    "21": "veintiuno",
    "30": "treinta",
}


def _normalize_asr_tokens(text: str) -> list[str]:
    """Normaliza puntuación, tildes y dígitos equivalentes (ITN) para cálculo estándar de WER en español."""
    cleaned = text.lower().strip()
    no_accents = "".join(
        c for c in unicodedata.normalize("NFD", cleaned) if unicodedata.category(c) != "Mn"
    )
    tokens: list[str] = []
    for raw in no_accents.split():
        w = raw.strip(".,;:!?¿¡\"'()[]{}-")
        if not w:
            continue
        tokens.append(_NUMBER_WORDS_ES.get(w, w))
    return tokens


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Calcula el Word Error Rate (WER) entre una transcripción de referencia y una hipótesis
    utilizando distancia de edición a nivel de palabras (Levenshtein).
    """
    ref_words = _normalize_asr_tokens(reference)
    hyp_words = _normalize_asr_tokens(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # Deletion
                    dp[i][j - 1] + 1,      # Insertion
                    dp[i - 1][j - 1] + 1,  # Substitution
                )

    return round(dp[n][m] / n, 4)
