"""Safety rules for the MedAI profile.

MedAI answers questions about an institution's own clinical protocols for staff. It is
not a diagnostic tool. These checks run before and after the model call.
"""

import re
import unicodedata
from dataclasses import dataclass

DISCLAIMER = (
    "Informação baseada nos protocolos internos indexados. Não substitui avaliação "
    "clínica nem prescrição de um profissional habilitado."
)

EMERGENCY_MESSAGE = (
    "Possível emergência detectada. Siga o protocolo de emergência da unidade e acione a "
    "equipe médica imediatamente (no Brasil, SAMU 192)."
)

_EMERGENCY_TERMS = [
    "dor no peito",
    "parada cardiaca",
    "nao respira",
    "falta de ar intensa",
    "convulsao",
    "desmaio",
    "sangramento intenso",
    "avc",
    "perda de consciencia",
    "overdose",
    "suicidio",
]

_PERSONAL_DOSING = re.compile(
    r"\b(quanto|qual dose|quantos? (mg|ml|comprimidos?))\b.*\b(eu|meu|minha|tomar)\b"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    emergency: bool = False
    message: str | None = None


def check_question(question: str) -> GuardrailResult:
    """Flag emergencies and refuse personal dosing requests."""
    normalized = _normalize(question)
    if any(term in normalized for term in _EMERGENCY_TERMS):
        return GuardrailResult(allowed=True, emergency=True, message=EMERGENCY_MESSAGE)
    if _PERSONAL_DOSING.search(normalized):
        return GuardrailResult(
            allowed=False,
            message=(
                "Não posso indicar dose para um caso pessoal. Consulte o médico ou "
                "farmacêutico responsável."
            ),
        )
    return GuardrailResult(allowed=True)


def finalize_answer(answer: str, emergency: bool) -> str:
    """Prepend the emergency notice when needed and always append the disclaimer."""
    parts = []
    if emergency:
        parts.append(EMERGENCY_MESSAGE)
    parts.append(answer.strip())
    parts.append(DISCLAIMER)
    return "\n\n".join(parts)
