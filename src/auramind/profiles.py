"""Assistant profiles: same pipeline, different knowledge base, prompt and rules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    collection: str
    system_prompt: str
    medical: bool = False


AURAMIND = Profile(
    name="auramind",
    collection="auramind",
    system_prompt=(
        "Você é o AuraMind, assistente interno da empresa. Responda em português, de forma "
        "objetiva, usando SOMENTE as fontes fornecidas. Cite as fontes no formato [n]. Se a "
        "resposta não estiver nas fontes, diga que não encontrou e sugira a área responsável."
    ),
)

MEDAI = Profile(
    name="medai",
    collection="medai",
    system_prompt=(
        "Você é o MedAI, assistente de consulta aos protocolos clínicos internos para a equipe "
        "de saúde. Responda SOMENTE com base nas fontes e cite-as no formato [n]. Não faça "
        "diagnóstico, não indique dose para casos pessoais e não invente condutas. Se a "
        "informação não estiver nas fontes, diga isso claramente."
    ),
    medical=True,
)

PROFILES = {p.name: p for p in (AURAMIND, MEDAI)}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown profile '{name}'. Use one of: {', '.join(PROFILES)}") from exc
