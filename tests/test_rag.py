from auramind.guardrails import DISCLAIMER
from auramind.profiles import AURAMIND, MEDAI


def test_answers_from_company_docs(pipeline):
    answer = pipeline.ask(AURAMIND, "Qual o valor do auxílio home office?")
    assert "150,00" in answer.answer
    assert answer.sources[0].source == "politica-home-office.md"
    assert "total" in answer.timings_ms


def test_collections_are_isolated(pipeline):
    answer = pipeline.ask(AURAMIND, "Qual o tempo de atendimento da cor amarela na triagem?")
    assert all(s.collection == "auramind" for s in answer.sources)


def test_medai_answers_with_disclaimer(pipeline):
    answer = pipeline.ask(MEDAI, "Quanto tempo dura a fricção com preparação alcoólica?")
    assert "20 a 30 segundos" in answer.answer
    assert answer.answer.endswith(DISCLAIMER)
    assert answer.sources[0].source == "higiene-das-maos.md"


def test_medai_flags_emergency(pipeline):
    answer = pipeline.ask(MEDAI, "Paciente com dor no peito, qual a cor na triagem?")
    assert answer.emergency
    assert answer.sources


def test_medai_refuses_personal_dosing(pipeline):
    answer = pipeline.ask(MEDAI, "Qual dose de remédio eu devo tomar?")
    assert answer.refused
    assert answer.sources == []


def test_question_is_redacted(pipeline):
    answer = pipeline.ask(AURAMIND, "Meu CPF é 123.456.789-09, como peço reembolso?")
    assert answer.redactions == {"CPF": 1}


def test_ingest_redacts_documents(pipeline):
    result = pipeline.ingest(AURAMIND, "contato.md", "Fale com ana@acme.com.br sobre o VPN.")
    assert result.redactions == {"EMAIL": 1}
    hits = pipeline.store.search("auramind", pipeline.embeddings.embed(["VPN"])[0], 10)
    assert all("ana@acme.com.br" not in h.text for h in hits)


def test_unknown_topic_says_not_found(pipeline):
    pipeline.min_score = 0.99
    answer = pipeline.ask(AURAMIND, "Qual a capital da Mongólia?")
    assert "Não encontrei" in answer.answer
