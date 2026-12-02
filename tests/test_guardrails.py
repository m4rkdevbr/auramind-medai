from auramind.guardrails import DISCLAIMER, EMERGENCY_MESSAGE, check_question, finalize_answer


def test_detects_emergency_without_accents():
    result = check_question("Paciente com dor no peito e convulsão, o que fazer?")
    assert result.allowed and result.emergency
    assert result.message == EMERGENCY_MESSAGE


def test_refuses_personal_dosing():
    result = check_question("Quantos mg de dipirona eu devo tomar?")
    assert not result.allowed


def test_regular_protocol_question_is_allowed():
    result = check_question("Qual o tempo de atendimento da cor amarela?")
    assert result.allowed and not result.emergency


def test_finalize_adds_notice_and_disclaimer():
    text = finalize_answer("Resposta.", emergency=True)
    assert text.startswith(EMERGENCY_MESSAGE)
    assert text.endswith(DISCLAIMER)
