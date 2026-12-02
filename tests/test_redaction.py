from auramind.redaction import redact


def test_masks_personal_data():
    text = (
        "Paciente João, CPF 123.456.789-09, e-mail joao.silva@exemplo.com, "
        "telefone (11) 98765-4321, empresa CNPJ 12.345.678/0001-90."
    )
    result = redact(text)
    assert "123.456.789-09" not in result.text
    assert "joao.silva@exemplo.com" not in result.text
    assert "98765-4321" not in result.text
    assert "12.345.678/0001-90" not in result.text
    assert result.counts == {"EMAIL": 1, "CNPJ": 1, "CPF": 1, "PHONE": 1}
    assert result.total == 4


def test_leaves_normal_text_alone():
    text = "Atendimento em até 60 minutos na cor amarela."
    assert redact(text).text == text
    assert redact(text).total == 0
