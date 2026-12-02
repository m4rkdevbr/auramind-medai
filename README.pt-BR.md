# AuraMind & MedAI

**Assistentes RAG privados que rodam com LLMs locais.** Um pipeline de recuperação, dois perfis de assistente:

- **AuraMind**: responde dúvidas de colaboradores sobre políticas internas da empresa.
- **MedAI**: responde dúvidas de profissionais de saúde sobre protocolos clínicos, com guardrails médicos.

Documentos, embeddings e o modelo ficam na sua própria máquina (PostgreSQL + pgvector e Ollama). Dados pessoais são mascarados antes de qualquer indexação ou envio ao modelo (LGPD).

🇺🇸 [Read in English](README.md)

> **Sobre este repositório.** Esta é uma **implementação de referência** escrita do zero para o meu portfólio. Ela reproduz a arquitetura de assistentes RAG privados que construí, mas **não contém código, dados nem documentos de clientes**. Tudo em `sample_docs/` é fictício e foi escrito só para esta demo.

[![CI](https://github.com/m4rkdevbr/auramind-medai/actions/workflows/ci.yml/badge.svg)](https://github.com/m4rkdevbr/auramind-medai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

## Arquitetura

```mermaid
flowchart LR
    D[Documentos<br/>.md / .txt] --> R1[Mascaramento de PII<br/>CPF, CNPJ, e-mail, telefone]
    R1 --> C[Chunking<br/>janelas por parágrafo]
    C --> E[Embeddings<br/>Ollama nomic-embed-text]
    E --> V[(PostgreSQL + pgvector<br/>índice HNSW cosseno)]

    Q[Pergunta] --> R2[Mascaramento de PII]
    R2 --> G{Guardrails<br/>só MedAI}
    G -- dose individual --> X[Recusa]
    G -- ok / alerta de emergência --> QE[Embedding da pergunta]
    QE --> V
    V --> K[Top-k trechos<br/>filtro de score mínimo]
    K --> L[LLM local<br/>Ollama llama3.1:8b]
    L --> A[Resposta com citações n<br/>+ aviso / alerta de emergência]
```

| Módulo | O que faz |
|---|---|
| `redaction.py` | Mascara CPF, CNPJ, e-mail e telefone nos documentos **e** nas perguntas |
| `chunking.py` | Divide o texto em janelas sobrepostas que respeitam parágrafos |
| `providers.py` | Embeddings e chat via Ollama, com alternativas sem modelo (embeddings por hash, resposta extrativa) |
| `store.py` | Armazenamento em memória e PostgreSQL + pgvector (índice HNSW, checagem de dimensão) |
| `guardrails.py` | Regras do MedAI: recusa dose individual, sinaliza emergências, adiciona aviso |
| `profiles.py` | Coleção, prompt de sistema e regras de cada assistente |
| `rag.py` | O pipeline: indexar e perguntar, com tempo de cada etapa |
| `api.py` / `cli.py` | Serviço FastAPI e linha de comando |

## Como rodar

### Opção 1: stack completa com Docker (Ollama + pgvector)

```bash
docker compose up --build
# na primeira vez baixa llama3.1:8b e nomic-embed-text (~5 GB)
```

Depois indexe os documentos de exemplo e pergunte:

```bash
docker compose exec api auramind ingest sample_docs
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"profile":"medai","question":"Qual o tempo de atendimento para a cor laranja?"}'
```

Documentação interativa: http://localhost:8000/docs

### Opção 2: sem modelo e sem banco (roda em segundos)

A configuração padrão usa embeddings por hash, armazenamento em memória e uma resposta extrativa que cita as frases mais relevantes. Serve para experimentar o pipeline e para os testes.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
auramind ask medai "Qual o tempo de atendimento para pacientes classificados como laranja?"
```

Saída real:

```text
Laranja: muito urgente, atendimento em até 10 minutos. ...

Informação baseada nos protocolos internos indexados. Não substitui avaliação
clínica nem prescrição de um profissional habilitado.

Fontes:
  [1] protocolo-triagem.md (score 0.50)
  ...
```

Para usar Ollama e pgvector fora do Docker, copie `.env.example` para `.env` e ajuste.

## API

| Método | Rota | Corpo | Retorno |
|---|---|---|---|
| `GET` | `/health` | | status e quantidade de trechos por perfil |
| `POST` | `/documents` | `{profile, source, text}` | trechos criados e PII mascarada |
| `POST` | `/ask` | `{profile, question}` | resposta, fontes com score, mascaramentos, `emergency`, `refused`, tempos em ms |

Perfil desconhecido retorna `404`.

## Guardrails e privacidade

- **LGPD:** CPF, CNPJ, e-mail e telefone viram `[CPF]`, `[EMAIL]` etc. antes da indexação e antes de a pergunta chegar ao modelo. A resposta informa quantos itens foram mascarados.
- **Respostas fundamentadas:** o modelo só vê os trechos recuperados e precisa citá-los como `[n]`. Trechos abaixo de um score mínimo são descartados e, quando nada relevante é encontrado, o assistente diz isso em vez de inventar.
- **MedAI:**
  - perguntas pedindo dose ou prescrição para uma pessoa específica são recusadas;
  - termos de emergência (dor no peito, falta de ar, inconsciência e outros, sem depender de acento) colocam um alerta de emergência no topo da resposta;
  - toda resposta termina com o aviso de que não substitui avaliação clínica.
- **Local por padrão:** com Ollama e pgvector, nenhum documento ou pergunta sai da sua rede.

## Desempenho

Cada resposta traz `timings_ms` com o tempo de embedding, recuperação e geração, para você medir no seu hardware. No modo sem modelo, o pipeline inteiro leva menos de 1 ms com os documentos de exemplo. Com Ollama, o tempo total é dominado pela geração e depende do modelo e da GPU; a busca no pgvector com índice HNSW fica na casa de poucos milissegundos nessa escala.

## Testes

```bash
pytest            # 25 testes rodam sem banco (os de pgvector são pulados)
AURAMIND_TEST_DATABASE_URL=postgresql://auramind:auramind@localhost:5432/auramind pytest
ruff check . && ruff format --check .
```

O CI (GitHub Actions) roda lint e a suíte completa contra um container pgvector real.

## Stack

Python 3.11+, FastAPI, Pydantic Settings, httpx, psycopg 3, pgvector, Ollama, pytest, ruff, Docker Compose, GitHub Actions.

## Autor

**Fábio Marques**, Full-Stack & AI Engineer · [GitHub](https://github.com/m4rkdevbr) · [LinkedIn](https://www.linkedin.com/in/m4rkdev/)

Licença MIT.
