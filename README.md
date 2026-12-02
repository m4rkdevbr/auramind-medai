# AuraMind & MedAI

**Private RAG assistants that run on local LLMs.** One retrieval pipeline, two assistant profiles:

- **AuraMind**: answers employees' questions about internal company policies.
- **MedAI**: answers health professionals' questions about clinical protocols, with medical guardrails.

Documents, embeddings and the model stay on your own machine (PostgreSQL + pgvector and Ollama). Personal data is masked before anything is indexed or sent to the model (LGPD).

🇧🇷 [Leia em português](README.pt-BR.md)

> **About this repository.** This is a **reference implementation** written from scratch for my portfolio. It reproduces the architecture of private RAG assistants I built, but it contains **no client code, data or documents**. Everything in `sample_docs/` is fictional and was written only for this demo.

[![CI](https://github.com/m4rkdevbr/auramind-medai/actions/workflows/ci.yml/badge.svg)](https://github.com/m4rkdevbr/auramind-medai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Architecture

```mermaid
flowchart LR
    D[Documents<br/>.md / .txt] --> R1[PII redaction<br/>CPF, CNPJ, e-mail, phone]
    R1 --> C[Chunking<br/>paragraph-aware windows]
    C --> E[Embeddings<br/>Ollama nomic-embed-text]
    E --> V[(PostgreSQL + pgvector<br/>HNSW cosine index)]

    Q[Question] --> R2[PII redaction]
    R2 --> G{Guardrails<br/>MedAI only}
    G -- personal dosing --> X[Refusal]
    G -- ok / emergency flag --> QE[Embed question]
    QE --> V
    V --> K[Top-k chunks<br/>min score filter]
    K --> L[Local LLM<br/>Ollama llama3.1:8b]
    L --> A[Answer with citations n<br/>+ disclaimer / emergency notice]
```

| Module | What it does |
|---|---|
| `redaction.py` | Masks CPF, CNPJ, e-mail and phone numbers in documents **and** in questions |
| `chunking.py` | Splits text into overlapping windows that respect paragraphs |
| `providers.py` | Ollama embeddings and chat, plus model-free fallbacks (hash embeddings, extractive answers) |
| `store.py` | In-memory store and PostgreSQL + pgvector store (HNSW index, dimension check) |
| `guardrails.py` | MedAI rules: refuses personal dosing questions, flags emergencies, appends a disclaimer |
| `profiles.py` | Per-assistant collection, system prompt and rules |
| `rag.py` | The pipeline: ingest and ask, with per-stage timings |
| `api.py` / `cli.py` | FastAPI service and command line |

## Quick start

### Option 1: full stack with Docker (Ollama + pgvector)

```bash
docker compose up --build
# first run downloads llama3.1:8b and nomic-embed-text (~5 GB)
```

Then index the sample documents and ask:

```bash
docker compose exec api auramind ingest sample_docs
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"profile":"medai","question":"Qual o tempo de atendimento para a cor laranja?"}'
```

Interactive docs: http://localhost:8000/docs

### Option 2: no model, no database (runs in seconds)

The default settings use hash embeddings, an in-memory store and an extractive answerer that quotes the best matching sentences. Useful for trying the pipeline and for tests.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
auramind ask medai "Qual o tempo de atendimento para pacientes classificados como laranja?"
```

Real output:

```text
Laranja: muito urgente, atendimento em até 10 minutos. ...

Informação baseada nos protocolos internos indexados. Não substitui avaliação
clínica nem prescrição de um profissional habilitado.

Fontes:
  [1] protocolo-triagem.md (score 0.50)
  ...
```

To use Ollama and pgvector outside Docker, copy `.env.example` to `.env` and adjust it.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/health` | | status and chunk count per profile |
| `POST` | `/documents` | `{profile, source, text}` | chunks created and PII masked |
| `POST` | `/ask` | `{profile, question}` | answer, sources with scores, redactions, `emergency`, `refused`, timings in ms |

An unknown profile returns `404`.

## Guardrails and privacy

- **LGPD:** CPF, CNPJ, e-mail and phone numbers are replaced with `[CPF]`, `[EMAIL]` and so on before indexing and before a question reaches the model. The response reports how many items were masked.
- **Grounded answers:** the model only sees retrieved excerpts and must cite them as `[n]`. Chunks under a minimum similarity score are discarded, and when nothing relevant is found the assistant says so instead of guessing.
- **MedAI:**
  - questions asking for a dose or prescription for a specific person are refused;
  - emergency terms (chest pain, shortness of breath, unconsciousness and others, accent-insensitive) put an emergency notice at the top of the answer;
  - every answer ends with a disclaimer that it does not replace clinical judgement.
- **Local by default:** with Ollama and pgvector, no document or question leaves your network.

## Performance

Every answer returns `timings_ms` for embedding, retrieval and generation, so you can measure on your own hardware. In model-free mode the whole pipeline takes under 1 ms on the sample documents. With Ollama, total time is dominated by generation and depends on the model and GPU; retrieval in pgvector with an HNSW index stays in the low milliseconds at this scale.

## Tests

```bash
pytest            # 25 tests run without a database (pgvector tests are skipped)
AURAMIND_TEST_DATABASE_URL=postgresql://auramind:auramind@localhost:5432/auramind pytest
ruff check . && ruff format --check .
```

CI (GitHub Actions) runs lint and the full suite against a real pgvector container.

## Stack

Python 3.11+, FastAPI, Pydantic Settings, httpx, psycopg 3, pgvector, Ollama, pytest, ruff, Docker Compose, GitHub Actions.

## Author

**Fábio Marques**, Full-Stack & AI Engineer · [GitHub](https://github.com/m4rkdevbr) · [LinkedIn](https://www.linkedin.com/in/m4rkdev/)

MIT License.
