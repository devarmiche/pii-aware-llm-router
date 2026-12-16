# pii-aware-llm-router

Document Q&A that anonymizes PII locally, then routes each question to a local model or a frontier API under an explicit, auditable sovereignty/cost rule. Every call is logged, so the trade-off in [`docs/BUSINESS_CASE.md`](docs/BUSINESS_CASE.md) is measured, not estimated.

```mermaid
flowchart LR
    U[User] --> A[Anonymizer] --> R{Router}
    R -->|PII detected| L[Local: mistral:7b]
    R -->|no PII| M[API: Mistral Large]
    L & M --> T[Tracker] --> S[Streamlit]
```

## Run it

```bash
echo "OPENROUTER_API_KEY=sk-or-..." > .env
docker compose up   # http://localhost:8501
```

Local dev: `uv sync && uv run streamlit run src/app.py`.


[MIT](LICENSE)
