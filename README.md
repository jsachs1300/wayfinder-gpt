# Wayfinder GPT

Minimal backend skeleton for an AI routing service that enforces per-token policies,
tracks routing knowledge, and explains each decision. The service is implemented with
FastAPI and uses in-memory stores to keep configuration hot-reloadable.

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Example usage

```bash
curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"api_token":"demo-token","query":"Please summarize this article"}'
```
