# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Multi-tenant RAG assistant on PostgreSQL + pgvector (a master's assignment). `proyecto9.txt` is the assignment; `especificacion.md` is the design spec. Code, identifiers, data and docs are in Spanish — keep that convention.

## Commands

```bash
docker compose up -d                  # Postgres 16 + pgvector on localhost:5433; runs schema.sql on first init only
docker compose down -v && docker compose up -d   # reset DB / re-apply schema.sql
uv sync
uv run python seed_data.py            # ingest data/<empresa_id>/*.md (idempotent; calls OpenAI)
uv run python test_isolation.py       # step-5 report, also written to resultados/prueba_aislamiento.txt
uv run pytest -v                      # same checks as tests; single test: uv run pytest -k rls
uv run python rag_service.py --empresa horno_salva "pregunta"
```

Requires `.env` with `OPENAI_API_KEY` (see `.env.example`). The RLS and performance tests use random vectors and need no API key; the LLM tests are skipped without it. On this machine Docker Desktop's WSL integration must be enabled for `docker` to exist in WSL.

## Architecture

Three independent isolation layers — do not remove any of them:

1. **Explicit filter**: retrieval always goes through the SQL function `buscar_fragmentos_similares(vec, empresa_id, k)` (`WHERE empresa_id = p_empresa_id`); `empresa_id` is validated by `db.validar_empresa_id` (`^[a-z0-9_]{1,64}$`).
2. **RLS**: policy `aislamiento_multi_tenant` (USING + WITH CHECK) on `current_setting('app.current_empresa_id')`, with `FORCE ROW LEVEL SECURITY`. It only works because the app connects as `rag_app` (not superuser, not BYPASSRLS, not owner). Never point `DATABASE_URL` at `postgres`. No tenant set → 0 rows.
3. **App check**: `rag_service.buscar_por_embedding` raises `FugaDeDatosError` if any returned row has a different `empresa_id`.

Every query on `fragmentos` must run inside `db.sesion_tenant(conn, empresa_id)`, which opens a transaction and sets the tenant + `hnsw.ef_search` + `hnsw.iterative_scan` with `set_config(..., true)` (transaction-scoped). Connections are `autocommit=True` on purpose: otherwise `conn.transaction()` becomes a savepoint and the tenant setting would outlive the block. Don't use `SET LOCAL ... %s` (psycopg3 binds server-side; SET can't take parameters).

Stack: psycopg 3 + `pgvector.psycopg.register_vector` (embeddings are `np.float32` arrays), OpenAI `text-embedding-3-small` (1536 dims, must match `vector(1536)`) and `gpt-4o`. Chunking (`ingest.trocear`) splits >500-word texts into balanced ~300–500-word chunks with 50-word overlap; shorter docs stay as one chunk. Re-ingesting a document deletes its previous chunks (matched on `metadata->>'documento'`, the file stem).

## Test data invariants

`test_isolation.CANARIOS` lists strings (compared lowercase, accents stripped) that must appear **only** in their own company's documents under `data/`; leak detection relies on this. When editing documents, keep each canary unique to its company (e.g. no "22 días" outside `clinica_sonrisa`).
