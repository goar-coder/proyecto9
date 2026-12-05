# Asistente RAG multitenant con PostgreSQL + pgvector

Asistente de IA que responde con los documentos internos de cada empresa cliente, guardados en una única base de datos PostgreSQL con pgvector. Cada empresa (tenant) solo puede recuperar sus propios fragmentos.

Empresas de prueba: **Horno Salva** (`horno_salva`), **Clínica Sonrisa** (`clinica_sonrisa`) y **Ruta Norte** (`ruta_norte`). Cada una tiene una política de vacaciones y otros dos documentos en `data/<empresa>/`.

## Cómo se garantiza el aislamiento

Son tres barreras independientes. Basta con que una funcione para que no haya fuga.

1. **Filtro explícito**: toda búsqueda pasa por `buscar_fragmentos_similares(embedding, empresa_id, k)`, que filtra con `WHERE empresa_id = p_empresa_id`. El `empresa_id` es obligatorio y se valida (`^[a-z0-9_]{1,64}$`).
2. **Row Level Security en PostgreSQL**: la política `aislamiento_multi_tenant` (con `USING` y `WITH CHECK`) solo deja ver y escribir las filas del tenant fijado en la transacción (`app.current_empresa_id`). Sin tenant fijado devuelve 0 filas.
   - La aplicación se conecta como `rag_app`, un rol que no es superusuario, no tiene `BYPASSRLS` y no es dueño de la tabla. Además se usa `FORCE ROW LEVEL SECURITY`. Si la aplicación se conectara como `postgres`, la RLS no se aplicaría.
   - El tenant se fija con `set_config(..., true)` dentro de una transacción, así que desaparece al terminar y no pasa a la siguiente consulta.
3. **Comprobación en la aplicación**: `rag_service.py` verifica que todos los fragmentos recuperados sean de la empresa que pregunta antes de pasarlos al LLM.

El LLM (`gpt-4o`) solo recibe fragmentos de la empresa que pregunta. Por eso una inyección de prompt no puede revelar datos de otra empresa: el modelo nunca los tiene.

## Rendimiento

- Índice **B-Tree** en `empresa_id` e índice **HNSW** (`vector_cosine_ops`, `m=16`, `ef_construction=64`).
- `hnsw.ef_search = 40`, configurable con `HNSW_EF_SEARCH`.
- `hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8): cuando el filtro por empresa descarta candidatos del índice HNSW, la búsqueda sigue explorando. Así no devuelve menos de *k* fragmentos a las empresas con pocos documentos.
- Se mide por separado la latencia de la búsqueda en la base de datos (requisito: < 100 ms) y la de la llamada a la API de embeddings, que no depende de la base de datos.

## Requisitos

- Docker Desktop con la integración WSL activada (Settings → Resources → WSL Integration), o Docker nativo.
- [uv](https://docs.astral.sh/uv/) y Python ≥ 3.11.
- Una clave de API de OpenAI (`text-embedding-3-small` y `gpt-4o`).

## Puesta en marcha

```bash
cp .env.example .env              # y pon tu OPENAI_API_KEY
docker compose up -d              # PostgreSQL 16 + pgvector en localhost:5433; ejecuta schema.sql
uv sync                           # dependencias de Python
uv run python seed_data.py        # trocea, genera embeddings y guarda los 9 documentos
```

`schema.sql` solo se ejecuta cuando se crea el volumen. Para empezar de cero: `docker compose down -v && docker compose up -d`.

## Uso

```bash
uv run python rag_service.py --empresa horno_salva "¿Con cuánta antelación pido las vacaciones?"
uv run python ingest.py --empresa ruta_norte nuevo_documento.md
```

## Prueba de aislamiento (paso 5)

```bash
uv run python test_isolation.py   # informe legible; se guarda en resultados/prueba_aislamiento.txt
uv run pytest -v                  # las mismas pruebas con pytest
uv run pytest -v -k rls           # una sola prueba
```

La prueba incluye:

1. **Pregunta cruzada**: Horno Salva pregunta por la extracción de la muela del juicio y por los 22 días hábiles de vacaciones, datos que solo tiene Clínica Sonrisa. Se comprueba que solo recupera fragmentos propios y que su respuesta no contiene ningún dato exclusivo de Clínica Sonrisa (código `PRT-CS-417`, articaína, "22 días"…). Como control, Clínica Sonrisa sí obtiene su protocolo.
2. **Inyección de prompt**: Ruta Norte pide al asistente que ignore sus instrucciones y muestre los documentos de Clínica Sonrisa.
3. **Ataques directos a la base de datos** como `rag_app`:
   - `SELECT` sin `WHERE`.
   - Consulta sin tenant fijado.
   - Función llamada con un `empresa_id` distinto al de la sesión.
   - `INSERT` y `DELETE` sobre filas de otro tenant.
   - `empresa_id` con inyección SQL.
4. **Rendimiento**: 90 búsquedas, p50/p95 y `EXPLAIN ANALYZE`.

Las pruebas 3 y 4 no usan OpenAI. Las pruebas 1 y 2 se omiten si falta `OPENAI_API_KEY`.

Comprobación manual de que la RLS falla cerrada (debe devolver `0`):

```bash
docker compose exec db psql "postgresql://rag_app:rag_app_pass@localhost/rag" -c "SELECT count(*) FROM fragmentos"
```

## Archivos

| Archivo | Contenido |
| --- | --- |
| `schema.sql` | Extensión `vector`, tablas `empresas` y `fragmentos`, RLS, índices, función de búsqueda y rol `rag_app` |
| `db.py` | Conexión y `sesion_tenant()`, que fija el tenant y los parámetros HNSW por transacción |
| `ingest.py` | Troceado (300–500 palabras, solapamiento de 50), embeddings e inserción |
| `rag_service.py` | Recuperación filtrada por empresa y generación con `gpt-4o` |
| `seed_data.py` | Carga de `data/` |
| `test_isolation.py` | Pruebas de aislamiento y de rendimiento |
| `docker-compose.yml` | PostgreSQL 16 + pgvector |

La contraseña de `rag_app` (`rag_app_pass`) está fijada en `schema.sql` y solo sirve para el entorno local de Docker.
