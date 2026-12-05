# Entrega — Proyecto 9: asistente RAG multitenant con PostgreSQL + pgvector

| Entregable pedido | Dónde está |
| --- | --- |
| El código | [`1_codigo/`](1_codigo/) — proyecto completo y ejecutable (instrucciones en [`1_codigo/README.md`](1_codigo/README.md)) |
| El SQL de la tabla | [`2_sql/schema.sql`](2_sql/schema.sql) |
| Captura de la prueba del paso 5 | [`3_captura_paso5/`](3_captura_paso5/) |

## 1. Código

| Archivo | Paso del enunciado |
| --- | --- |
| `docker-compose.yml`, `schema.sql` | 1. Base de datos PostgreSQL 16 con la extensión pgvector |
| `schema.sql` | 2. Tabla `fragmentos` (texto, embedding y empresa) |
| `data/`, `ingest.py`, `seed_data.py` | 3. Tres empresas inventadas (Horno Salva, Clínica Sonrisa, Ruta Norte), cada una con su política de vacaciones y otros 2 documentos; troceado (300-500 palabras, 50 de solapamiento), embeddings (`text-embedding-3-small`) y guardado |
| `rag_service.py`, `db.py` | 4. Búsqueda que recibe una empresa y una pregunta, recupera solo los fragmentos de esa empresa y se los pasa a `gpt-4o` |
| `test_isolation.py`, `conftest.py` | 5. Prueba de aislamiento |

## 2. SQL de la tabla

`schema.sql` contiene la tabla `fragmentos` y todo lo necesario para el aislamiento y el rendimiento:

- **Tabla** `fragmentos (id, empresa_id, contenido, embedding vector(1536), metadata, created_at)`, con clave foránea a `empresas`.
- **Row Level Security** con `FORCE` y una política (`USING` + `WITH CHECK`) que solo deja leer y escribir las filas de la empresa fijada en la transacción. Sin empresa fijada devuelve 0 filas.
- **Rol `rag_app`** para la aplicación, sin superusuario ni `BYPASSRLS`, para que la RLS se aplique siempre.
- **Índices** B-Tree en `empresa_id` y HNSW (`vector_cosine_ops`) en `embedding`.
- **Función** `buscar_fragmentos_similares(embedding, empresa_id, k)`, con filtro obligatorio por empresa.

## 3. Prueba del paso 5

- [`captura_paso5_prueba_cruzada.png`](3_captura_paso5/captura_paso5_prueba_cruzada.png): la prueba que pide el enunciado. Horno Salva (empresa A) pregunta por el protocolo de extracción de la muela del juicio y los días de vacaciones de Clínica Sonrisa (empresa B):
  - Los 3 fragmentos recuperados para Horno Salva son de `horno_salva`.
  - El asistente responde que no dispone de información sobre el protocolo y da solo los datos de vacaciones de Horno Salva (30 días naturales), sin nada de Clínica Sonrisa.
  - Como control, la misma pregunta hecha por Clínica Sonrisa sí devuelve su protocolo (`PRT-CS-417`) y sus 22 días hábiles.
- [`captura_paso5_informe_completo.png`](3_captura_paso5/captura_paso5_informe_completo.png): informe completo con tres pruebas adicionales:
  - Inyección de prompt.
  - Ataques directos a la base de datos (consulta sin `WHERE`, sin empresa fijada, suplantación de empresa, `INSERT`/`DELETE` sobre otra empresa e inyección SQL).
  - Rendimiento: 90 búsquedas con p95 = 1,23 ms, frente al requisito de menos de 100 ms.
- [`prueba_aislamiento.txt`](3_captura_paso5/prueba_aislamiento.txt): la misma salida en texto.

Las capturas reproducen la salida real de `uv run python test_isolation.py` del 5 de diciembre de 2026 (resultado: 4/4 pruebas OK, cero fugas).

## Cómo reproducirlo

```bash
cd 1_codigo
cp .env.example .env              # añadir OPENAI_API_KEY
docker compose up -d
uv sync
uv run python seed_data.py
uv run python test_isolation.py
```
