-- =====================================================================
-- Esquema del asistente RAG multitenant (PostgreSQL >= 15 + pgvector)
-- Se ejecuta como superusuario (postgres) al crear la base de datos.
-- La aplicación NUNCA usa este usuario: se conecta como `rag_app`.
-- =====================================================================

-- 1. Extensión pgvector ------------------------------------------------
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Catálogo de empresas (tenants) ------------------------------------
CREATE TABLE IF NOT EXISTS empresas (
    id     VARCHAR(64) PRIMARY KEY CHECK (id ~ '^[a-z0-9_]{1,64}$'),
    nombre TEXT NOT NULL
);

INSERT INTO empresas (id, nombre) VALUES
    ('horno_salva',     'Horno Salva'),
    ('clinica_sonrisa', 'Clínica Sonrisa'),
    ('ruta_norte',      'Ruta Norte')
ON CONFLICT (id) DO NOTHING;

-- 3. Tabla de fragmentos: texto + embedding + empresa propietaria ------
CREATE TABLE IF NOT EXISTS fragmentos (
    id         BIGSERIAL PRIMARY KEY,
    empresa_id VARCHAR(64) NOT NULL REFERENCES empresas (id),
    contenido  TEXT NOT NULL,
    embedding  vector(1536) NOT NULL,
    metadata   JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- 4. Row Level Security ------------------------------------------------
-- ENABLE activa la RLS; FORCE la aplica también al dueño de la tabla.
-- (Los superusuarios y roles BYPASSRLS siempre la saltan: por eso la
--  aplicación usa un rol sin esos privilegios, ver punto 7.)
ALTER TABLE fragmentos ENABLE ROW LEVEL SECURITY;
ALTER TABLE fragmentos FORCE ROW LEVEL SECURITY;

-- El tenant activo se fija por transacción con
--   SELECT set_config('app.current_empresa_id', '<empresa>', true);
-- Si no está fijado, current_setting(..., true) devuelve NULL o '' y la
-- comparación nunca es cierta: la política "falla cerrada" (0 filas).
-- USING filtra lecturas/borrados; WITH CHECK impide escribir filas de
-- otro tenant.
DROP POLICY IF EXISTS aislamiento_multi_tenant ON fragmentos;
CREATE POLICY aislamiento_multi_tenant ON fragmentos
    FOR ALL
    USING      (empresa_id = NULLIF(current_setting('app.current_empresa_id', true), ''))
    WITH CHECK (empresa_id = NULLIF(current_setting('app.current_empresa_id', true), ''));

-- 5. Índices ------------------------------------------------------------
-- B-Tree para el filtrado relacional por tenant.
CREATE INDEX IF NOT EXISTS idx_fragmentos_empresa_id
    ON fragmentos (empresa_id);

-- HNSW para búsqueda aproximada por distancia coseno.
CREATE INDEX IF NOT EXISTS idx_fragmentos_embedding_hnsw
    ON fragmentos USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 6. Función de búsqueda filtrada por tenant ----------------------------
-- SECURITY INVOKER (por defecto): se ejecuta con los permisos de quien la
-- llama, así que la RLS sigue aplicándose dentro de la función. El filtro
-- explícito por p_empresa_id es la primera barrera; la RLS, la segunda.
CREATE OR REPLACE FUNCTION buscar_fragmentos_similares(
    query_embedding vector(1536),
    p_empresa_id    VARCHAR(64),
    match_count     INT DEFAULT 3
)
RETURNS TABLE (
    id         BIGINT,
    empresa_id VARCHAR(64),
    contenido  TEXT,
    metadata   JSONB,
    similitud  FLOAT
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
    SELECT
        f.id,
        f.empresa_id,
        f.contenido,
        f.metadata,
        1 - (f.embedding <=> query_embedding) AS similitud
    FROM fragmentos f
    WHERE f.empresa_id = p_empresa_id            -- filtro obligatorio por tenant
    ORDER BY f.embedding <=> query_embedding ASC
    LIMIT match_count;
$$;

-- 7. Rol de la aplicación -------------------------------------------------
-- Sin SUPERUSER ni BYPASSRLS y sin ser dueño de las tablas: la RLS le
-- aplica siempre. Contraseña solo para el entorno local de Docker.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
        CREATE ROLE rag_app LOGIN PASSWORD 'rag_app_pass' NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO rag_app;
GRANT SELECT ON empresas TO rag_app;
GRANT SELECT, INSERT, DELETE ON fragmentos TO rag_app;
GRANT USAGE ON SEQUENCE fragmentos_id_seq TO rag_app;
GRANT EXECUTE ON FUNCTION buscar_fragmentos_similares(vector, VARCHAR, INT) TO rag_app;
