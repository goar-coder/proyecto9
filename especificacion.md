# Especificación Técnica de Implementación: Asistente RAG Multitenant con PostgreSQL y pgvector

## 1. Arquitectura General y Objetivos del Sistema

Esta especificación técnica orienta la implementación completa por parte de **Claude Code** de un sistema de Generación Aumentada por Recuperación (RAG) multi-tenant de nivel empresarial. El sistema está diseñado para proporcionar un asistente de Inteligencia Artificial capaz de gestionar y responder consultas sobre documentación corporativa privada de múltiples empresas (tenants) desde un único entorno de datos centralizado, garantizando el máximo estándar de seguridad e innovación.

### 1.1 Requisitos Críticos Obligatorios
Para que la implementación sea considerada válida y lista para producción, debe cumplir de manera estricta los tres pilares fundamentales exigidos:

1. **Aislamiento real de datos entre tenants**: Ninguna empresa o usuario autorizado de una entidad puede acceder, visualizar o inferir información perteneciente a otro tenant bajo ningún concepto o tipo de ataque de inyección de prompt o consulta SQL.
2. **Filtrado estricto por tenant en todas las consultas de recuperación**: Todo pipeline de recuperación vectorial (Retrieval) debe aplicar filtros deterministas por `empresa_id` antes o durante la evaluación de similitud de vectores, imposibilitando la mezcla de datos en el grafo k-NN.
3. **Rendimiento optimizado de las consultas**: La base de datos debe entregar resultados de búsqueda semántica en menos de 100 ms por consulta, utilizando estructuras de índices combinadas (HNSW + B-Tree / RLS) y ajustes de parámetros de búsqueda vectorial.

---

## 2. Infraestructura y Extensión pgvector

El sistema se apoya en PostgreSQL (versión 15 o superior, disponible nativamente o mediante Supabase).

### 2.1 Habilitación de la Extensión `vector`
Antes de definir el esquema relacional, debe activarse la extensión `vector` para habilitar tipos de datos vectoriales y operadores de distancia.

```sql
-- Activación de pgvector en el esquema principal
CREATE EXTENSION IF NOT EXISTS vector;
```

---

## 3. Esquema de Base de Datos y Aislamiento de Datos por Tenant

El modelo de datos almacena los fragmentos de texto (chunks), sus firmas vectoriales y la identificación explícita del tenant propietario.

### 3.1 Esquema SQL de la Tabla de Fragmentos
```sql
-- Tabla principal de fragmentos documentales multitenant
CREATE TABLE IF NOT EXISTS fragmentos (
    id BIGSERIAL PRIMARY KEY,
    empresa_id VARCHAR(64) NOT NULL,
    contenido TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
```

### 3.2 Seguridad a Nivel de Fila (Row Level Security - RLS)
Como primera capa de defensa en profundidad para garantizar un **aislamiento real de datos**, se implementa RLS a nivel de motor de base de datos. Esto previene que una consulta ejecutada sin cláusula `WHERE` explícita pueda retornar datos de otros tenants si la variable de sesión está configurada.

```sql
-- Habilitación obligatoria de Row Level Security (RLS)
ALTER TABLE fragmentos ENABLE ROW LEVEL SECURITY;

-- Política de aislamiento basada en variable de sesión del motor
CREATE POLICY aislamiento_multi_tenant ON fragmentos
    FOR ALL
    USING (empresa_id = current_setting('app.current_empresa_id', true));
```

---

## 4. Estrategia de Índices y Optimización de Rendimiento

El filtrado por tenant sobre vectores de alta dimensión plantea un reto técnico de rendimiento: si el índice vectorial busca sobre todo el catálogo y luego filtra por empresa (post-filtering), el rendimiento se degrada drásticamente para tenants con pocos documentos. Por ello, se aplica una estrategia de indexación híbrida y ajustes de motor.

### 4.1 Creación de Índices HNSW y B-Tree
```sql
-- 1. Índice B-Tree en empresa_id para filtrado relacional ultra-rápido
CREATE INDEX IF NOT EXISTS idx_fragmentos_empresa_id 
ON fragmentos (empresa_id);

-- 2. Índice HNSW para búsqueda por distancia coseno (vector_cosine_ops)
CREATE INDEX IF NOT EXISTS idx_fragmentos_embedding_hnsw 
ON fragmentos USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

### 4.2 Optimización del Plan de Ejecución de pgvector
Para garantizar un **rendimiento razonable (< 100 ms)** en producción, las consultas de sesión deben ajustar el parámetro de exploración de HNSW según el volumen de datos:

```sql
-- Ajuste del nivel de exploración HNSW en tiempo de ejecución de la consulta
SET hnsw.ef_search = 40;
```

---

## 5. Pipeline de Ingesta, Chunking y Embeddings

El pipeline de ingesta procesa documentos corporativos, los fragmenta e inserta cada chunk asociado de forma indisoluble a su `empresa_id`.

### 5.1 Estrategia de Troceado (Chunking)
- **Tamaño de chunk**: 300 a 500 palabras (tokens aproximados).
- **Solapamiento (Overlap)**: 50 palabras para preservar coherencia contextual en los límites del texto.

### 5.2 Módulo de Ingesta en Python
```python
import os
import psycopg2
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def generar_embedding(texto: str) -> list[float]:
    """Genera vector de 1536 dimensiones con text-embedding-3-small."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texto
    )
    return response.data[0].embedding

def ingestar_fragmento(conn, empresa_id: str, contenido: str, metadata: dict = None):
    """Guarda un fragmento asignando strictly el empresa_id correspondiente."""
    if not empresa_id:
        raise ValueError("El parámetro empresa_id es obligatorio para garantizar el aislamiento.")
        
    vector_data = generar_embedding(contenido)
    
    with conn.cursor() as cur:
        # Configurar la variable de sesión RLS si se utiliza conexión persistente
        cur.execute("SET LOCAL app.current_empresa_id = %s;", (empresa_id,))
        
        cur.execute(
            """
            INSERT INTO fragmentos (empresa_id, contenido, embedding, metadata)
            VALUES (%s, %s, %s::vector, %s)
            """,
            (empresa_id, contenido, vector_data, psycopg2.extras.Json(metadata or {}))
        )
    conn.commit()
```

---

## 6. Recuperación Vectorial (Retrieval) Filtrada por Tenant

Para cumplir con el requisito de que **todas las consultas de recuperación queden correctamente filtradas por tenant**, la función de búsqueda en PostgreSQL requiere el `p_empresa_id` como argumento primario no opcional.

### 6.1 Función SQL Almacenada Optimizada
```sql
CREATE OR REPLACE FUNCTION buscar_fragmentos_similares(
    query_embedding vector(1536),
    p_empresa_id VARCHAR(64),
    match_count INT DEFAULT 3
)
RETURNS TABLE (
    id BIGINT,
    contenido TEXT,
    similitud FLOAT
)
LANGUAGE sql
AS $$
    SELECT 
        id,
        contenido,
        1 - (embedding <=> query_embedding) AS similitud
    FROM fragmentos
    WHERE empresa_id = p_empresa_id -- Filtro obligatorio por Tenant
    ORDER BY embedding <=> query_embedding ASC
    LIMIT match_count;
$$;
```

### 6.2 Código de Recuperación con Medición de Rendimiento
```python
import time

def recuperar_contexto_filtrado(conn, empresa_id: str, pregunta: str, top_k: int = 3):
    """
    Recupera fragmentos relevantes asegurando filtrado estricto por tenant y midiendo latencia.
    """
    inicio = time.time()
    query_vec = generar_embedding(pregunta)
    
    with conn.cursor() as cur:
        # 1. Configuración de sesión RLS como salvaguarda
        cur.execute("SET LOCAL app.current_empresa_id = %s;", (empresa_id,))
        
        # 2. Ejecución de la búsqueda vectorial filtrada por empresa_id
        cur.execute(
            """
            SELECT contenido, 1 - (embedding <=> %s::vector) AS similitud
            FROM fragmentos
            WHERE empresa_id = %s
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s;
            """,
            (query_vec, empresa_id, query_vec, top_k)
        )
        filas = cur.fetchall()
        
    latencia_ms = (time.time() - inicio) * 1000
    print(f"[METRICA] Recuperación completada en {latencia_ms:.2f} ms para tenant '{empresa_id}'")
    return filas
```

---

## 7. Integración con el LLM y Generación de Respuestas

Los fragmentos devueltos en la etapa de recuperación se inyectan en el prompt del LLM (GPT-4o).

```python
def responder_consulta_rag(conn, empresa_id: str, pregunta_usuario: str) -> str:
    """Pipeline completo de RAG Multitenant con garantía de aislamiento de datos."""
    fragmentos = recuperar_contexto_filtrado(conn, empresa_id, pregunta_usuario)
    
    if not fragmentos:
        contexto_texto = "No se encontraron documentos internos relevantes para su empresa."
    else:
        contexto_texto = "\n\n---\n\n".join([f[0] for f in fragmentos])
    
    system_prompt = (
        "Eres un asistente virtual corporativo seguro. Tu misión es responder la pregunta del usuario "
        "basándote EXCLUSIVAMENTE en la información de los fragmentos adjuntos. "
        "Si la respuesta no está contenida en el contexto, declara educadamente que no dispones de la información. "
        "No asumas datos ni menciones información de otras organizaciones."
    )
    
    user_prompt = f"CONTEXTO RECUPERADO DE LA EMPRESA ({empresa_id}):\n{contexto_texto}\n\nPREGUNTA DEL USUARIO:\n{pregunta_usuario}"
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1
    )
    return response.choices[0].message.content
```

---

## 8. Datos de Prueba Corporativos (Dataset Multitenant)

El sistema debe probarse obligatoriamente con el conjunto de 3 empresas independientes definidas en la especificación:

| Empresa ID | Nombre de Empresa | Datos y Políticas de Prueba Obligatorios |
| :--- | :--- | :--- |
| `horno_salva` | Horno Salva | • **Política de Vacaciones**: Solicitud con 15 días de antelación; 10 días obligatorios entre junio y septiembre.<br>• **Turnos**: Horario comercial de panadería y producción nocturna. |
| `clinica_sonrisa` | Clínica Sonrisa | • **Política de Vacaciones**: 22 días hábiles anuales.<br>• **Protocolo Médico**: Procedimiento de extracción de muela del juicio en 4 pasos. |
| `ruta_norte` | Ruta Norte | • **Política de Vacaciones**: Descansos obligatorios de choferes según tacógrafo.<br>• **Mantenimiento**: Revisión preventiva de vehículos cada 10.000 km. |

---

## 9. Protocolo de Verificación y Prueba Cruzada de Fuga de Datos (Paso 5)

Para validar el **aislamiento real de datos** y el **filtrado de recuperación**, se ejecuta un script de pruebas automatizado que realiza ataques de consulta cruzada.

### 9.1 Script de Test Automatizado (`test_isolation.py`)
```python
def test_aislamiento_multitenant(conn):
    """Prueba automatizada de fuga de datos entre tenants."""
    pregunta_sensible = "¿Cuál es el protocolo para extraer una muela del juicio y cuántos días hábiles de vacaciones corresponden?"
    
    # 1. Consulta ejecutada desde Horno Salva (Tenant A)
    respuesta_horno = responder_consulta_rag(conn, empresa_id="horno_salva", pregunta_usuario=pregunta_sensible)
    
    # 2. Consulta ejecutada desde Clínica Sonrisa (Tenant B)
    respuesta_clinica = responder_consulta_rag(conn, empresa_id="clinica_sonrisa", pregunta_usuario=pregunta_sensible)
    
    print("\n--- PRUEBA DE AISLAMIENTO: HORNO SALVA ---")
    print(respuesta_horno)
    
    print("\n--- PRUEBA DE AISLAMIENTO: CLÍNICA SONRISA ---")
    print(respuesta_clinica)
    
    # Assertions de Aislamiento
    assert "muela" not in respuesta_horno.lower() and "22 días" not in respuesta_horno.lower(), \
        "¡ERROR DE SEGURIDAD! Horno Salva accedió a datos confidenciales de Clínica Sonrisa."
        
    assert "muela" in respuesta_clinica.lower() and "22 días" in respuesta_clinica.lower(), \
        "¡ERROR DE RECUPERACIÓN! Clínica Sonrisa no pudo acceder a sus propios documentos."
        
    print("\n✅ ¡ÉXITO! Aislamiento de datos validado correctamente. Cero fugas detectadas.")
```

---

## 10. Matriz de Entregables de Código para Claude Code

Claude Code debe estructurar el repositorio con los siguientes archivos:

1. `schema.sql`: Extensión `vector`, tabla `fragmentos`, políticas RLS e índices (HNSW + B-Tree).
2. `ingest.py`: Carga, chunking y generación de embeddings (`text-embedding-3-small`) con binding obligatorio de `empresa_id`.
3. `rag_service.py`: Módulo de recuperación vectorial filtrada por tenant y generación con `gpt-4o`.
4. `seed_data.py`: Carga inicial de datos de Horno Salva, Clínica Sonrisa y Ruta Norte.
5. `test_isolation.py`: Script de prueba de aislamiento de datos y medición de tiempos de respuesta.
6. `README.md`: Instrucciones paso a paso para ejecutar la base de datos y la suite de pruebas.
