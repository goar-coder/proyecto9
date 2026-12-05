"""Conexión a PostgreSQL y sesión acotada a un tenant.

Toda operación sobre `fragmentos` debe hacerse dentro de `sesion_tenant()`:
abre una transacción, fija `app.current_empresa_id` (lo que lee la política
RLS) y los parámetros de búsqueda HNSW, todos con alcance de transacción.
Al salir del bloque la transacción termina y la variable desaparece, de modo
que un tenant nunca "hereda" la sesión de otro en una conexión reutilizada.
"""

import os
import re
from contextlib import contextmanager
from typing import Iterator

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://rag_app:rag_app_pass@localhost:5433/rag"
)
HNSW_EF_SEARCH = int(os.environ.get("HNSW_EF_SEARCH", "40"))

_PATRON_EMPRESA_ID = re.compile(r"^[a-z0-9_]{1,64}$")


def validar_empresa_id(empresa_id: str) -> str:
    """Rechaza ids vacíos o con caracteres fuera de [a-z0-9_]."""
    if not isinstance(empresa_id, str) or not _PATRON_EMPRESA_ID.fullmatch(empresa_id):
        raise ValueError(
            f"empresa_id inválido: {empresa_id!r}. Es obligatorio y solo admite [a-z0-9_]."
        )
    return empresa_id


def conectar() -> psycopg.Connection:
    """Conexión como rol de aplicación (rag_app), sujeto a RLS.

    autocommit=True: así cada `sesion_tenant()` es una transacción real y
    no un savepoint dentro de otra transacción abierta, lo que haría que la
    variable de tenant sobreviviera al bloque.
    """
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    register_vector(conn)
    return conn


@contextmanager
def sesion_tenant(conn: psycopg.Connection, empresa_id: str) -> Iterator[psycopg.Cursor]:
    """Transacción con el tenant fijado para la RLS. Devuelve un cursor."""
    validar_empresa_id(empresa_id)
    with conn.transaction():
        with conn.cursor() as cur:
            # set_config(..., true) equivale a SET LOCAL pero admite
            # parámetros. Un solo viaje a la BD para los tres ajustes.
            # hnsw.iterative_scan (pgvector >= 0.8): si el filtro por empresa
            # descarta candidatos del índice HNSW, sigue explorando hasta
            # completar el LIMIT en lugar de devolver menos filas.
            cur.execute(
                """
                SELECT set_config('app.current_empresa_id', %s, true),
                       set_config('hnsw.ef_search', %s, true),
                       set_config('hnsw.iterative_scan', 'strict_order', true)
                """,
                (empresa_id, str(HNSW_EF_SEARCH)),
            )
            yield cur
