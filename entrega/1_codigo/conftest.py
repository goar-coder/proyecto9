import psycopg
import pytest

from db import DATABASE_URL, conectar, sesion_tenant

EMPRESAS = ["horno_salva", "clinica_sonrisa", "ruta_norte"]


@pytest.fixture(scope="session")
def conn():
    """Conexión como rag_app; exige que la BD esté levantada y con datos."""
    try:
        c = conectar()
    except psycopg.OperationalError as e:
        pytest.fail(f"No se puede conectar a {DATABASE_URL}. ¿Está levantado `docker compose up -d`?\n{e}")
    for empresa in EMPRESAS:
        with sesion_tenant(c, empresa) as cur:
            cur.execute("SELECT count(*) FROM fragmentos")
            if cur.fetchone()[0] == 0:
                pytest.fail(f"No hay fragmentos de '{empresa}'. Ejecuta antes: uv run python seed_data.py")
    yield c
    c.close()
