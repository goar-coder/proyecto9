"""Ingesta: troceado, embeddings y guardado con empresa_id obligatorio.

Uso por línea de comandos:
    python ingest.py --empresa horno_salva ruta/al/documento.md [...]
"""

import argparse
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from openai import OpenAI
from psycopg.types.json import Jsonb

from db import conectar, sesion_tenant, validar_empresa_id

MODELO_EMBEDDING = "text-embedding-3-small"  # 1536 dimensiones
DIMENSIONES = 1536

TAM_CHUNK = 400       # palabras objetivo por fragmento (rango 300-500)
MAX_CHUNK = 500
SOLAPAMIENTO = 50     # palabras compartidas entre fragmentos consecutivos


@lru_cache(maxsize=1)
def cliente_openai() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Falta OPENAI_API_KEY (añádela al archivo .env).")
    return OpenAI()


def generar_embeddings(textos: list[str]) -> list[np.ndarray]:
    """Embeddings en lote (una sola llamada a la API)."""
    respuesta = cliente_openai().embeddings.create(model=MODELO_EMBEDDING, input=textos)
    return [np.array(d.embedding, dtype=np.float32) for d in respuesta.data]


def generar_embedding(texto: str) -> np.ndarray:
    return generar_embeddings([texto])[0]


def trocear(texto: str, tam: int = TAM_CHUNK, maximo: int = MAX_CHUNK,
            solapamiento: int = SOLAPAMIENTO) -> list[str]:
    """Divide el texto en fragmentos de ~`tam` palabras con `solapamiento`.

    Un texto de hasta `maximo` palabras queda en un solo fragmento. Si es más
    largo, se reparte en el mínimo número de fragmentos de tamaño equilibrado
    (así no queda un último fragmento diminuto), y cada uno comparte
    `solapamiento` palabras con el siguiente.
    """
    palabras = texto.split()
    total = len(palabras)
    if total == 0:
        return []
    if total <= maximo:
        return [" ".join(palabras)]

    n = math.ceil((total - solapamiento) / (tam - solapamiento))
    paso = math.ceil((total - solapamiento) / n)
    fragmentos = []
    for i in range(n):
        inicio = i * paso
        fin = min(inicio + paso + solapamiento, total)
        fragmentos.append(" ".join(palabras[inicio:fin]))
    return fragmentos


def ingestar_documento(conn, empresa_id: str, nombre_documento: str, texto: str,
                       metadata: dict | None = None) -> int:
    """Trocea, genera embeddings y guarda un documento de una empresa.

    Es idempotente: borra antes los fragmentos previos de ese documento.
    Devuelve el número de fragmentos insertados.
    """
    validar_empresa_id(empresa_id)
    fragmentos = trocear(texto)
    if not fragmentos:
        return 0
    embeddings = generar_embeddings(fragmentos)

    with sesion_tenant(conn, empresa_id) as cur:
        # Por la RLS, este DELETE solo puede tocar filas de `empresa_id`.
        cur.execute(
            "DELETE FROM fragmentos WHERE empresa_id = %s AND metadata->>'documento' = %s",
            (empresa_id, nombre_documento),
        )
        # El empresa_id va explícito en cada fila, y la política RLS
        # (WITH CHECK) rechazaría cualquier fila de otro tenant.
        cur.executemany(
            """
            INSERT INTO fragmentos (empresa_id, contenido, embedding, metadata)
            VALUES (%s, %s, %s, %s)
            """,
            [
                (
                    empresa_id,
                    contenido,
                    embedding,
                    Jsonb({**(metadata or {}), "documento": nombre_documento,
                           "chunk": i, "total_chunks": len(fragmentos)}),
                )
                for i, (contenido, embedding) in enumerate(zip(fragmentos, embeddings))
            ],
        )
    return len(fragmentos)


def ingestar_fragmento(conn, empresa_id: str, contenido: str, metadata: dict | None = None) -> None:
    """Guarda un único fragmento ya troceado (API de la especificación §5.2)."""
    validar_empresa_id(empresa_id)
    embedding = generar_embedding(contenido)
    with sesion_tenant(conn, empresa_id) as cur:
        cur.execute(
            "INSERT INTO fragmentos (empresa_id, contenido, embedding, metadata) VALUES (%s, %s, %s, %s)",
            (empresa_id, contenido, embedding, Jsonb(metadata or {})),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta documentos de una empresa.")
    parser.add_argument("--empresa", required=True, help="empresa_id (p. ej. horno_salva)")
    parser.add_argument("archivos", nargs="+", type=Path)
    args = parser.parse_args()

    with conectar() as conn:
        for ruta in args.archivos:
            n = ingestar_documento(conn, args.empresa, ruta.stem, ruta.read_text(encoding="utf-8"))
            print(f"{args.empresa}: {ruta.name} -> {n} fragmentos")


if __name__ == "__main__":
    main()
