"""Carga inicial de los documentos de las tres empresas de prueba.

Lee data/<empresa_id>/*.md y los ingesta bajo su empresa. Es idempotente:
volver a ejecutarlo reemplaza los fragmentos de cada documento.
"""

from pathlib import Path

from db import conectar
from ingest import ingestar_documento

DIRECTORIO_DATOS = Path(__file__).parent / "data"


def main() -> None:
    with conectar() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM empresas ORDER BY id")
            empresas_validas = {fila[0] for fila in cur.fetchall()}

        for carpeta in sorted(p for p in DIRECTORIO_DATOS.iterdir() if p.is_dir()):
            empresa_id = carpeta.name
            if empresa_id not in empresas_validas:
                raise SystemExit(f"La carpeta '{empresa_id}' no corresponde a ninguna empresa registrada.")
            total = 0
            for ruta in sorted(carpeta.glob("*.md")):
                texto = ruta.read_text(encoding="utf-8")
                n = ingestar_documento(conn, empresa_id, ruta.stem, texto)
                total += n
                print(f"  {empresa_id:<16} {ruta.name:<32} {len(texto.split()):>4} palabras -> {n} fragmentos")
            print(f"{empresa_id}: {total} fragmentos guardados\n")


if __name__ == "__main__":
    main()
