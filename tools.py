import json
import os
import sqlite3
import threading
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "catalogo.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RAG_MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.50"))

_INIT_LOCK = threading.RLock()
_EMBEDDINGS_CACHE: HuggingFaceEmbeddings | None = None
_VECTORSTORES_CACHE: dict[str, Chroma] = {}


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _EMBEDDINGS_CACHE
    with _INIT_LOCK:
        if _EMBEDDINGS_CACHE is None:
            _EMBEDDINGS_CACHE = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return _EMBEDDINGS_CACHE


def _verificar_inicializacion() -> None:
    if not DB_PATH.exists() or not CHROMA_DIR.exists():
        raise RuntimeError(
            "Faltan los datos locales en 'data/'. Ejecuta primero: python init_db.py"
        )


def _get_vectorstore(collection_name: str) -> Chroma:
    _verificar_inicializacion()
    with _INIT_LOCK:
        if collection_name not in _VECTORSTORES_CACHE:
            _VECTORSTORES_CACHE[collection_name] = Chroma(
                collection_name=collection_name,
                embedding_function=_get_embeddings(),
                persist_directory=str(CHROMA_DIR),
                collection_metadata={"hnsw:space": "cosine"},
            )
        return _VECTORSTORES_CACHE[collection_name]


def recuperar_guias(consulta: str, k: int = 3, umbral: float | None = None) -> tuple[list[dict], float]:
    umbral_uso = RAG_MIN_SIMILARITY if umbral is None else umbral
    vs = _get_vectorstore("guias_estilo")
    pares = vs.similarity_search_with_score(consulta, k=k)
    if not pares:
        return [], 0.0

    resultados = []
    scores = []
    for doc, dist in pares:
        sim = round(1.0 - float(dist), 4)
        scores.append(sim)
        if sim >= umbral_uso:
            resultados.append(
                {
                    "guia_id": doc.metadata.get("guia_id", ""),
                    "titulo": doc.metadata.get("titulo", ""),
                    "similitud": sim,
                    "texto": doc.page_content,
                }
            )
    return resultados, (max(scores) if scores else 0.0)


def recuperar_fichas_productos(consulta: str, tipo_prenda: str = "", k: int = 8) -> list[dict]:
    vs = _get_vectorstore("fichas_productos")
    filtro = {"tipo": tipo_prenda.lower().strip()} if tipo_prenda else None
    pares = vs.similarity_search_with_score(consulta, k=k, filter=filtro)
    salida = []
    for doc, dist in pares:
        sim = round(1.0 - float(dist), 4)
        meta = dict(doc.metadata)
        meta["similitud_semantica"] = sim
        meta["ficha"] = doc.page_content
        salida.append(meta)
    return salida


def consultar_sqlite(
    tipo_prenda: str = "",
    talle: str = "",
    presupuesto_maximo: float = 0.0,
    id_producto: str = "",
) -> list[dict]:
    _verificar_inicializacion()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    condiciones = []
    params = []
    if id_producto:
        condiciones.append("id_producto = ?")
        params.append(id_producto.upper().strip())
    if tipo_prenda:
        condiciones.append("tipo = ?")
        params.append(tipo_prenda.lower().strip())
    if talle:
        condiciones.append("talle = ?")
        params.append(talle.upper().strip())

    where_sql = ("WHERE " + " AND ".join(condiciones)) if condiciones else ""
    cursor.execute(f"SELECT * FROM inventario {where_sql} ORDER BY precio ASC", params)
    filas = [dict(r) for r in cursor.fetchall()]
    conn.close()

    for f in filas:
        en_stock = int(f["stock"]) > 0
        en_presupuesto = (presupuesto_maximo <= 0) or (float(f["precio"]) <= float(presupuesto_maximo))
        f["viable"] = bool(en_stock and en_presupuesto)
        if not en_stock:
            f["estado"] = "agotado"
        elif not en_presupuesto:
            f["estado"] = "excede_presupuesto"
        else:
            f["estado"] = "viable"
    return filas


@tool
def buscar_estilo(query: str) -> str:
    """Recupera guias de estilo pertinentes para un evento y devuelve sus codigos [GUIA-XX]."""
    guias, max_sim = recuperar_guias(query, k=3)
    if not guias:
        return f"SIN_EVIDENCIA_SUFICIENTE (max_similitud={max_sim:.3f})"
    return "\n".join(
        f"[{g['guia_id']}] {g['titulo']} (sim={g['similitud']}): {g['texto']}" for g in guias
    )


@tool
def buscar_fichas_productos(query: str, tipo_prenda: str = "") -> str:
    """Busca fichas de productos del catalogo en la base vectorial segun ocasion, color o tela."""
    fichas = recuperar_fichas_productos(query, tipo_prenda=tipo_prenda, k=10)
    if not fichas:
        return "SIN_PRODUCTOS_CANDIDATOS"
    return json.dumps(fichas, ensure_ascii=False)


@tool
def consultar_inventario(
    id_producto: str = "",
    tipo_prenda: str = "",
    talle: str = "",
    presupuesto_maximo: float = 0.0,
) -> str:
    """Consulta stock, talle y precio en la base SQLite por id_producto o por tipo_prenda."""
    filas = consultar_sqlite(
        tipo_prenda=tipo_prenda,
        talle=talle,
        presupuesto_maximo=presupuesto_maximo,
        id_producto=id_producto,
    )
    if not filas:
        return "SIN_REGISTROS_EN_INVENTARIO"
    return json.dumps(filas, ensure_ascii=False)


tools = [buscar_estilo, buscar_fichas_productos, consultar_inventario]
