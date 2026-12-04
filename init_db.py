import json
import os
import shutil
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from modelo_ml import entrenar_y_guardar_modelo

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "catalogo.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


CATALOGO = [
    {
        "id_producto": "S-001",
        "nombre": "Saco sastrero azul marino",
        "tipo": "saco",
        "color": "azul marino",
        "material": "lana tropical",
        "temporada": "verano",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,coctel,graduacion,evento_laboral",
        "descripcion": (
            "Saco formal oscuro en lana tropical liviana color azul marino. Ideal para casamiento de noche, "
            "gala o cena formal en verano y media estacion. Combina muy bien con pantalon negro o gris y camisa blanca."
        ),
        "variantes": [("S", 150.0, 3), ("M", 150.0, 5), ("L", 150.0, 0), ("XL", 165.0, 0)],
    },
    {
        "id_producto": "S-002",
        "nombre": "Saco lino gris claro",
        "tipo": "saco",
        "color": "gris",
        "material": "lino",
        "temporada": "verano",
        "formalidad": 3,
        "ocasiones": "casamiento_dia,cumpleanos,evento_laboral,fiesta_informal",
        "descripcion": (
            "Saco fresco de lino gris claro para casamientos de dia al aire libre, reuniones diurnas "
            "y eventos semi-formales en clima calido."
        ),
        "variantes": [("S", 120.0, 2), ("M", 120.0, 2), ("L", 120.0, 3), ("XL", 135.0, 0)],
    },
    {
        "id_producto": "S-003",
        "nombre": "Saco tropical negro",
        "tipo": "saco",
        "color": "negro",
        "material": "lana tropical",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,coctel,graduacion",
        "descripcion": (
            "Saco sastrero negro de corte clasico en lana tropical respirable, apto todo el anio para "
            "casamiento de noche, coctel nocturno y eventos de etiqueta."
        ),
        "variantes": [("M", 175.0, 4), ("L", 175.0, 3), ("XL", 195.0, 1), ("XXL", 215.0, 0)],
    },
    {
        "id_producto": "S-004",
        "nombre": "Saco mezcla lino verde oscuro",
        "tipo": "saco",
        "color": "verde oscuro",
        "material": "mezcla lino",
        "temporada": "verano",
        "formalidad": 4,
        "ocasiones": "casamiento_noche,casamiento_dia,coctel,graduacion",
        "descripcion": (
            "Saco entallado en mezcla de lino verde botella oscuro, liviano para verano y elegante de noche. "
            "Buena alternativa al azul marino para combinar con pantalon negro."
        ),
        "variantes": [("M", 160.0, 3), ("L", 160.0, 2), ("XL", 180.0, 0)],
    },
    {
        "id_producto": "S-005",
        "nombre": "Saco lana gris oscuro",
        "tipo": "saco",
        "color": "gris oscuro",
        "material": "lana peinada",
        "temporada": "invierno",
        "formalidad": 4,
        "ocasiones": "casamiento_noche,cena_formal,evento_laboral,graduacion,coctel",
        "descripcion": (
            "Saco de lana peinada color gris carbon oscuro para casamientos de noche en invierno, "
            "cenas corporativas y graduaciones. Sobrio y facil de combinar con pantalon negro."
        ),
        "variantes": [("M", 130.0, 4), ("L", 130.0, 2), ("XL", 185.0, 1), ("XXL", 210.0, 1)],
    },
    {
        "id_producto": "S-006",
        "nombre": "Saco terciopelo bordo",
        "tipo": "saco",
        "color": "bordo",
        "material": "terciopelo",
        "temporada": "invierno",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,coctel",
        "descripcion": (
            "Saco de terciopelo bordo con solapa satinada pensado para fiestas nocturnas de invierno y galas."
        ),
        "variantes": [("M", 220.0, 2), ("L", 220.0, 1), ("XL", 240.0, 0), ("XXL", 255.0, 0)],
    },
    {
        "id_producto": "S-007",
        "nombre": "Saco algodon beige",
        "tipo": "saco",
        "color": "beige",
        "material": "algodon",
        "temporada": "verano",
        "formalidad": 2,
        "ocasiones": "casamiento_dia,cumpleanos,fiesta_informal",
        "descripcion": (
            "Saco desestructurado de algodon beige arena para cumpleanos, fiestas informales y eventos de dia. "
            "No recomendado para casamiento de noche ni sobre pantalon negro formal."
        ),
        "variantes": [("S", 110.0, 3), ("M", 110.0, 4), ("L", 110.0, 2)],
    },
    {
        "id_producto": "C-001",
        "nombre": "Camisa popelina blanca",
        "tipo": "camisa",
        "color": "blanca",
        "material": "algodon",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,casamiento_dia,coctel,cena_formal,graduacion,evento_laboral",
        "descripcion": (
            "Camisa blanca lisa de popelina de algodon con cuello firme. Prenda base para casamientos, "
            "coctel y eventos formales debajo de cualquier saco oscuro o claro."
        ),
        "variantes": [("S", 50.0, 6), ("M", 50.0, 10), ("L", 50.0, 5), ("XL", 58.0, 2), ("XXL", 65.0, 0)],
    },
    {
        "id_producto": "C-002",
        "nombre": "Camisa lino celeste",
        "tipo": "camisa",
        "color": "celeste",
        "material": "lino",
        "temporada": "verano",
        "formalidad": 4,
        "ocasiones": "casamiento_dia,coctel,evento_laboral,cumpleanos,fiesta_informal",
        "descripcion": (
            "Camisa fresca de lino celeste suave para eventos diurnos, verano y reuniones semi-formales."
        ),
        "variantes": [("S", 55.0, 4), ("M", 55.0, 6), ("L", 55.0, 4), ("XL", 62.0, 1)],
    },
    {
        "id_producto": "P-001",
        "nombre": "Pantalon vestir negro",
        "tipo": "pantalon",
        "color": "negro",
        "material": "lana fria",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,coctel,graduacion,evento_laboral",
        "descripcion": (
            "Pantalon sastrero negro de corte recto en lana fria para eventos formales y nocturnos."
        ),
        "variantes": [("S", 90.0, 3), ("M", 90.0, 5), ("L", 90.0, 4), ("XL", 105.0, 1), ("XXL", 115.0, 0)],
    },
    {
        "id_producto": "P-002",
        "nombre": "Pantalon chino beige",
        "tipo": "pantalon",
        "color": "beige",
        "material": "gabardina",
        "temporada": "verano",
        "formalidad": 3,
        "ocasiones": "casamiento_dia,cumpleanos,fiesta_informal,evento_laboral",
        "descripcion": (
            "Pantalon chino de gabardina beige para eventos de dia, cumpleanos y salidas informales."
        ),
        "variantes": [("M", 75.0, 5), ("L", 75.0, 4)],
    },
    {
        "id_producto": "V-001",
        "nombre": "Vestido midi crepe negro",
        "tipo": "vestido",
        "color": "negro",
        "material": "crepe",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "coctel,casamiento_noche,cena_formal,graduacion",
        "descripcion": (
            "Vestido negro midi en crepe con caida limpia, opcion clasica para coctel formal, "
            "cena de gala y casamiento de noche."
        ),
        "variantes": [("S", 200.0, 3), ("M", 200.0, 2), ("L", 200.0, 2), ("XL", 230.0, 1), ("XXL", 245.0, 0)],
    },
    {
        "id_producto": "V-002",
        "nombre": "Vestido largo gasa verde oscuro",
        "tipo": "vestido",
        "color": "verde oscuro",
        "material": "gasa",
        "temporada": "verano",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,graduacion",
        "descripcion": (
            "Vestido largo de fiesta en gasa verde esmeralda oscuro, fresco para noches de verano y bodas."
        ),
        "variantes": [("S", 220.0, 2), ("M", 220.0, 3), ("L", 220.0, 1), ("XL", 250.0, 0)],
    },
    {
        "id_producto": "V-003",
        "nombre": "Vestido lino celeste",
        "tipo": "vestido",
        "color": "celeste",
        "material": "lino",
        "temporada": "verano",
        "formalidad": 4,
        "ocasiones": "casamiento_dia,coctel,cumpleanos",
        "descripcion": (
            "Vestido midi de lino celeste pastel para casamientos de dia, almuerzos y eventos al aire libre."
        ),
        "variantes": [("S", 145.0, 3), ("M", 145.0, 3), ("L", 145.0, 2)],
    },
    {
        "id_producto": "Z-001",
        "nombre": "Zapatos Oxford cuero negro",
        "tipo": "zapatos",
        "color": "negro",
        "material": "cuero",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,coctel,graduacion,evento_laboral",
        "descripcion": "Calzado formal Oxford de cuero negro liso para trajes y conjuntos nocturnos.",
        "variantes": [("M", 110.0, 4), ("L", 110.0, 3)],
    },
    {
        "id_producto": "A-001",
        "nombre": "Corbata seda azul noche",
        "tipo": "corbata",
        "color": "azul marino",
        "material": "seda",
        "temporada": "todo_el_anio",
        "formalidad": 5,
        "ocasiones": "casamiento_noche,cena_formal,graduacion,evento_laboral",
        "descripcion": "Corbata clasica de seda mate en azul noche para completar camisa blanca y saco oscuro.",
        "variantes": [("M", 30.0, 8), ("L", 30.0, 8)],
    },
]


GUIAS_ESTILO = [
    {
        "guia_id": "GUIA-01",
        "titulo": "Casamiento de noche y gala",
        "texto": (
            "En un casamiento de noche o cena de gala se exige formalidad alta. Para sastreria se recomiendan "
            "sacos oscuros en azul marino, negro, gris carbon o verde profundo con camisa blanca lisa. "
            "Como invitado debe evitarse el blanco total y los tonos arena muy informales. En vestidos se "
            "priorizan largos midi o largos en crepe, gasa o terciopelo segun el clima, evitando el blanco."
        ),
    },
    {
        "guia_id": "GUIA-02",
        "titulo": "Casamiento de dia y eventos diurnos",
        "texto": (
            "Los casamientos de dia y celebraciones al aire libre admiten tonos claros y medios como gris claro, "
            "celeste, azul suave o verde salvia, en telas frescas como lino o algodon liviano. Conviene evitar "
            "el terciopelo o el negro cerrado bajo el sol."
        ),
    },
    {
        "guia_id": "GUIA-03",
        "titulo": "Coctel formal y recepciones de tarde-noche",
        "texto": (
            "El codigo coctel equilibra elegancia y sobriedad sin exigir smoking riguroso. Funcionan muy bien "
            "el vestido midi negro o verde oscuro, y en sastreria un saco entallado azul marino, negro o gris "
            "oscuro con camisa lisa, con o sin corbata segun la estacion."
        ),
    },
    {
        "guia_id": "GUIA-04",
        "titulo": "Combinaciones con pantalon negro de vestir",
        "texto": (
            "Cuando el usuario ya cuenta con un pantalon negro de vestir, las mejores opciones para la parte "
            "superior en eventos nocturnos son saco azul marino, gris carbon, negro o verde botella profundo, "
            "acompanados de camisa blanca. Conviene evitar sacos beige o marron claro sobre pantalon negro de noche."
        ),
    },
    {
        "guia_id": "GUIA-05",
        "titulo": "Telas y materiales segun temporada",
        "texto": (
            "Para fiestas en verano o meses calidos como diciembre, enero y febrero convienen tejidos respirables: "
            "lino, mezcla lino y lana tropical. En invierno o noches frias se recomiendan lana peinada y terciopelo. "
            "El crepe, la popelina de algodon y la lana fria funcionan durante todo el anio."
        ),
    },
    {
        "guia_id": "GUIA-06",
        "titulo": "Graduaciones y eventos laborales",
        "texto": (
            "En actos academicos, graduaciones y cenas corporativas se prioriza una imagen prolija y sobria: "
            "saco azul marino o gris oscuro, camisa blanca o celeste y zapatos cerrados de cuero, o vestido midi discreto."
        ),
    },
    {
        "guia_id": "GUIA-07",
        "titulo": "Cumpleanos y fiestas informales",
        "texto": (
            "Las fiestas informales y cumpleanos permiten un registro smart casual: saco desestructurado de algodon "
            "o lino en beige, gris claro o celeste, camisa sin corbata y pantalon chino o de vestir relajado."
        ),
    },
    {
        "guia_id": "GUIA-08",
        "titulo": "Integracion de prendas propias y prioridad de presupuesto",
        "texto": (
            "Al armar un conjunto a partir de prendas propias del usuario, la compra debe concentrarse primero en "
            "la prenda principal faltante respetando talle y presupuesto maximo. Si sobra margen se sugiere un "
            "complemento acorde; si ninguna prenda cumple talle, stock y precio a la vez, se debe informar que "
            "condicion bloquea la busqueda sin inventar disponibilidad."
        ),
    },
]


def inicializar_datos() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS inventario")
    cursor.execute(
        """
        CREATE TABLE inventario (
            id_producto TEXT,
            nombre TEXT,
            tipo TEXT,
            color TEXT,
            material TEXT,
            temporada TEXT,
            formalidad INTEGER,
            ocasiones TEXT,
            talle TEXT,
            precio REAL,
            stock INTEGER
        )
        """
    )

    filas_sql = []
    for prod in CATALOGO:
        for talle, precio, stock in prod["variantes"]:
            filas_sql.append(
                (
                    prod["id_producto"],
                    prod["nombre"],
                    prod["tipo"],
                    prod["color"],
                    prod["material"],
                    prod["temporada"],
                    prod["formalidad"],
                    prod["ocasiones"],
                    talle,
                    precio,
                    stock,
                )
            )

    cursor.executemany(
        "INSERT INTO inventario VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        filas_sql,
    )
    conn.commit()
    conn.close()

    (DATA_DIR / "guias_estilo.json").write_text(
        json.dumps(GUIAS_ESTILO, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    texto_plano = "\n\n".join(
        f"[{g['guia_id']}] {g['titulo']}\n{g['texto']}" for g in GUIAS_ESTILO
    )
    (DATA_DIR / "guias_estilo.txt").write_text(texto_plano, encoding="utf-8")

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    docs_guias = [
        Document(
            page_content=f"{g['titulo']}. {g['texto']}",
            metadata={"guia_id": g["guia_id"], "titulo": g["titulo"], "fuente": "guias_estilo"},
        )
        for g in GUIAS_ESTILO
    ]
    Chroma.from_documents(
        documents=docs_guias,
        embedding=embeddings,
        collection_name="guias_estilo",
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    docs_productos = [
        Document(
            page_content=(
                f"{p['nombre']} ({p['id_producto']}). Tipo: {p['tipo']}. Color: {p['color']}. "
                f"Material: {p['material']}. Temporada: {p['temporada']}. "
                f"Ocasiones: {p['ocasiones'].replace(',', ', ')}. {p['descripcion']}"
            ),
            metadata={
                "id_producto": p["id_producto"],
                "nombre": p["nombre"],
                "tipo": p["tipo"],
                "color": p["color"],
                "material": p["material"],
                "temporada": p["temporada"],
                "formalidad": p["formalidad"],
                "ocasiones": p["ocasiones"],
            },
        )
        for p in CATALOGO
    ]
    Chroma.from_documents(
        documents=docs_productos,
        embedding=embeddings,
        collection_name="fichas_productos",
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    metricas_ml = entrenar_y_guardar_modelo()
    print(
        f"Base inicializada: {len(filas_sql)} filas en SQLite, "
        f"{len(docs_guias)} guias y {len(docs_productos)} fichas en ChromaDB. "
        f"Modelo ML entrenado (F1 test={metricas_ml['f1_test']})."
    )


if __name__ == "__main__":
    inicializar_datos()
