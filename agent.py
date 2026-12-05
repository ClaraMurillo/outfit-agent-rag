import json
import os
import re
import uuid
from typing import Annotated, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from modelo_ml import puntuar_candidato
from tools import (
    buscar_estilo,
    buscar_fichas_productos,
    consultar_inventario,
    consultar_sqlite,
    recuperar_fichas_productos,
    recuperar_guias,
    tools,
)

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:latest")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, num_predict=260)
llm_con_tools = llm.bind_tools(tools)


class PedidoExtraido(BaseModel):
    intencion: Literal["buscar", "alternativa", "cambio", "fuera_de_dominio"] = Field(
        default="buscar",
        description="Intencion principal del mensaje.",
    )
    evento: Optional[str] = Field(
        default=None,
        description=(
            "casamiento_noche, casamiento_dia, coctel, graduacion, cena_formal, "
            "evento_laboral, cumpleanos, fiesta_informal, indefinido o no_soportado."
        ),
    )
    estacion: Optional[Literal["verano", "invierno"]] = None
    prenda_buscada: Optional[Literal["saco", "camisa", "pantalon", "vestido", "zapatos", "corbata"]] = None
    talle: Optional[Literal["S", "M", "L", "XL", "XXL"]] = None
    presupuesto: Optional[float] = None


class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    preferencias: dict
    prendas_propias: list[str]
    colores_evitar: list[str]
    excluidos: list[str]
    ultima_intencion: str
    indice_inicio_turno: int
    pasos_agente: int
    guias: list[dict]
    max_score_guia: float
    candidatos: list[dict]
    recomendacion: Optional[dict]
    bloqueo: Optional[dict]
    advertencia_propia: Optional[str]
    consulta_sql: str
    accion: str
    origen_respuesta: str
    llm_disponible: bool
    tools_decididas_llm: list[str]
    tools_usadas: list[str]


EVENTOS_NO_SOPORTADOS = (
    "esquiar",
    "esqui",
    "nieve",
    "snowboard",
    "trekking",
    "montana",
    "futbol",
    "natacion",
    "buceo",
    "disfraz",
    "halloween",
    "gimnasio",
    "running",
)

FUERA_DOMINIO_KEYWORDS = (
    "receta",
    "cocinar",
    "empanadas",
    "python",
    "javascript",
    "derivada",
    "integral",
    "presidente",
    "capital de",
)

MAPA_EVENTOS = [
    (("casamiento de noche", "boda de noche", "casamiento nocturno", "boda a la noche", "gala"), "casamiento_noche"),
    (("casamiento de dia", "casamiento al mediodia", "boda de dia"), "casamiento_dia"),
    (("coctel", "cóctel", "cocktail"), "coctel"),
    (("graduacion", "graduación", "colacion"), "graduacion"),
    (("cena formal", "cena de gala"), "cena_formal"),
    (("laboral", "corporativ", "empresa", "trabajo", "oficina"), "evento_laboral"),
    (("cumpleanos", "cumpleaños"), "cumpleanos"),
    (("fiesta informal", "asado", "reunion informal"), "fiesta_informal"),
]

COLORES_CONOCIDOS = (
    "azul marino",
    "verde oscuro",
    "gris oscuro",
    "azul",
    "negro",
    "gris",
    "verde",
    "bordo",
    "bordó",
    "beige",
    "celeste",
    "blanca",
    "blanco",
)

FRASES_LIBERAR_COLOR = (
    "otro color",
    "cualquier color",
    "cualquier otro",
    "cambiar de color",
    "cambio de color",
    "no importa el color",
    "otro modelo",
)


def _canon_color(col: str) -> str:
    if col == "bordó":
        return "bordo"
    if col == "blanco":
        return "blanca"
    return col


def _sin_tildes(texto: str) -> str:
    return (
        texto.replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
    )


def _normalizar_texto_basico(texto: str, esperando_datos: bool = False) -> dict:
    low = texto.lower()
    out: dict = {}

    if any(k in low for k in FUERA_DOMINIO_KEYWORDS) and not any(
        p in low for p in ("saco", "camisa", "vestido", "pantalon", "pantalón", "talle", "fiesta", "casamiento")
    ):
        out["intencion"] = "fuera_de_dominio"
        return out

    if any(k in low for k in ("otra alternativa", "otra opcion", "otra opción", "mostrame otro", "otra distinta")):
        out["intencion"] = "alternativa"

    if any(f in low for f in FRASES_LIBERAR_COLOR):
        out["liberar_color"] = True
        out.setdefault("intencion", "cambio")

    if any(k in low for k in EVENTOS_NO_SOPORTADOS):
        out["evento"] = "no_soportado"
    else:
        for patrones, codigo in MAPA_EVENTOS:
            if any(p in low for p in patrones):
                out["evento"] = codigo
                break
        if "evento" not in out:
            if "casamiento" in low or "boda" in low:
                out["evento"] = "casamiento_noche"
            elif "fiesta" in low:
                out["evento"] = "indefinido"

    if any(m in low for m in ("verano", "enero", "febrero", "diciembre", "calor")):
        out["estacion"] = "verano"
    elif any(m in low for m in ("invierno", "junio", "julio", "agosto", "frio", "frío")):
        out["estacion"] = "invierno"

    patron_prenda_col = (
        r"(?:pantal[oó]n|camisa|saco|zapatos|vestido)\s+"
        r"(?:azul\s+marino|verde\s+oscuro|gris\s+oscuro|[a-záéíóúñ]+)"
        r"(?:\s+de\s+vestir)?"
    )
    propias_encontradas: list[str] = []
    for m_propia in re.finditer(
        rf"(?:ya tengo|tengo|cuento con|con mi)\s+(?:un |una |unos |unas )?({patron_prenda_col})"
        rf"(?:\s+y\s+(?:un |una |unos |unas )?({patron_prenda_col}))?",
        low,
    ):
        for grp in (m_propia.group(1), m_propia.group(2)):
            if grp:
                item_p = grp.strip()
                if item_p not in propias_encontradas:
                    propias_encontradas.append(item_p)

    if propias_encontradas:
        out["prenda_propia"] = propias_encontradas[0]
        out["prendas_propias"] = propias_encontradas

    texto_trabajo = low
    for pr in propias_encontradas:
        texto_trabajo = texto_trabajo.replace(pr, " ")

    patron_negacion = re.compile(
        r"(?:no\s+quiero|no\s+me\s+gusta|no\s+me\s+convence|evitar|sin|descarta|menos)\s+"
        r"(?:el\s+|un\s+|algo\s+en\s+|color\s+|saco\s+|vestido\s+)?"
        r"(azul marino|verde oscuro|gris oscuro|azul|negro|gris|verde|bordo|bordó|beige|celeste|blanca|blanco)"
    )
    evitados = []
    for m_neg in patron_negacion.finditer(texto_trabajo):
        evitados.append(_canon_color(m_neg.group(1)))
    if evitados:
        out["colores_evitar"] = evitados
        texto_trabajo = patron_negacion.sub(" ", texto_trabajo)

    for prenda, variantes in (
        ("saco", ("saco", "blazer")),
        ("vestido", ("vestido",)),
        ("camisa", ("camisa",)),
        ("pantalon", ("pantalon", "pantalón")),
        ("zapatos", ("zapatos", "calzado")),
        ("corbata", ("corbata",)),
    ):
        if any(v in texto_trabajo for v in variantes):
            if "prenda_buscada" not in out:
                out["prenda_buscada"] = prenda
            elif out["prenda_buscada"] != prenda and "complemento" not in out:
                out["complemento"] = prenda

    m_talle = (
        re.search(r"\b(?:talle|talla)\s*:?\s*(xxl|xl|s|m|l)\b", low)
        or re.search(r"\b(?:soy|uso|en)\s+(xxl|xl|s|m|l)\b", low)
    )
    if not m_talle and esperando_datos:
        m_talle = re.search(r"(?:^|[,\s;])(xxl|xl|s|m|l)(?:$|[,\s;\.])", low)
    if m_talle:
        out["talle"] = m_talle.group(1).upper()

    m_pres = (
        re.search(
            r"(?:presupuesto(?:\s+m[aá]ximo)?(?:\s+es)?(?:\s+de)?|hasta|no\s+m[aá]s\s+de|como\s+m[aá]ximo|(?:mi\s+)?tope(?:\s+es)?(?:\s+de)?|m[aá]ximo(?:\s+es)?(?:\s+de)?|tengo|cuento\s+con|dispongo\s+de|baj(?:o|e|é|ar)(?:\s+el\s+presupuesto)?\s+a|sub(?:o|i|í|ir)(?:\s+el\s+presupuesto)?\s+a)\s*\$?\s*(\d+(?:[\.,]\d+)?)",
            low,
        )
        or re.search(r"\$\s*(\d+(?:[\.,]\d+)?)", low)
        or re.search(r"\b(\d+(?:[\.,]\d+)?)\s*pesos\b", low)
    )
    if not m_pres and esperando_datos:
        m_pres = re.search(r"(?:^|[,\s;])(\d{2,6}(?:[\.,]\d+)?)(?:$|[,\s;\.])", low)
    if m_pres:
        raw_num = m_pres.group(1)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num):
            val_str = raw_num.replace(".", "")
        else:
            val_str = raw_num.replace(",", ".")
        try:
            out["presupuesto"] = float(val_str)
        except ValueError:
            pass

    for col in COLORES_CONOCIDOS:
        if re.search(rf"\b{re.escape(col)}\b", texto_trabajo):
            out["color_preferido"] = _canon_color(col)
            break

    return out


def nodo_extraer(state: State) -> dict:
    mensajes = state.get("messages", [])
    ultimo_msg = mensajes[-1].content if mensajes else ""
    esperando_datos = state.get("accion") == "preguntar_datos"
    heuristica = _normalizar_texto_basico(ultimo_msg, esperando_datos=esperando_datos)

    prefs = dict(state.get("preferencias") or {})
    extraido_llm: dict = {}
    llm_ok = True

    falta_evento = ("evento" not in heuristica) and (not prefs.get("evento") or prefs.get("evento") == "indefinido")
    if falta_evento and heuristica.get("intencion") != "fuera_de_dominio":
        prompt_ext = (
            "Extrae en JSON los datos de vestuario mencionados en el mensaje del usuario. "
            "No inventes valores que no figuren en el texto.\n"
            f"Mensaje: {ultimo_msg}"
        )
        try:
            extractor = llm.with_structured_output(PedidoExtraido)
            res = extractor.invoke([HumanMessage(content=prompt_ext)])
            if isinstance(res, PedidoExtraido):
                extraido_llm = res.model_dump(exclude_none=True)
            elif isinstance(res, dict):
                extraido_llm = {k: v for k, v in res.items() if v is not None}
        except Exception:
            extraido_llm = {}
            llm_ok = False

    intencion = heuristica.get("intencion") or extraido_llm.get("intencion") or "buscar"

    low_msg = ultimo_msg.lower()
    prenda_prev = prefs.get("prenda_buscada")
    talle_prev = prefs.get("talle")
    color_prev = prefs.get("color_preferido")

    for campo in ("evento", "estacion", "prenda_buscada", "complemento", "talle", "presupuesto"):
        nuevo_val = heuristica.get(campo)
        if nuevo_val is None and extraido_llm:
            cand = extraido_llm.get(campo)
            if campo == "evento" and cand and cand not in ("indefinido",):
                nuevo_val = cand
            elif campo == "estacion" and cand in ("verano", "invierno") and cand in low_msg:
                nuevo_val = cand
            elif campo == "prenda_buscada" and cand and cand in low_msg:
                nuevo_val = cand
            elif campo == "talle" and cand and re.search(rf"\b{re.escape(str(cand).lower())}\b", low_msg):
                nuevo_val = cand
            elif campo == "presupuesto" and cand is not None and str(int(round(float(cand)))) in low_msg:
                nuevo_val = float(cand)
        if campo == "evento" and prefs.get("evento") and prefs["evento"] != "indefinido" and nuevo_val == "indefinido":
            continue
        if nuevo_val is not None:
            prefs[campo] = nuevo_val

    if "prenda_buscada" in heuristica and heuristica["prenda_buscada"] != prenda_prev and "complemento" not in heuristica:
        prefs.pop("complemento", None)

    colores_evitar = list(state.get("colores_evitar") or [])
    for c_ev in heuristica.get("colores_evitar") or []:
        if c_ev not in colores_evitar:
            colores_evitar.append(c_ev)
        if prefs.get("color_preferido") and c_ev in prefs["color_preferido"]:
            prefs["color_preferido"] = None

    if heuristica.get("liberar_color"):
        prefs["color_preferido"] = None

    if "color_preferido" in heuristica:
        c_nuevo = heuristica["color_preferido"]
        prefs["color_preferido"] = c_nuevo
        colores_evitar = [c for c in colores_evitar if c != c_nuevo]

    propias = list(state.get("prendas_propias") or [])
    for nueva_propia in heuristica.get("prendas_propias") or ([heuristica["prenda_propia"]] if heuristica.get("prenda_propia") else []):
        if nueva_propia and nueva_propia not in propias:
            propias.append(nueva_propia)

    excluidos = list(state.get("excluidos") or [])
    cambio_busqueda = (
        (prefs.get("prenda_buscada") != prenda_prev and prenda_prev is not None)
        or (prefs.get("talle") != talle_prev and talle_prev is not None)
        or (prefs.get("color_preferido") != color_prev and prefs.get("color_preferido") is not None)
        or bool(heuristica.get("liberar_color"))
    )
    if cambio_busqueda:
        excluidos = []

    reco_prev = state.get("recomendacion")
    if intencion == "alternativa" and reco_prev and reco_prev.get("principal"):
        id_prev = reco_prev["principal"]["id_producto"]
        if id_prev not in excluidos:
            excluidos.append(id_prev)

    return {
        "preferencias": prefs,
        "prendas_propias": propias,
        "colores_evitar": colores_evitar,
        "excluidos": excluidos,
        "ultima_intencion": intencion,
        "indice_inicio_turno": len(mensajes),
        "pasos_agente": 0,
        "llm_disponible": llm_ok,
        "tools_decididas_llm": [],
        "tools_usadas": [],
    }


def enrutar_inicio(state: State) -> str:
    if state.get("ultima_intencion") == "fuera_de_dominio":
        return "fuera_de_dominio"
    return "agente_tools"


def _datos_completos(prefs: dict) -> bool:
    return bool(
        prefs.get("evento")
        and prefs.get("evento") not in ("indefinido", "no_soportado")
        and prefs.get("prenda_buscada")
        and prefs.get("talle")
        and prefs.get("presupuesto")
    )


def nodo_agente_tools(state: State) -> dict:
    prefs = state.get("preferencias") or {}
    propias = state.get("prendas_propias") or []
    mensajes = state.get("messages", [])
    idx_ini = state.get("indice_inicio_turno", 0)
    msgs_turno = mensajes[idx_ini:]
    ultimo_human = next((m.content for m in reversed(mensajes) if isinstance(m, HumanMessage)), "")

    ejecutadas = [m.name for m in msgs_turno if isinstance(m, ToolMessage)]
    requeridas = (
        ["buscar_estilo", "buscar_fichas_productos", "consultar_inventario"]
        if _datos_completos(prefs)
        else ["buscar_estilo"]
    )
    pendientes = [t for t in requeridas if t not in ejecutadas]

    resumen_estado = {
        "mensaje_usuario": ultimo_human,
        "evento": prefs.get("evento"),
        "estacion": prefs.get("estacion"),
        "prenda_buscada": prefs.get("prenda_buscada"),
        "talle": prefs.get("talle"),
        "presupuesto": prefs.get("presupuesto"),
        "color_preferido": prefs.get("color_preferido"),
        "prendas_propias": propias,
        "datos_completos": _datos_completos(prefs),
        "tools_pendientes": pendientes,
    }

    instrucciones = SystemMessage(
        content=(
            "Sos el nodo agente del asistente de vestuario. Invoca UNICAMENTE las tools listadas en 'tools_pendientes'.\n"
            "- 'buscar_estilo': pasa query con el evento o actividad del usuario.\n"
            "- 'buscar_fichas_productos': pasa query y tipo_prenda.\n"
            "- 'consultar_inventario': pasa tipo_prenda, talle y presupuesto_maximo.\n"
            "No respondas con texto libre mientras haya tools_pendientes."
        )
    )

    entrada_llm = [instrucciones, HumanMessage(content=json.dumps(resumen_estado, ensure_ascii=False))] + list(msgs_turno)
    llm_ok = state.get("llm_disponible", True)
    try:
        respuesta = llm_con_tools.invoke(entrada_llm)
        llm_ok = True
    except Exception:
        respuesta = AIMessage(content="")
        llm_ok = False

    decididas = list(state.get("tools_decididas_llm") or [])
    for tc in getattr(respuesta, "tool_calls", []) or []:
        nombre_t = tc.get("name")
        if nombre_t and nombre_t not in decididas:
            decididas.append(nombre_t)

    return {
        "messages": [respuesta],
        "pasos_agente": int(state.get("pasos_agente", 0)) + 1,
        "llm_disponible": llm_ok,
        "tools_decididas_llm": decididas,
    }


def enrutar_post_agente(state: State) -> str:
    mensajes = state.get("messages", [])
    if not mensajes:
        return "evaluar_decision"
    ultimo = mensajes[-1]
    tool_calls = getattr(ultimo, "tool_calls", None) or []
    if tool_calls and int(state.get("pasos_agente", 0)) <= 2:
        return "tools"
    return "evaluar_decision"


def enrutar_post_tools(state: State) -> str:
    prefs = state.get("preferencias") or {}
    idx_ini = state.get("indice_inicio_turno", 0)
    msgs_turno = state.get("messages", [])[idx_ini:]
    ejecutadas = {m.name for m in msgs_turno if isinstance(m, ToolMessage)}

    if not _datos_completos(prefs):
        return "evaluar_decision"
    requeridas = {"buscar_estilo", "buscar_fichas_productos", "consultar_inventario"}
    if requeridas.issubset(ejecutadas) or int(state.get("pasos_agente", 0)) >= 2:
        return "evaluar_decision"
    return "agente_tools"


def _detectar_choque_prenda_propia(prefs: dict, propias: list[str]) -> Optional[str]:
    evento = prefs.get("evento")
    texto_p = " ".join(propias).lower()
    if evento in ("casamiento_noche", "cena_formal") and ("beige" in texto_p or "marron" in texto_p or "marrón" in texto_p):
        return (
            "Ten en cuenta que un pantalon claro (beige o marron) resta formalidad en un evento nocturno "
            "segun [GUIA-04] y [GUIA-01]; si podes optar por pantalon oscuro el conjunto va a lucir mas equilibrado."
        )
    return None


def nodo_evaluar_decision(state: State) -> dict:
    prefs = state.get("preferencias") or {}
    propias = state.get("prendas_propias") or []
    colores_evitar = [c.lower() for c in (state.get("colores_evitar") or [])]
    excluidos = set(state.get("excluidos") or [])
    mensajes = state.get("messages", [])
    idx_ini = state.get("indice_inicio_turno", 0)
    msgs_turno = mensajes[idx_ini:]
    ultimo_human = next((m.content for m in reversed(mensajes[:idx_ini]) if isinstance(m, HumanMessage)), "")

    tools_usadas = []
    salidas_tools: dict[str, str] = {}
    for m in msgs_turno:
        if isinstance(m, ToolMessage):
            if m.name not in tools_usadas:
                tools_usadas.append(m.name)
            salidas_tools[m.name] = str(m.content)

    partes_q = [
        str(prefs.get("evento") or "").replace("_", " "),
        str(prefs.get("prenda_buscada") or ""),
        str(prefs.get("estacion") or ""),
        " ".join(propias),
    ]
    consulta_guia = " ".join(p for p in partes_q if p).strip() or ultimo_human
    if prefs.get("evento") == "no_soportado":
        consulta_guia = ultimo_human

    if "buscar_estilo" not in tools_usadas:
        buscar_estilo.invoke({"query": consulta_guia})
        tools_usadas.append("buscar_estilo")
    guias, max_sim = recuperar_guias(consulta_guia, k=3)

    if prefs.get("evento") == "no_soportado" or (
        prefs.get("evento") not in (None, "indefinido") and len(guias) == 0
    ):
        return {
            "guias": [],
            "max_score_guia": max_sim,
            "candidatos": [],
            "recomendacion": None,
            "bloqueo": None,
            "accion": "evidencia_insuficiente",
            "tools_usadas": tools_usadas,
        }

    if not _datos_completos(prefs):
        return {
            "guias": guias,
            "max_score_guia": max_sim,
            "recomendacion": None,
            "bloqueo": None,
            "accion": "preguntar_datos",
            "tools_usadas": tools_usadas,
        }

    tipo = prefs["prenda_buscada"]
    talle = prefs["talle"]
    presupuesto = float(prefs["presupuesto"])
    color_pref = (prefs.get("color_preferido") or "").lower().strip()

    consulta_prod = " ".join(
        p
        for p in [
            tipo,
            color_pref,
            str(prefs.get("evento") or "").replace("_", " "),
            str(prefs.get("estacion") or ""),
            " ".join(propias),
        ]
        if p
    )
    fichas = []
    if "buscar_fichas_productos" in salidas_tools and salidas_tools["buscar_fichas_productos"].startswith("["):
        try:
            fichas = json.loads(salidas_tools["buscar_fichas_productos"])
        except json.JSONDecodeError:
            fichas = []
    if not fichas:
        raw_fichas = buscar_fichas_productos.invoke({"query": consulta_prod, "tipo_prenda": tipo})
        if "buscar_fichas_productos" not in tools_usadas:
            tools_usadas.append("buscar_fichas_productos")
        fichas = (
            json.loads(raw_fichas)
            if str(raw_fichas).startswith("[")
            else recuperar_fichas_productos(consulta_prod, tipo_prenda=tipo, k=10)
        )
    sem_por_id = {f["id_producto"]: f["similitud_semantica"] for f in fichas}

    filas_talle = []
    if "consultar_inventario" in salidas_tools and salidas_tools["consultar_inventario"].startswith("["):
        try:
            cand_sql = json.loads(salidas_tools["consultar_inventario"])
            if cand_sql and all(f.get("tipo") == tipo and f.get("talle") == talle for f in cand_sql):
                recalculadas = []
                for f in cand_sql:
                    fila_norm = dict(f)
                    en_stock = int(fila_norm["stock"]) > 0
                    en_presupuesto = (presupuesto <= 0) or (float(fila_norm["precio"]) <= presupuesto)
                    fila_norm["viable"] = bool(en_stock and en_presupuesto)
                    if not en_stock:
                        fila_norm["estado"] = "agotado"
                    elif not en_presupuesto:
                        fila_norm["estado"] = "excede_presupuesto"
                    else:
                        fila_norm["estado"] = "viable"
                    recalculadas.append(fila_norm)
                filas_talle = recalculadas
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            filas_talle = []
    if not filas_talle:
        if "consultar_inventario" not in tools_usadas:
            consultar_inventario.invoke(
                {"tipo_prenda": tipo, "talle": talle, "presupuesto_maximo": presupuesto}
            )
            tools_usadas.append("consultar_inventario")
        filas_talle = consultar_sqlite(tipo_prenda=tipo, talle=talle, presupuesto_maximo=presupuesto)
    consulta_sql = (
        f"SELECT id_producto, nombre, color, talle, precio, stock FROM inventario "
        f"WHERE tipo = '{tipo}' AND talle = '{talle}' ORDER BY precio ASC;"
    )
    pedido_ml = {**prefs, "prendas_propias": propias, "colores_evitar": colores_evitar}

    evaluados = []
    for fila in filas_talle:
        pid = fila["id_producto"]
        sem_s = sem_por_id.get(pid, 0.30)
        puntaje = puntuar_candidato(fila, pedido_ml, sem_s)
        col_fila = fila["color"].lower()
        coincide_color = (not color_pref) or (color_pref in col_fila)
        rechazado_color = any(ev in col_fila for ev in colores_evitar)
        es_elegible = bool(fila["viable"] and coincide_color and (not rechazado_color) and pid not in excluidos)
        estado_det = fila["estado"]
        if fila["viable"] and rechazado_color:
            estado_det = "color_descartado"
        elif fila["viable"] and not coincide_color:
            estado_det = "otro_color"
        elif fila["viable"] and pid in excluidos:
            estado_det = "ya_mostrado"

        evaluados.append(
            {
                **fila,
                "estado_detalle": estado_det,
                "similitud_semantica": sem_s,
                "compat_score": puntaje["compat_score"],
                "features_ml": puntaje["features"],
                "aportes_ml": puntaje["aportes"],
                "coincide_color_pedido": coincide_color,
                "elegible": es_elegible,
            }
        )

    evaluados.sort(key=lambda x: (x["elegible"], x["compat_score"], x["similitud_semantica"]), reverse=True)
    advertencia = _detectar_choque_prenda_propia(prefs, propias)

    elegibles = [e for e in evaluados if e["elegible"]]
    if elegibles:
        principal = elegibles[0]
        restante = presupuesto - float(principal["precio"])
        complemento_elegido = None
        comp_tipo = prefs.get("complemento")
        if comp_tipo and restante > 0:
            filas_comp = consultar_sqlite(tipo_prenda=comp_tipo, talle=talle, presupuesto_maximo=restante)
            viables_comp = [c for c in filas_comp if c["viable"]]
            if viables_comp:
                viables_comp.sort(
                    key=lambda c: puntuar_candidato(c, pedido_ml, 0.50)["compat_score"],
                    reverse=True,
                )
                complemento_elegido = viables_comp[0]
                restante -= float(complemento_elegido["precio"])

        orden_sem = sorted(evaluados, key=lambda x: x["similitud_semantica"], reverse=True)
        descartado_top = None
        if orden_sem and orden_sem[0]["id_producto"] != principal["id_producto"] and not orden_sem[0]["viable"]:
            descartado_top = {
                "id_producto": orden_sem[0]["id_producto"],
                "nombre": orden_sem[0]["nombre"],
                "estado": orden_sem[0]["estado"],
                "precio": orden_sem[0]["precio"],
            }

        total = float(principal["precio"]) + (float(complemento_elegido["precio"]) if complemento_elegido else 0.0)
        return {
            "guias": guias,
            "max_score_guia": max_sim,
            "candidatos": evaluados,
            "consulta_sql": consulta_sql,
            "advertencia_propia": advertencia,
            "tools_usadas": tools_usadas,
            "accion": "recomendar",
            "bloqueo": None,
            "recomendacion": {
                "principal": principal,
                "complemento": complemento_elegido,
                "prendas_propias": propias,
                "total": total,
                "presupuesto": presupuesto,
                "restante": round(presupuesto - total, 2),
                "descartado_top": descartado_top,
            },
        }

    bloqueo = _diagnosticar_restriccion(
        tipo,
        talle,
        presupuesto,
        color_pref,
        evaluados,
        colores_evitar=colores_evitar,
        excluidos=excluidos,
    )
    return {
        "guias": guias,
        "max_score_guia": max_sim,
        "candidatos": evaluados,
        "consulta_sql": consulta_sql,
        "advertencia_propia": advertencia,
        "tools_usadas": tools_usadas,
        "accion": "sin_viables",
        "recomendacion": None,
        "bloqueo": bloqueo,
    }


def _diagnosticar_restriccion(
    tipo: str,
    talle: str,
    presupuesto: float,
    color_pref: str,
    evaluados_talle: list[dict],
    colores_evitar: Optional[list[str]] = None,
    excluidos: Optional[set[str]] = None,
) -> dict:
    todas_filas = consultar_sqlite(tipo_prenda=tipo, presupuesto_maximo=0.0)
    colores_evitar_set = [c.lower() for c in (colores_evitar or [])]
    excluidos_set = set(excluidos or set())

    if color_pref:
        mismo_color_talle = [e for e in evaluados_talle if color_pref in e["color"].lower()]
        otros_colores_viables = [e for e in evaluados_talle if e["viable"]]
        otros_talles_color = [
            f for f in todas_filas
            if color_pref in f["color"].lower() and int(f["stock"]) > 0 and float(f["precio"]) <= presupuesto
        ]
        if mismo_color_talle and all(int(x["stock"]) <= 0 for x in mismo_color_talle):
            item_agotado = mismo_color_talle[0]
            return {
                "restriccion": "stock",
                "producto_afectado": item_agotado["id_producto"],
                "nombre_afectado": item_agotado["nombre"],
                "talle_pedido": talle,
                "precio_afectado": item_agotado["precio"],
                "alternativas_mismo_talle": [
                    {"id_producto": a["id_producto"], "nombre": a["nombre"], "color": a["color"], "precio": a["precio"], "stock": a["stock"]}
                    for a in otros_colores_viables[:2]
                ],
                "talles_disponibles_mismo_producto": [f["talle"] for f in otros_talles_color],
            }

        excedidos_mismo_color = sorted(
            [x for x in mismo_color_talle if int(x["stock"]) > 0 and float(x["precio"]) > presupuesto],
            key=lambda x: float(x["precio"]),
        )
        if excedidos_mismo_color:
            caros = excedidos_mismo_color[0]
            mas_economico_otro_color = sorted(
                [x for x in evaluados_talle if int(x["stock"]) > 0 and x["id_producto"] != caros["id_producto"]],
                key=lambda x: float(x["precio"]),
            )
            extra_otro = None
            if mas_economico_otro_color:
                m = mas_economico_otro_color[0]
                extra_otro = {
                    "id_producto": m["id_producto"],
                    "nombre": m["nombre"],
                    "color": m["color"],
                    "precio": m["precio"],
                    "stock": m["stock"],
                }
            return {
                "restriccion": "presupuesto",
                "producto_afectado": caros["id_producto"],
                "nombre_afectado": caros["nombre"],
                "color_afectado": caros["color"],
                "talle_pedido": talle,
                "precio_minimo_disponible": caros["precio"],
                "presupuesto_usuario": presupuesto,
                "stock_disponible": caros["stock"],
                "opcion_mas_economica_otro_color": extra_otro,
            }

        viables_mismo_color = [x for x in mismo_color_talle if x.get("viable")]
        if viables_mismo_color and all(x["id_producto"] in excluidos_set for x in viables_mismo_color):
            otros_sin_excluir = [
                e
                for e in otros_colores_viables
                if color_pref not in e["color"].lower()
                and e["id_producto"] not in excluidos_set
                and not any(ev in e["color"].lower() for ev in colores_evitar_set)
            ]
            item_prev = viables_mismo_color[0]
            return {
                "restriccion": "sin_mas_en_color",
                "producto_afectado": item_prev["id_producto"],
                "nombre_afectado": item_prev["nombre"],
                "color_afectado": item_prev["color"],
                "talle_pedido": talle,
                "precio_afectado": item_prev["precio"],
                "presupuesto_usuario": presupuesto,
                "alternativas_mismo_talle": [
                    {
                        "id_producto": a["id_producto"],
                        "nombre": a["nombre"],
                        "color": a["color"],
                        "precio": a["precio"],
                        "stock": a["stock"],
                    }
                    for a in otros_sin_excluir[:3]
                ],
            }

        if not mismo_color_talle and otros_colores_viables:
            otros_sin_excluir = [
                e
                for e in otros_colores_viables
                if e["id_producto"] not in excluidos_set
                and not any(ev in e["color"].lower() for ev in colores_evitar_set)
            ]
            if otros_sin_excluir:
                return {
                    "restriccion": "sin_mas_en_color",
                    "color_afectado": color_pref,
                    "talle_pedido": talle,
                    "presupuesto_usuario": presupuesto,
                    "alternativas_mismo_talle": [
                        {
                            "id_producto": a["id_producto"],
                            "nombre": a["nombre"],
                            "color": a["color"],
                            "precio": a["precio"],
                            "stock": a["stock"],
                        }
                        for a in otros_sin_excluir[:3]
                    ],
                }

    viables_en_talle = [e for e in evaluados_talle if e.get("viable")]
    if viables_en_talle:
        descartados_color = [
            e for e in viables_en_talle if any(ev in e["color"].lower() for ev in colores_evitar_set)
        ]
        ids_desc_color = {e["id_producto"] for e in descartados_color}
        viables_por_color = [e for e in viables_en_talle if e["id_producto"] not in ids_desc_color]
        ya_mostrados = [e for e in viables_por_color if e["id_producto"] in excluidos_set]
        if ya_mostrados and len(ya_mostrados) == len(viables_por_color):
            return {
                "restriccion": "sin_mas_alternativas",
                "talle_pedido": talle,
                "presupuesto_usuario": presupuesto,
                "opciones_previas": [
                    {
                        "id_producto": x["id_producto"],
                        "nombre": x["nombre"],
                        "color": x["color"],
                        "precio": x["precio"],
                        "stock": x["stock"],
                    }
                    for x in ya_mostrados[:3]
                ],
            }
        if descartados_color:
            return {
                "restriccion": "color_descartado",
                "talle_pedido": talle,
                "presupuesto_usuario": presupuesto,
                "colores_descartados": colores_evitar_set,
                "opciones_disponibles_en_colores_descartados": [
                    {
                        "id_producto": x["id_producto"],
                        "nombre": x["nombre"],
                        "color": x["color"],
                        "precio": x["precio"],
                        "stock": x["stock"],
                    }
                    for x in descartados_color[:3]
                ],
            }

    excedidos_en_talle = sorted(
        [e for e in evaluados_talle if int(e["stock"]) > 0 and float(e["precio"]) > presupuesto],
        key=lambda x: float(x["precio"]),
    )
    if excedidos_en_talle:
        mas_barato = excedidos_en_talle[0]
        return {
            "restriccion": "presupuesto",
            "producto_afectado": mas_barato["id_producto"],
            "nombre_afectado": mas_barato["nombre"],
            "color_afectado": mas_barato["color"],
            "talle_pedido": talle,
            "precio_minimo_disponible": mas_barato["precio"],
            "presupuesto_usuario": presupuesto,
            "stock_disponible": mas_barato["stock"],
        }

    en_otros_talles = [
        f for f in todas_filas if int(f["stock"]) > 0 and float(f["precio"]) <= presupuesto
    ]
    return {
        "restriccion": "stock_talle",
        "talle_pedido": talle,
        "presupuesto_usuario": presupuesto,
        "opciones_otros_talles": [
            {"id_producto": f["id_producto"], "nombre": f["nombre"], "talle": f["talle"], "precio": f["precio"]}
            for f in en_otros_talles[:3]
        ],
    }


def nodo_fuera_de_dominio(state: State) -> dict:
    texto = (
        "Solo puedo asesorarte en la eleccion de vestuario y combinaciones de prendas para eventos. "
        "Si tenes un casamiento, coctel, graduacion u otra celebracion, indicame el evento, tu talle y presupuesto."
    )
    return {
        "accion": "fuera_de_dominio",
        "origen_respuesta": "regla_flujo",
        "recomendacion": None,
        "bloqueo": None,
        "messages": [AIMessage(content=texto)],
    }


def _normalizar_citas_guia(texto: str) -> str:
    return re.sub(r"\[?\b(?:gu[ií]a|GUIA)[\s\-]*0?([1-8])\b\]?", r"[GUIA-0\1]", texto)


def _validar_salida_rigurosa(
    texto: str,
    ids_permitidos: set[str],
    id_obligatorio: Optional[str],
    guias_permitidas: set[str],
    numeros_permitidos: set[int],
    colores_permitidos: set[str],
) -> bool:
    low = texto.lower()
    if any(mon in low for mon in ("euro", "eur", "usd", "dolar", "dólar")):
        return False
    if any(k in low for k in ("advertencia_prenda", "candidato_descartado", "id_producto", "json", "el usuario")):
        return False

    ids_en_texto = set(re.findall(r"\b[SCVPZA]-\d{3}\b", texto))
    if not ids_en_texto.issubset(ids_permitidos):
        return False
    if id_obligatorio and id_obligatorio not in ids_en_texto:
        return False

    guias_en_texto = set(re.findall(r"\bGUIA-\d{2}\b", texto))
    if not guias_en_texto.issubset(guias_permitidas):
        return False

    texto_sin_codigos = re.sub(r"\b(?:[SCVPZA]-\d{3}|GUIA-\d{2})\b", " ", texto)
    for m_num in re.finditer(r"\b(\d+(?:[\.,]\d+)?)\b", texto_sin_codigos):
        bruto = m_num.group(1).replace(",", ".")
        try:
            entero = int(round(float(bruto)))
        except ValueError:
            continue
        if entero >= 10 and entero not in numeros_permitidos:
            return False

    vocab_colores = {"azul", "negro", "gris", "verde", "bordo", "bordó", "beige", "celeste", "blanco", "blanca", "rojo"}
    for col in vocab_colores:
        if re.search(rf"\b{col}\b", low):
            canon = _canon_color(col)
            if canon not in colores_permitidos and col not in colores_permitidos:
                return False

    return True


def _extracto_explicacion_guia(guia: dict) -> str:
    texto = str(guia.get("texto") or "").strip()
    titulo = str(guia.get("titulo") or "").strip()
    if titulo and _sin_tildes(texto.lower()).startswith(_sin_tildes(titulo.lower())):
        texto = texto[len(titulo) :].lstrip(". :-")
    oraciones = [s.strip() for s in texto.split(".") if s.strip()]
    if not oraciones:
        return ""
    if len(oraciones) > 1 and len(oraciones[0]) < 95:
        return f"{oraciones[0]}. {oraciones[1]}."
    return f"{oraciones[0]}."


def _texto_respaldo_recomendacion(
    reco: dict, guias: list[dict], prefs: dict, advertencia: Optional[str]
) -> str:
    p = reco["principal"]
    comp = reco.get("complemento")
    propias = reco.get("prendas_propias") or []
    citas = " ".join(f"[{g['guia_id']}]" for g in guias[:2])
    extracto_guia = _extracto_explicacion_guia(guias[0]) if guias else ""

    lineas = []
    if propias:
        lineas.append(f"Partiendo de tu prenda propia ({', '.join(propias)}), te propongo del catalogo:")
    else:
        lineas.append("Sin prendas propias declaradas, te propongo del catalogo:")

    lineas.append(
        f"- {p['id_producto']}: {p['nombre']} (color {p['color']}, material {p['material']}, "
        f"talle {p['talle']}, stock verificado: {p['stock']} unidades, precio: ${p['precio']:.0f})."
    )
    if comp:
        lineas.append(
            f"- Complemento: {comp['id_producto']} ({comp['nombre']}, talle {comp['talle']}, "
            f"stock: {comp['stock']} unidades, precio: ${comp['precio']:.0f})."
        )

    lineas.append(
        f"- Total a comprar: ${reco['total']:.0f} dentro de tu presupuesto de ${reco['presupuesto']:.0f} "
        f"(te quedan ${reco['restante']:.0f} disponibles)."
    )
    if reco.get("descartado_top"):
        d = reco["descartado_top"]
        lineas.append(
            f"- Descarte por inventario: el candidato {d['id_producto']} ({d['nombre']}) figuraba primero por similitud, "
            f"pero esta {d['estado']} en talle {p['talle']}."
        )
    if extracto_guia:
        lineas.append(f"Por que funciona: {extracto_guia} {citas}".strip())
    if advertencia:
        lineas.append(f"Nota sobre tu prenda: {advertencia}")
    return "\n".join(lineas)


def _texto_respaldo_bloqueo(bloqueo: dict) -> str:
    tipo_r = bloqueo.get("restriccion")
    if tipo_r == "stock":
        alts = bloqueo.get("alternativas_mismo_talle") or []
        alt_txt = ""
        if alts:
            partes = [
                f"{a['id_producto']} ({a['nombre']}, color {a['color']}, ${a['precio']:.0f}, stock {a['stock']} u.)"
                for a in alts
            ]
            alt_txt = f" En tu mismo talle {bloqueo['talle_pedido']} y dentro del presupuesto tenes disponible: {'; '.join(partes)}."
        talles_disp = bloqueo.get("talles_disponibles_mismo_producto") or []
        talle_txt = f" El {bloqueo['producto_afectado']} solo tiene stock en talle {', '.join(talles_disp)}." if talles_disp else ""
        return (
            f"El producto {bloqueo['producto_afectado']} ({bloqueo['nombre_afectado']}) en talle "
            f"{bloqueo['talle_pedido']} esta agotado (stock 0).{alt_txt}{talle_txt} "
            "¿Aceptas cambiar de color/modelo en tu talle o prefieres evaluar otro talle?"
        )

    if tipo_r == "presupuesto":
        extra = bloqueo.get("opcion_mas_economica_otro_color")
        extra_txt = ""
        if extra:
            extra_txt = (
                f" En otro color dentro del mismo talle {bloqueo['talle_pedido']}, la opcion mas economica con stock "
                f"es {extra['id_producto']} ({extra['nombre']}, color {extra['color']}) a ${extra['precio']:.0f} ({extra['stock']} u.)."
            )
        sugerencia_monto = extra["precio"] if (extra and extra["precio"] < bloqueo["precio_minimo_disponible"]) else bloqueo["precio_minimo_disponible"]
        if sugerencia_monto < bloqueo["precio_minimo_disponible"]:
            sug_txt = f"por ejemplo a ${sugerencia_monto:.0f} o ${bloqueo['precio_minimo_disponible']:.0f}"
        else:
            sug_txt = f"por ejemplo a ${bloqueo['precio_minimo_disponible']:.0f}"
        return (
            f"Ninguna opcion disponible en talle {bloqueo['talle_pedido']} entra en el presupuesto maximo "
            f"de ${bloqueo['presupuesto_usuario']:.0f}. La restriccion que bloquea la busqueda es el presupuesto: "
            f"{bloqueo['producto_afectado']} ({bloqueo['nombre_afectado']}) tiene stock ({bloqueo['stock_disponible']} u.) "
            f"pero cuesta ${bloqueo['precio_minimo_disponible']:.0f}.{extra_txt} "
            f"¿Aceptarias subir el presupuesto ({sug_txt})?"
        )

    if tipo_r == "sin_mas_en_color":
        alts = bloqueo.get("alternativas_mismo_talle") or []
        alt_txt = ""
        if alts:
            partes = [
                f"{a['id_producto']} ({a['nombre']}, color {a['color']}, ${a['precio']:.0f}, stock {a['stock']} u.)"
                for a in alts
            ]
            alt_txt = (
                f" En otros colores dentro de tu talle {bloqueo['talle_pedido']} y presupuesto de "
                f"${bloqueo['presupuesto_usuario']:.0f} tenes disponible: {'; '.join(partes)}."
            )
        if bloqueo.get("producto_afectado"):
            encabezado = (
                f"Ya te mostre la unica opcion disponible en color {bloqueo['color_afectado']} en talle "
                f"{bloqueo['talle_pedido']} ({bloqueo['producto_afectado']} - {bloqueo['nombre_afectado']}, "
                f"${bloqueo['precio_afectado']:.0f})."
            )
        else:
            encabezado = (
                f"No hay opciones disponibles en color {bloqueo.get('color_afectado')} en talle "
                f"{bloqueo['talle_pedido']} dentro de ${bloqueo['presupuesto_usuario']:.0f}."
            )
        return f"{encabezado}{alt_txt} ¿Aceptas ver una alternativa en otro color?"

    if tipo_r == "sin_mas_alternativas":
        previas = bloqueo.get("opciones_previas") or []
        prev_txt = (
            " Ya evaluamos todas las opciones viables en este talle y presupuesto: "
            + "; ".join(
                f"{o['id_producto']} ({o['nombre']}, color {o['color']}, ${o['precio']:.0f})"
                for o in previas
            )
            + "."
            if previas
            else ""
        )
        return (
            f"No quedan mas alternativas nuevas en talle {bloqueo.get('talle_pedido')} dentro de "
            f"${bloqueo.get('presupuesto_usuario', 0):.0f}.{prev_txt} "
            "¿Queres volver a elegir alguna de las opciones anteriores o ajustar tu presupuesto/color?"
        )

    if tipo_r == "color_descartado":
        ops_c = bloqueo.get("opciones_disponibles_en_colores_descartados") or []
        ops_txt = (
            " Las unicas opciones con stock en tu presupuesto corresponden a los colores que pediste evitar: "
            + "; ".join(
                f"{o['id_producto']} ({o['nombre']}, color {o['color']}, ${o['precio']:.0f})"
                for o in ops_c
            )
            + "."
            if ops_c
            else ""
        )
        return (
            f"Con la restriccion de colores descartados no quedan prendas viables en talle "
            f"{bloqueo.get('talle_pedido')} dentro de ${bloqueo.get('presupuesto_usuario', 0):.0f}.{ops_txt} "
            "¿Aceptarias reconsiderar alguno de esos colores o ampliar el presupuesto?"
        )

    opciones = bloqueo.get("opciones_otros_talles") or []
    op_txt = (
        " En otros talles hay stock en: "
        + ", ".join(f"{o['id_producto']} (talle {o['talle']}, ${o['precio']:.0f})" for o in opciones)
        + "."
        if opciones
        else ""
    )
    return (
        f"No hay stock disponible en talle {bloqueo.get('talle_pedido')} dentro del presupuesto de "
        f"${bloqueo.get('presupuesto_usuario', 0):.0f}.{op_txt} ¿Que cambio aceptarias realizar (talle, prenda o presupuesto)?"
    )


def nodo_generar_respuesta(state: State) -> dict:
    accion = state.get("accion")
    guias = state.get("guias") or []
    prefs = state.get("preferencias") or {}
    advertencia = state.get("advertencia_propia")

    if accion == "evidencia_insuficiente":
        max_sim = state.get("max_score_guia", 0.0)
        detalle_sim = (
            f" (similitud maxima en guias: {max_sim:.2f}, inferior al umbral de 0.50)"
            if prefs.get("evento") != "no_soportado"
            else ""
        )
        texto = (
            f"No contamos con guias de estilo ni prendas en el catalogo para esa ocasion o actividad{detalle_sim}. "
            "Nuestro catalogo cubre vestuario para eventos sociales y laborales como casamientos, cocteles, "
            "graduaciones, cenas formales y cumpleanos."
        )
        return {"messages": [AIMessage(content=texto)], "origen_respuesta": "regla_flujo"}

    if accion == "preguntar_datos":
        faltantes = []
        if not prefs.get("evento") or prefs.get("evento") == "indefinido":
            faltantes.append("el tipo de evento (por ejemplo casamiento de noche, casamiento de dia o coctel)")
        if not prefs.get("prenda_buscada"):
            faltantes.append("que prenda buscas (saco, vestido, camisa, pantalon)")
        if not prefs.get("talle"):
            faltantes.append("tu talle (S, M, L, XL o XXL)")
        if not prefs.get("presupuesto"):
            faltantes.append("tu presupuesto maximo")

        lista_txt = ", ".join(faltantes[:-1]) + f" y {faltantes[-1]}" if len(faltantes) > 1 else faltantes[0]
        texto = (
            f"Antes de recomendarte productos y verificar disponibilidad real en el inventario, "
            f"necesito que me indiques {lista_txt}. Tambien podes contarme si ya tenes alguna prenda propia para combinar."
        )
        return {"messages": [AIMessage(content=texto)], "origen_respuesta": "regla_flujo"}

    guias_ids = {g["guia_id"] for g in guias}

    if accion == "recomendar":
        reco = state["recomendacion"]
        p = reco["principal"]
        comp = reco.get("complemento")
        ids_validos = {p["id_producto"]}
        numeros_validos = {
            int(round(p["precio"])),
            int(round(p["stock"])),
            int(round(reco["total"])),
            int(round(reco["presupuesto"])),
            int(round(reco["restante"])),
        }
        colores_validos = {_canon_color(c) for c in p["color"].lower().split()}
        for pr in reco.get("prendas_propias") or []:
            for tok in pr.lower().split():
                colores_validos.add(_canon_color(tok))
        for g in guias[:2]:
            for tok in re.findall(r"[a-záéíóúñ]+", g["texto"].lower()):
                colores_validos.add(_canon_color(tok))
        if comp:
            ids_validos.add(comp["id_producto"])
            numeros_validos.update({int(round(comp["precio"])), int(round(comp["stock"]))})
            colores_validos.update(_canon_color(c) for c in comp["color"].lower().split())
        if reco.get("descartado_top"):
            ids_validos.add(reco["descartado_top"]["id_producto"])
            numeros_validos.add(int(round(reco["descartado_top"]["precio"])))

        propias_lista = reco.get("prendas_propias") or []
        resumen_hechos = [
            f"Evento: {str(prefs.get('evento') or '').replace('_', ' ')}",
            f"Prendas propias del cliente: {', '.join(propias_lista) if propias_lista else 'ninguna declarada'}",
            (
                f"Producto del catalogo recomendado: {p['id_producto']} - {p['nombre']} "
                f"(color {p['color']}, material {p['material']}, talle {p['talle']}, "
                f"stock {p['stock']} unidades, precio ${int(round(p['precio']))})"
            ),
        ]
        if comp:
            resumen_hechos.append(
                f"Complemento del catalogo: {comp['id_producto']} - {comp['nombre']} "
                f"(talle {comp['talle']}, stock {comp['stock']} unidades, precio ${int(round(comp['precio']))})"
            )
        resumen_hechos.append(
            f"Total a comprar: ${int(round(reco['total']))} sobre presupuesto de ${int(round(reco['presupuesto']))} "
            f"(sobran ${int(round(reco['restante']))})"
        )
        for g in guias[:2]:
            resumen_hechos.append(f"Guia [{g['guia_id']}]: {_extracto_explicacion_guia(g)}")
        if reco.get("descartado_top"):
            d = reco["descartado_top"]
            resumen_hechos.append(
                f"Nota de inventario: {d['id_producto']} ({d['nombre']}) quedo descartado por estar {d['estado']} en talle {p['talle']}."
            )
        if advertencia:
            resumen_hechos.append(f"Advertencia sobre prenda propia: {advertencia}")

        linea_extra_prompt = (
            "\n- Menciona brevemente la nota de inventario o advertencia incluida en los datos."
            if (reco.get("descartado_top") or advertencia)
            else ""
        )
        sys_msg = SystemMessage(
            content=(
                "Sos un asesor de vestuario cercano en espanol. Hablale directamente al cliente en segunda persona (tu/vos), "
                "sin escribir nunca 'el usuario' ni 'JSON'. Usa UNICAMENTE los datos verificados y precios con signo $ (nunca euros).\n"
                "Redacta en 3 a 5 lineas claras incluyendo:\n"
                "- Distincion entre tus prendas propias (si declaraste) y el producto del catalogo.\n"
                f"- Codigo {p['id_producto']}, talle {p['talle']}, stock ({p['stock']} unidades) y precio (${int(round(p['precio']))}).\n"
                f"- Por que combina con el evento y tus preferencias citando [{guias[0]['guia_id'] if guias else 'GUIA-01'}]."
                f"{linea_extra_prompt}"
            )
        )
        llm_ok = state.get("llm_disponible", True)
        try:
            r = llm.invoke([sys_msg, HumanMessage(content="\n".join(resumen_hechos))])
            texto = _normalizar_citas_guia(r.content.strip())
            llm_ok = True
        except Exception:
            texto = ""
            llm_ok = False

        texto_norm = _sin_tildes(texto.lower())
        propias_req = reco.get("prendas_propias") or []
        propias_ok = (not propias_req) or any(
            _sin_tildes(pal) in texto_norm
            for pal in ("propia", "tuya", "tuyo", "ya ten", *(pr.split()[0] for pr in propias_req))
        )
        cita_ok = bool(re.findall(r"\bGUIA-\d{2}\b", texto)) if guias else True
        adv_ok = (not advertencia) or ("beige" in texto_norm or "claro" in texto_norm)
        talle_ok = bool(
            re.search(rf"\b(?:talle|talla|en)\s*:?\s*['\"]?{re.escape(p['talle'])}\b", texto, re.IGNORECASE)
        )
        precio_int = int(round(p["precio"]))
        precio_ok = bool(re.search(rf"(?:\$\s*{precio_int}\b|\b{precio_int}\s*pesos\b)", texto, re.IGNORECASE))
        comp_ok = (not comp) or (
            comp["id_producto"] in texto
            and bool(
                re.search(
                    rf"(?:\$\s*{int(round(comp['precio']))}\b|\b{int(round(comp['precio']))}\s*pesos\b)",
                    texto,
                    re.IGNORECASE,
                )
            )
        )

        origen = "llm"
        if (
            not texto
            or not _validar_salida_rigurosa(texto, ids_validos, p["id_producto"], guias_ids, numeros_validos, colores_validos)
            or not propias_ok
            or not cita_ok
            or not adv_ok
            or not talle_ok
            or not precio_ok
            or not comp_ok
        ):
            texto = _texto_respaldo_recomendacion(reco, guias, prefs, advertencia)
            origen = "respaldo_determinista"

        return {
            "messages": [AIMessage(content=texto)],
            "origen_respuesta": origen,
            "llm_disponible": llm_ok,
        }

    bloqueo = state.get("bloqueo") or {}
    ids_bloq = {bloqueo["producto_afectado"]} if bloqueo.get("producto_afectado") else set()
    numeros_bloq = {
        int(round(v))
        for v in bloqueo.values()
        if isinstance(v, (int, float))
    }
    colores_bloq = set()
    if bloqueo.get("color_afectado"):
        colores_bloq.update(_canon_color(c) for c in bloqueo["color_afectado"].lower().split())
    if prefs.get("color_preferido"):
        colores_bloq.update(_canon_color(c) for c in prefs["color_preferido"].lower().split())
    for c_ev in bloqueo.get("colores_descartados") or []:
        colores_bloq.update(_canon_color(c) for c in str(c_ev).lower().split())

    listas_extra = (
        (bloqueo.get("alternativas_mismo_talle") or [])
        + (bloqueo.get("opciones_otros_talles") or [])
        + (bloqueo.get("opciones_previas") or [])
        + (bloqueo.get("opciones_disponibles_en_colores_descartados") or [])
    )
    if bloqueo.get("opcion_mas_economica_otro_color"):
        listas_extra.append(bloqueo["opcion_mas_economica_otro_color"])
    for item_alt in listas_extra:
        if item_alt.get("id_producto"):
            ids_bloq.add(item_alt["id_producto"])
        if item_alt.get("color"):
            colores_bloq.update(_canon_color(c) for c in item_alt["color"].lower().split())
        for val in item_alt.values():
            if isinstance(val, (int, float)):
                numeros_bloq.add(int(round(val)))

    resumen_bloq = [f"Motivo del bloqueo: {bloqueo.get('restriccion')}"]
    if bloqueo.get("producto_afectado"):
        resumen_bloq.append(
            f"Producto afectado: {bloqueo['producto_afectado']} ({bloqueo.get('nombre_afectado', '')}), talle {bloqueo.get('talle_pedido')}"
        )
    if bloqueo.get("precio_minimo_disponible") is not None:
        resumen_bloq.append(
            f"Precio minimo con stock: ${int(round(bloqueo['precio_minimo_disponible']))} (stock {bloqueo.get('stock_disponible')} u.) vs presupuesto de ${int(round(bloqueo.get('presupuesto_usuario', 0)))}"
        )
    if bloqueo.get("alternativas_mismo_talle"):
        alts_s = "; ".join(
            f"{a['id_producto']} ({a['nombre']}, color {a['color']}, ${int(round(a['precio']))}, stock {a['stock']} u.)"
            for a in bloqueo["alternativas_mismo_talle"]
        )
        resumen_bloq.append(f"Alternativas viables en talle {bloqueo.get('talle_pedido')}: {alts_s}")
    if bloqueo.get("opcion_mas_economica_otro_color"):
        ex = bloqueo["opcion_mas_economica_otro_color"]
        resumen_bloq.append(
            f"Opcion mas economica en otro color: {ex['id_producto']} ({ex['nombre']}, color {ex['color']}, ${int(round(ex['precio']))}, stock {ex['stock']} u.)"
        )
    if bloqueo.get("talles_disponibles_mismo_producto"):
        resumen_bloq.append(
            f"Otros talles con stock del mismo producto: {', '.join(bloqueo['talles_disponibles_mismo_producto'])}"
        )
    if bloqueo.get("opciones_otros_talles"):
        ots = "; ".join(
            f"{o['id_producto']} (talle {o['talle']}, ${int(round(o['precio']))})"
            for o in bloqueo["opciones_otros_talles"]
        )
        resumen_bloq.append(f"Opciones en otros talles: {ots}")
    if bloqueo.get("opciones_previas"):
        ops_p = "; ".join(
            f"{o['id_producto']} ({o['nombre']}, color {o['color']}, ${int(round(o['precio']))})"
            for o in bloqueo["opciones_previas"]
        )
        resumen_bloq.append(f"Opciones ya mostradas: {ops_p}")
    if bloqueo.get("opciones_disponibles_en_colores_descartados"):
        ops_d = "; ".join(
            f"{o['id_producto']} ({o['nombre']}, color {o['color']}, ${int(round(o['precio']))})"
            for o in bloqueo["opciones_disponibles_en_colores_descartados"]
        )
        resumen_bloq.append(f"Opciones con stock en colores descartados: {ops_d}")

    sys_bloq = SystemMessage(
        content=(
            "Sos un asesor de vestuario cercano en espanol. Hablale directamente al cliente en segunda persona (tu/vos), "
            "sin escribir nunca 'el usuario' ni 'JSON'. Explica brevemente por que ninguna opcion cumple todas las "
            "restricciones usando UNICAMENTE los datos verificados y precios con signo $ (nunca euros ni colores inventados). "
            "Menciona el codigo del producto afectado si existe, explica la restriccion (stock agotado, presupuesto, color o alternativas agotadas), "
            "nombra las opciones reales disponibles si figuran, y termina con una pregunta preguntando que cambio aceptaria."
        )
    )
    llm_ok = state.get("llm_disponible", True)
    try:
        r = llm.invoke([sys_bloq, HumanMessage(content="\n".join(resumen_bloq))])
        texto = _normalizar_citas_guia(r.content.strip())
        llm_ok = True
    except Exception:
        texto = ""
        llm_ok = False

    tipo_bloq = bloqueo.get("restriccion")
    low_txt = _sin_tildes(texto.lower())
    if tipo_bloq == "stock":
        motivo_ok = any(k in low_txt for k in ("agotad", "sin stock", "stock 0"))
    elif tipo_bloq == "sin_mas_alternativas":
        motivo_ok = any(k in low_txt for k in ("alternativa", "opcion", "mostrad"))
    elif tipo_bloq == "color_descartado" or tipo_bloq == "sin_mas_en_color":
        motivo_ok = "color" in low_txt
    else:
        motivo_ok = "presupuesto" in low_txt

    origen = "llm"
    if (
        not texto
        or not _validar_salida_rigurosa(
            texto,
            ids_bloq,
            bloqueo.get("producto_afectado"),
            guias_ids,
            numeros_bloq,
            colores_bloq,
        )
        or not motivo_ok
        or "?" not in texto
    ):
        texto = _texto_respaldo_bloqueo(bloqueo)
        origen = "respaldo_determinista"

    return {
        "messages": [AIMessage(content=texto)],
        "origen_respuesta": origen,
        "llm_disponible": llm_ok,
    }


def _construir_grafo():
    builder = StateGraph(State)
    builder.add_node("extraer", nodo_extraer)
    builder.add_node("fuera_de_dominio", nodo_fuera_de_dominio)
    builder.add_node("agente_tools", nodo_agente_tools)
    builder.add_node("tools", ToolNode(tools=tools))
    builder.add_node("evaluar_decision", nodo_evaluar_decision)
    builder.add_node("generar_respuesta", nodo_generar_respuesta)

    builder.add_edge(START, "extraer")
    builder.add_conditional_edges(
        "extraer",
        enrutar_inicio,
        {
            "fuera_de_dominio": "fuera_de_dominio",
            "agente_tools": "agente_tools",
        },
    )
    builder.add_conditional_edges(
        "agente_tools",
        enrutar_post_agente,
        {
            "tools": "tools",
            "evaluar_decision": "evaluar_decision",
        },
    )
    builder.add_conditional_edges(
        "tools",
        enrutar_post_tools,
        {
            "agente_tools": "agente_tools",
            "evaluar_decision": "evaluar_decision",
        },
    )
    builder.add_edge("evaluar_decision", "generar_respuesta")
    builder.add_edge("generar_respuesta", END)
    builder.add_edge("fuera_de_dominio", END)

    return builder.compile(checkpointer=InMemorySaver())


class AgenteVestuarioWrapper:
    def __init__(self) -> None:
        self._graph = _construir_grafo()

    def invoke(self, entrada: dict, config: Optional[dict] = None) -> dict:
        cfg = config or {"configurable": {"thread_id": f"sesion-{uuid.uuid4().hex[:8]}"}}
        return self._graph.invoke(entrada, config=cfg)

    def get_state(self, config: dict):
        return self._graph.get_state(config)


agente_vestuario = AgenteVestuarioWrapper()