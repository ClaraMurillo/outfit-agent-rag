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


def _normalizar_texto_basico(texto: str) -> dict:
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

    m_propia = re.search(
        r"(?:ya tengo|tengo|cuento con|con mi)\s+(?:un |una |unos |unas )?((?:pantal[oó]n|camisa|saco|zapatos|vestido)\s+[a-záéíóúñ]+(?:\s+de\s+vestir)?)",
        low,
    )
    if m_propia:
        out["prenda_propia"] = m_propia.group(1).strip()

    texto_trabajo = low.replace(out.get("prenda_propia", "___"), " ")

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

    m_talle = re.search(r"\btalle\s*(xxl|xl|s|m|l)\b", low) or re.search(r"\bsoy\s*(xxl|xl|s|m|l)\b", low)
    if m_talle:
        out["talle"] = m_talle.group(1).upper()

    m_pres = (
        re.search(
            r"(?:presupuesto(?:\s+m[aá]ximo)?(?:\s+es)?(?:\s+de)?|hasta|bajo(?:\s+el\s+presupuesto)?\s+a|subo(?:\s+el\s+presupuesto)?\s+a)\s*\$?\s*(\d+(?:[\.,]\d+)?)",
            low,
        )
        or re.search(r"\$\s*(\d+(?:[\.,]\d+)?)", low)
    )
    if m_pres:
        val_str = m_pres.group(1).replace(".", "").replace(",", ".")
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
    heuristica = _normalizar_texto_basico(ultimo_msg)

    prefs = dict(state.get("preferencias") or {})
    extraido_llm: dict = {}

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

    intencion = heuristica.get("intencion") or extraido_llm.get("intencion") or "buscar"

    for campo in ("evento", "estacion", "prenda_buscada", "complemento", "talle", "presupuesto"):
        nuevo_val = heuristica.get(campo)
        if nuevo_val is None and campo == "evento":
            cand_ev = extraido_llm.get("evento")
            if cand_ev and cand_ev not in ("indefinido",):
                nuevo_val = cand_ev
        if campo == "evento" and prefs.get("evento") and prefs["evento"] != "indefinido" and nuevo_val == "indefinido":
            continue
        if nuevo_val is not None:
            prefs[campo] = nuevo_val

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
    nueva_propia = heuristica.get("prenda_propia")
    if nueva_propia and nueva_propia not in propias:
        propias.append(nueva_propia)

    excluidos = list(state.get("excluidos") or [])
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
    try:
        respuesta = llm_con_tools.invoke(entrada_llm)
    except Exception:
        respuesta = AIMessage(content="")

    decididas = list(state.get("tools_decididas_llm") or [])
    for tc in getattr(respuesta, "tool_calls", []) or []:
        nombre_t = tc.get("name")
        if nombre_t and nombre_t not in decididas:
            decididas.append(nombre_t)

    return {
        "messages": [respuesta],
        "pasos_agente": int(state.get("pasos_agente", 0)) + 1,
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
                filas_talle = cand_sql
        except json.JSONDecodeError:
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

    bloqueo = _diagnosticar_restriccion(tipo, talle, presupuesto, color_pref, evaluados)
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
    tipo: str, talle: str, presupuesto: float, color_pref: str, evaluados_talle: list[dict]
) -> dict:
    todas_filas = consultar_sqlite(tipo_prenda=tipo, presupuesto_maximo=0.0)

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
    if any(k in low for k in ("advertencia_prenda", "candidato_descartado", "id_producto")):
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


def _texto_respaldo_recomendacion(
    reco: dict, guias: list[dict], prefs: dict, advertencia: Optional[str]
) -> str:
    p = reco["principal"]
    comp = reco.get("complemento")
    propias = reco.get("prendas_propias") or []
    citas = " ".join(f"[{g['guia_id']}]" for g in guias[:2])
    extracto_guia = guias[0]["texto"].split(".")[0] + "." if guias else ""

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
        return (
            f"Ninguna opcion disponible en talle {bloqueo['talle_pedido']} entra en el presupuesto maximo "
            f"de ${bloqueo['presupuesto_usuario']:.0f}. La restriccion que bloquea la busqueda es el presupuesto: "
            f"{bloqueo['producto_afectado']} ({bloqueo['nombre_afectado']}) tiene stock ({bloqueo['stock_disponible']} u.) "
            f"pero cuesta ${bloqueo['precio_minimo_disponible']:.0f}.{extra_txt} "
            f"¿Aceptarias subir el presupuesto (por ejemplo a ${sugerencia_monto:.0f} o ${bloqueo['precio_minimo_disponible']:.0f})?"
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
        return {"messages": [AIMessage(content=texto)]}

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
        return {"messages": [AIMessage(content=texto)]}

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

        hechos = {
            "evento": prefs.get("evento"),
            "prendas_propias_usuario": reco.get("prendas_propias") or [],
            "producto_catalogo": {
                "id_producto": p["id_producto"],
                "nombre": p["nombre"],
                "color": p["color"],
                "material": p["material"],
                "talle": p["talle"],
                "stock": p["stock"],
                "precio": int(p["precio"]),
            },
            "complemento_catalogo": comp,
            "total_pesos": int(reco["total"]),
            "presupuesto_pesos": int(reco["presupuesto"]),
            "margen_restante_pesos": int(reco["restante"]),
            "guias_respaldo": [{"codigo": g["guia_id"], "regla": g["texto"]} for g in guias[:2]],
        }
        if reco.get("descartado_top"):
            hechos["candidato_descartado_por_stock"] = reco["descartado_top"]
        if advertencia:
            hechos["advertencia_prenda_propia"] = advertencia

        sys_msg = SystemMessage(
            content=(
                "Sos un asesor de vestuario rioplatense. Redacta la recomendacion en espanol usando SOLO los datos del JSON y signos $ (nunca euros).\n"
                "Inclui obligatoriamente:\n"
                "- Qué prenda es propia del usuario (si tiene) y qué producto es del catalogo.\n"
                f"- El codigo exacto {p['id_producto']}, talle {p['talle']}, stock ({p['stock']} unidades) y precio (${int(p['precio'])}).\n"
                f"- Por qué ese color y tela sirven para el evento citando [{guias[0]['guia_id'] if guias else 'GUIA-01'}].\n"
                "- Si en el JSON figura alguna advertencia o candidato descartado por stock, mencionalo sin nombrar claves internas ni inventar otros codigos o precios."
            )
        )
        try:
            r = llm.invoke([sys_msg, HumanMessage(content=json.dumps(hechos, ensure_ascii=False))])
            texto = _normalizar_citas_guia(r.content.strip())
        except Exception:
            texto = ""

        propias_req = reco.get("prendas_propias") or []
        propias_ok = (not propias_req) or any(
            pal in texto.lower()
            for pal in ("propia", "tuya", "tuyo", "ya ten", *(pr.split()[0] for pr in propias_req))
        )
        cita_ok = bool(re.findall(r"\bGUIA-\d{2}\b", texto)) if guias else True
        adv_ok = (not advertencia) or ("beige" in texto.lower() or "claro" in texto.lower())
        talle_ok = bool(re.search(rf"\btalle\s+{re.escape(p['talle'])}\b", texto, re.IGNORECASE))

        if (
            not texto
            or not _validar_salida_rigurosa(texto, ids_validos, p["id_producto"], guias_ids, numeros_validos, colores_validos)
            or not propias_ok
            or not cita_ok
            or not adv_ok
            or not talle_ok
        ):
            texto = _texto_respaldo_recomendacion(reco, guias, prefs, advertencia)

        return {"messages": [AIMessage(content=texto)]}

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

    listas_extra = (bloqueo.get("alternativas_mismo_talle") or []) + (bloqueo.get("opciones_otros_talles") or [])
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

    sys_bloq = SystemMessage(
        content=(
            "Sos un asesor de vestuario. Explica brevemente en espanol por que ninguna opcion cumple todas las "
            "restricciones usando UNICAMENTE los datos del JSON y pesos con signo $ (nunca euros, ni colores o talles que no figuren en el JSON). "
            "Menciona el codigo del producto afectado, la restriccion (stock o presupuesto), las opciones reales del JSON si existen, "
            "y termina con una pregunta preguntando qué cambio acepta el usuario."
        )
    )
    try:
        r = llm.invoke([sys_bloq, HumanMessage(content=json.dumps(bloqueo, ensure_ascii=False))])
        texto = _normalizar_citas_guia(r.content.strip())
    except Exception:
        texto = ""

    palabra_clave_bloq = "agotado" if bloqueo.get("restriccion") == "stock" else "presupuesto"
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
        or palabra_clave_bloq not in texto.lower()
        or "?" not in texto
    ):
        texto = _texto_respaldo_bloqueo(bloqueo)

    return {"messages": [AIMessage(content=texto)]}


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