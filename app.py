import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from agent import agente_vestuario

st.set_page_config(page_title="Asistente de Vestuario", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "catalogo.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
EXT_PATH = BASE_DIR / "resultados_extension.json"
METRICS_ML_PATH = DATA_DIR / "metricas_ml.json"

SILUETAS_SVG = {
    "saco": "M30 10 L42 6 L50 34 L58 6 L70 10 L86 20 L93 72 L81 74 L78 42 L77 94 L23 94 L22 42 L19 74 L7 72 L14 20 Z",
    "camisa": "M34 8 L44 6 Q50 14 56 6 L66 8 L86 20 L92 48 L80 51 L76 34 L76 94 L24 94 L24 34 L20 51 L8 48 L14 20 Z",
    "pantalon": "M26 6 L74 6 L80 94 L58 94 L50 34 L42 94 L20 94 Z",
    "vestido": "M36 8 L45 14 L55 14 L64 8 L72 24 L64 42 L82 94 L18 94 L36 42 L28 24 Z",
    "zapatos": "M8 62 Q10 46 32 48 L52 53 Q84 56 92 66 L92 74 L8 74 Z",
    "corbata": "M44 8 L56 8 L53 20 L58 78 L50 92 L42 78 L47 20 Z",
}

MAPA_HEX = {
    "azul marino": "#1F2A44",
    "azul": "#2B4C7E",
    "negro": "#1A191E",
    "gris oscuro": "#3A3D42",
    "gris": "#8A8F99",
    "verde oscuro": "#1E3B2F",
    "bordo": "#5A1A2A",
    "beige": "#C9B48F",
    "blanca": "#F2F0EA",
    "celeste": "#8BB8D6",
}

CASOS_DEMO = [
    (
        "Caso exitoso (boda noche)",
        "Tengo un casamiento de noche y ya tengo un pantalon negro. Busco un saco en talle M, mi presupuesto es de 200.",
    ),
    (
        "Dato faltante",
        "Tengo una fiesta el sabado, ¿que me recomendas?",
    ),
    (
        "Stock agotado (talle L)",
        "Tengo un casamiento de noche, busco el saco azul marino en talle L, mi presupuesto es 200.",
    ),
    (
        "Presupuesto insuficiente",
        "Tengo un coctel formal, busco un vestido negro en talle S pero mi presupuesto maximo es de 100.",
    ),
    (
        "Fuera de catalogo (esqui)",
        "Necesito ropa para ir a esquiar a la nieve, soy talle M y tengo presupuesto de 500.",
    ),
]


def _svg_prenda(tipo: str, color_nombre: str, alto: int = 92) -> str:
    path_d = SILUETAS_SVG.get(tipo, SILUETAS_SVG["saco"])
    hex_col = "#4B2C63"
    low = (color_nombre or "").lower()
    for clave, h in MAPA_HEX.items():
        if clave in low:
            hex_col = h
            break
    borde = "#999999" if hex_col == "#F2F0EA" else "rgba(255,255,255,0.28)"
    return (
        f'<svg viewBox="0 0 100 100" width="{alto}" height="{alto}" style="display:block;margin:0 auto;">'
        f'<path d="{path_d}" fill="{hex_col}" stroke="{borde}" stroke-width="2"/></svg>'
    )


def _tipo_desde_texto(descripcion: str) -> str:
    low = descripcion.lower()
    for t in ("pantalon", "pantalón", "camisa", "zapatos", "vestido", "saco", "corbata"):
        if t in low:
            return "pantalon" if t == "pantalón" else t
    return "pantalon"


def _tarjeta_html(origen: str, titulo: str, subtitulo: str, tipo: str, color: str, extra: str = "") -> str:
    es_propia = origen == "TUYO"
    borde_css = "2px dashed #2F6E79" if es_propia else "2px solid #4B2C63"
    tag_bg = "transparent" if es_propia else "#4B2C63"
    tag_col = "#2F6E79" if es_propia else "#FFFFFF"
    tag_borde = "1px dashed #2F6E79" if es_propia else "none"
    svg = _svg_prenda(tipo, color)
    return (
        f'<div style="border:{borde_css};border-radius:10px;padding:14px;background:rgba(128,128,128,0.05);height:100%;">'
        f'<div style="margin-bottom:8px;">{svg}</div>'
        f'<span style="display:inline-block;font-size:11px;font-weight:600;padding:3px 7px;border-radius:4px;'
        f'background:{tag_bg};color:{tag_col};border:{tag_borde};letter-spacing:0.04em;">{origen}</span>'
        f'<div style="font-weight:600;font-size:15px;margin-top:6px;">{titulo}</div>'
        f'<div style="font-size:13px;opacity:0.8;margin-top:2px;">{subtitulo}</div>'
        f'{f"<div style=font-size:12px;margin-top:6px;font-weight:500;>{extra}</div>" if extra else ""}'
        f"</div>"
    )


def _slopegraph_svg(candidatos: list[dict]) -> str:
    if not candidatos:
        return ""
    por_sem = sorted(candidatos, key=lambda x: x["similitud_semantica"], reverse=True)
    por_ml = sorted(candidatos, key=lambda x: (x["viable"], x["compat_score"]), reverse=True)
    pos_ml = {c["id_producto"]: i for i, c in enumerate(por_ml)}

    alto_fila = 38
    alto_total = len(por_sem) * alto_fila + 50
    partes = [
        f'<svg viewBox="0 0 720 {alto_total}" style="width:100%;max-width:760px;height:auto;font-family:sans-serif;">',
        '<text x="10" y="22" font-size="12" font-weight="700" fill="#67626F">SIMILITUD SEMANTICA (RAG)</text>',
        '<text x="710" y="22" font-size="12" font-weight="700" fill="#67626F" text-anchor="end">COMPATIBILIDAD ML + STOCK</text>',
    ]
    for i, item in enumerate(por_sem):
        y1 = 52 + i * alto_fila
        j = pos_ml[item["id_producto"]]
        y2 = 52 + j * alto_fila
        color_linea = "#2F7A45" if item["viable"] else "#B4362A"
        dash = "" if item["viable"] else 'stroke-dasharray="5 4"'
        partes.append(
            f'<line x1="210" y1="{y1 - 4}" x2="510" y2="{y2 - 4}" stroke="{color_linea}" stroke-width="2" {dash}/>'
        )
        partes.append(
            f'<text x="10" y="{y1}" font-size="13" fill="currentColor">{i + 1}. {item["id_producto"]} ({item["color"]})</text>'
        )
        partes.append(
            f'<text x="200" y="{y1}" font-size="12" fill="#67626F" text-anchor="end">{item["similitud_semantica"]:.2f}</text>'
        )

    for j, item in enumerate(por_ml):
        y2 = 52 + j * alto_fila
        etiqueta_est = "ok" if item["viable"] else item["estado"]
        partes.append(
            f'<text x="520" y="{y2}" font-size="12" fill="#67626F">{item["compat_score"]:.2f}</text>'
        )
        partes.append(
            f'<text x="710" y="{y2}" font-size="13" fill="currentColor" text-anchor="end">{j + 1}. {item["id_producto"]} [{etiqueta_est}]</text>'
        )

    partes.append("</svg>")
    return "".join(partes)


def _ejecutar_mensaje(texto_usuario: str) -> None:
    st.session_state.messages.append({"role": "user", "content": texto_usuario})
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    try:
        resultado = agente_vestuario.invoke(
            {"messages": [HumanMessage(content=texto_usuario)]},
            config=cfg,
        )
        respuesta_bot = resultado["messages"][-1].content
        st.session_state.ultimo_resultado = resultado
        st.session_state.error_app = None
        st.session_state.messages.append({"role": "assistant", "content": respuesta_bot})
    except Exception as exc:
        st.session_state.error_app = str(exc)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"No se pudo procesar la consulta: {exc}",
            }
        )


if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ultimo_resultado" not in st.session_state:
    st.session_state.ultimo_resultado = {}
if "mensaje_pendiente" not in st.session_state:
    st.session_state.mensaje_pendiente = None
if "error_app" not in st.session_state:
    st.session_state.error_app = None

with st.sidebar:
    st.header("Contexto de la sesion")
    if st.button("Nueva conversacion", use_container_width=True):
        st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.ultimo_resultado = {}
        st.rerun()

    res_actual = st.session_state.ultimo_resultado
    prefs = res_actual.get("preferencias") or {}
    propias = res_actual.get("prendas_propias") or []
    evitados = res_actual.get("colores_evitar") or []

    st.markdown(f"**Evento:** {str(prefs.get('evento') or '—').replace('_', ' ')}")
    st.markdown(f"**Estacion:** {prefs.get('estacion') or '—'}")
    st.markdown(f"**Prenda buscada:** {prefs.get('prenda_buscada') or '—'}")
    st.markdown(f"**Talle:** {prefs.get('talle') or '—'}")
    pres = prefs.get("presupuesto")
    st.markdown(f"**Presupuesto:** ${pres:.0f}" if pres else "**Presupuesto:** —")
    st.markdown(f"**Color pedido:** {prefs.get('color_preferido') or '—'}")
    if evitados:
        st.markdown(f"**Colores descartados:** {', '.join(evitados)}")
    st.markdown("**Prendas propias:** " + (", ".join(propias) if propias else "ninguna"))

    st.divider()
    st.subheader("Casos rapidos de prueba")
    for etiqueta, prompt_demo in CASOS_DEMO:
        if st.button(etiqueta, use_container_width=True):
            st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.ultimo_resultado = {}
            st.session_state.mensaje_pendiente = prompt_demo
            st.rerun()

if st.session_state.mensaje_pendiente:
    pend = st.session_state.mensaje_pendiente
    st.session_state.mensaje_pendiente = None
    with st.spinner("Consultando agente, RAG, SQLite y modelo de compatibilidad..."):
        _ejecutar_mensaje(pend)
    st.rerun()

st.title("Asistente Conversacional de Vestuario")
st.caption("Agente LangGraph + Tools RAG (ChromaDB) + Stock estructurado (SQLite) + Clasificador ML e indicadores de Fairness.")

if not DB_PATH.exists() or not CHROMA_DIR.exists():
    st.error(
        "Faltan los datos locales en `data/` (`catalogo.db` y `chroma_db`). "
        "Ejecuta primero `python init_db.py` antes de iniciar consultas."
    )
if st.session_state.error_app:
    st.error(st.session_state.error_app)
if st.session_state.ultimo_resultado.get("llm_disponible") is False:
    st.warning(
        "Ollama no respondio en el ultimo turno. El asistente completo el flujo con el respaldo determinista "
        "(verifica que `ollama serve` este activo en `http://localhost:11434`)."
    )

tab_chat, tab_reco, tab_rank, tab_estado = st.tabs(
    ["Chat", "Recomendacion Verificable", "Ranking, Explicabilidad y Fairness", "Estado { }"]
)

ultimo = st.session_state.ultimo_resultado

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    accion_actual = ultimo.get("accion")
    sugerencias = []
    if accion_actual == "recomendar":
        sugerencias = [
            "Mostrame otra alternativa distinta.",
            "Prefiero algo en verde oscuro y bajo el presupuesto a 170.",
        ]
    elif accion_actual == "sin_viables":
        bloq_act = ultimo.get("bloqueo") or {}
        if bloq_act.get("restriccion") == "stock":
            sugerencias = ["Acepto otro color en mi talle, pero no quiero gris."]
        elif bloq_act.get("restriccion") == "sin_mas_en_color":
            sugerencias = ["Acepto otro color en mi talle."]
        elif bloq_act.get("restriccion") == "presupuesto":
            monto_sug = int(bloq_act.get("precio_minimo_disponible", 200))
            sugerencias = [f"Subo el presupuesto a {monto_sug}."]

    if sugerencias:
        cols_sug = st.columns(len(sugerencias))
        for idx, texto_s in enumerate(sugerencias):
            if cols_sug[idx].button(texto_s, key=f"sug_{len(st.session_state.messages)}_{idx}"):
                st.session_state.mensaje_pendiente = texto_s
                st.rerun()

    if prompt := st.chat_input("Ej: Tengo un casamiento de noche y ya tengo pantalon negro. Busco saco talle M, presupuesto 200."):
        with st.spinner("Consultando agente, RAG, SQLite y modelo de compatibilidad..."):
            _ejecutar_mensaje(prompt)
        st.rerun()

with tab_reco:
    reco = ultimo.get("recomendacion")
    bloq = ultimo.get("bloqueo")
    guias = ultimo.get("guias") or []
    cands = ultimo.get("candidatos") or []

    if reco:
        p = reco["principal"]
        comp = reco.get("complemento")
        propias_u = reco.get("prendas_propias") or []

        st.subheader("Tu conjunto propuesto")
        tarjetas = [
            (
                "CATALOGO",
                f"{p['id_producto']} · {p['nombre']}",
                f"Color {p['color']} · {p['material']}",
                p["tipo"],
                p["color"],
                f"Talle {p['talle']} · Stock: {p['stock']} u. · ${p['precio']:.0f}",
            )
        ]
        if comp:
            tarjetas.append(
                (
                    "CATALOGO",
                    f"{comp['id_producto']} · {comp['nombre']}",
                    f"Color {comp['color']} · {comp['material']}",
                    comp["tipo"],
                    comp["color"],
                    f"Talle {comp['talle']} · Stock: {comp['stock']} u. · ${comp['precio']:.0f}",
                )
            )
        for pr_txt in propias_u:
            tarjetas.append(
                (
                    "TUYO",
                    pr_txt.capitalize(),
                    "Declarada en la conversacion",
                    _tipo_desde_texto(pr_txt),
                    pr_txt,
                    "$0 (prenda propia)",
                )
            )

        cols_look = st.columns(len(tarjetas))
        for col_ui, datos_t in zip(cols_look, tarjetas):
            col_ui.markdown(_tarjeta_html(*datos_t), unsafe_allow_html=True)

        st.divider()
        c_pres, c_comp = st.columns([1, 1.3])
        with c_pres:
            st.metric(
                "Total a comprar en catalogo",
                f"${reco['total']:.0f}",
                f"Sobran ${reco['restante']:.0f} de ${reco['presupuesto']:.0f}",
            )
            st.progress(min(float(reco["total"]) / max(float(reco["presupuesto"]), 1.0), 1.0))
            if ultimo.get("advertencia_propia"):
                st.warning(ultimo["advertencia_propia"])

        with c_comp:
            st.markdown("**Comparacion lado a lado**")
            alt_viable = next(
                (c for c in cands if c["elegible"] and c["id_producto"] != p["id_producto"]),
                None,
            )
            filas_comp = [
                {
                    "Rol": "Recomendada (1.ª ML)",
                    "ID": p["id_producto"],
                    "Prenda": p["nombre"],
                    "Precio": f"${p['precio']:.0f}",
                    "Stock": f"{p['stock']} u.",
                    "Score ML": p["compat_score"],
                }
            ]
            if alt_viable:
                filas_comp.append(
                    {
                        "Rol": "Siguiente viable",
                        "ID": alt_viable["id_producto"],
                        "Prenda": alt_viable["nombre"],
                        "Precio": f"${alt_viable['precio']:.0f}",
                        "Stock": f"{alt_viable['stock']} u.",
                        "Score ML": alt_viable["compat_score"],
                    }
                )
            if reco.get("descartado_top"):
                d_top = reco["descartado_top"]
                filas_comp.append(
                    {
                        "Rol": "1.ª por semantica (descartada)",
                        "ID": d_top["id_producto"],
                        "Prenda": d_top["nombre"],
                        "Precio": f"${d_top['precio']:.0f}",
                        "Stock": d_top["estado"],
                        "Score ML": "—",
                    }
                )
            st.dataframe(pd.DataFrame(filas_comp), use_container_width=True, hide_index=True)

        with st.expander("Ver consulta SQL y guias de estilo citadas"):
            if ultimo.get("consulta_sql"):
                st.code(ultimo["consulta_sql"], language="sql")
            for g in guias:
                st.markdown(f"- **[{g['guia_id']}] {g['titulo']}** (similitud `{g['similitud']}`): {g['texto']}")

    elif bloq:
        st.error(f"Sin combinacion viable · Restriccion principal detectada: **{bloq.get('restriccion')}**")
        st.markdown(ultimo["messages"][-1].content if ultimo.get("messages") else "")

        if cands:
            st.markdown("**Matriz de verificacion por prenda en el talle solicitado**")
            evento_act = (ultimo.get("preferencias") or {}).get("evento") or ""
            est_act = (ultimo.get("preferencias") or {}).get("estacion") or ""
            pres_act = float((ultimo.get("preferencias") or {}).get("presupuesto") or 0)
            matriz = []
            for c in cands:
                oc_ok = (not evento_act) or (evento_act in c["ocasiones"].split(","))
                temp_ok = (not est_act) or (c["temporada"] in ("todo_el_anio", est_act))
                st_ok = int(c["stock"]) > 0
                pr_ok = float(c["precio"]) <= pres_act
                matriz.append(
                    {
                        "ID": c["id_producto"],
                        "Prenda": f"{c['nombre']} ({c['color']})",
                        "Ocasion": "Cumple" if oc_ok else "No",
                        "Temporada": "Cumple" if temp_ok else f"Es de {c['temporada']}",
                        f"Stock talle {c['talle']}": f"{c['stock']} u." if st_ok else "Agotado (0)",
                        f"Hasta ${pres_act:.0f}": f"${c['precio']:.0f}" if pr_ok else f"Excede (${c['precio']:.0f})",
                    }
                )
            st.dataframe(pd.DataFrame(matriz), use_container_width=True, hide_index=True)
            if ultimo.get("consulta_sql"):
                st.code(ultimo["consulta_sql"], language="sql")
    else:
        st.info("Envia una consulta con datos completos desde la pestaña Chat (o usa un Caso rapido en la barra lateral) para inspeccionar la ficha verificable del conjunto.")

with tab_rank:
    st.subheader("1. Pipeline ejecutado en la consulta actual")
    pasos_pipe = [
        ("1. Extraccion", "Preferencias + memoria", f"Evento: {(ultimo.get('preferencias') or {}).get('evento') or '—'}"),
        ("2. Agente LLM", "Seleccion de @tools", ", ".join(ultimo.get("tools_decididas_llm") or []) or "sin invocacion"),
        ("3. ChromaDB RAG", "Guias y fichas", f"{len(ultimo.get('guias') or [])} guias recuperadas"),
        ("4. SQLite Stock", "Filtro estructurado", f"{len(ultimo.get('candidatos') or [])} filas en talle"),
        ("5. Modelo ML", "LogisticRegression", f"Accion: {ultimo.get('accion') or 'en espera'}"),
    ]
    cols_p = st.columns(len(pasos_pipe))
    for col_p, (etapa, sub, valor) in zip(cols_p, pasos_pipe):
        col_p.markdown(
            f'<div style="border-top:3px solid #4B2C63;padding:10px;background:rgba(128,128,128,0.05);border-radius:6px;">'
            f'<div style="font-size:11px;opacity:0.75;">{etapa}</div>'
            f'<div style="font-weight:600;font-size:14px;">{sub}</div>'
            f'<div style="font-size:12px;margin-top:4px;font-family:monospace;">{valor}</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    cands_r = ultimo.get("candidatos") or []
    if cands_r:
        st.subheader("2. Cambio de orden: Similitud Semantica vs Puntaje ML + Stock (consulta actual)")
        st.caption("Verde solido: disponible y dentro de presupuesto · Rojo punteado: agotado o fuera de presupuesto.")
        st.markdown(_slopegraph_svg(cands_r), unsafe_allow_html=True)

        elegido_r = (ultimo.get("recomendacion") or {}).get("principal") or cands_r[0]
        if elegido_r.get("aportes_ml"):
            st.markdown(f"**Aporte local de cada variable para `{elegido_r['id_producto']}` ({elegido_r['nombre']})**")
            df_ap = pd.DataFrame(
                [
                    {"Variable": k, "Aporte (log-odds)": v, "Valor feature": elegido_r.get("features_ml", {}).get(k)}
                    for k, v in elegido_r["aportes_ml"].items()
                ]
            ).set_index("Variable")
            st.bar_chart(df_ap[["Aporte (log-odds)"]])

    if EXT_PATH.exists():
        ext_data = json.loads(EXT_PATH.read_text(encoding="utf-8"))
        st.divider()
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.subheader("3. Benchmark global de Rankings")
            comp_r = ext_data["comparacion_rankings"]
            df_bench = pd.DataFrame(
                [
                    {
                        "Metodo": "Busqueda semantica pura (Chroma)",
                        "NDCG@3": comp_r["semantica_pura"]["ndcg_at_3"],
                        "1.º resultado viable": f"{comp_r['semantica_pura']['tasa_top1_viable'] * 100:.1f}%",
                    },
                    {
                        "Metodo": "Compatibilidad ML + filtro SQLite",
                        "NDCG@3": comp_r["compatibilidad_ml_con_stock"]["ndcg_at_3"],
                        "1.º resultado viable": f"{comp_r['compatibilidad_ml_con_stock']['tasa_top1_viable'] * 100:.1f}%",
                    },
                ]
            )
            st.dataframe(df_bench, use_container_width=True, hide_index=True)

            if METRICS_ML_PATH.exists():
                m_ml = json.loads(METRICS_ML_PATH.read_text(encoding="utf-8"))
                st.markdown(
                    f"**Clasificador ML (test):** Accuracy `{m_ml['accuracy_test']}` · "
                    f"F1 `{m_ml['f1_test']}` · ROC-AUC `{m_ml['roc_auc_test']}`"
                )
                df_imp = pd.DataFrame(
                    [
                        {
                            "Variable": k,
                            "Coeficiente estandarizado": v,
                            "Importancia por permutacion": m_ml.get("importancia_permutacion_roc_auc", {}).get(k, 0.0),
                        }
                        for k, v in m_ml["pesos_estandarizados"].items()
                    ]
                ).set_index("Variable")
                st.bar_chart(df_imp[["Coeficiente estandarizado"]])

        with col_g2:
            st.subheader("4. Analisis de Fairness por grupo de talle")
            fair = ext_data["fairness_talles"]
            filas_f = [
                {
                    "Grupo de talle": grp,
                    "Consultas": vals["consultas_evaluadas"],
                    "Con opcion viable": f"{vals['tasa_cobertura_viable'] * 100:.1f}%",
                    "Precio minimo medio": (
                        f"${vals['precio_promedio_minimo']:.2f}"
                        if vals.get("precio_promedio_minimo") is not None
                        else "—"
                    ),
                }
                for grp, vals in fair["resultados_por_grupo"].items()
            ]
            st.dataframe(pd.DataFrame(filas_f), use_container_width=True, hide_index=True)
            st.caption(
                f"Brecha de cobertura entre grupos (`fairlearn MetricFrame`): **{fair['brecha_cobertura_entre_grupos']}**. "
                f"{fair['conclusion']}"
            )

with tab_estado:
    st.subheader("Inspeccion del estado actual del grafo")
    st.json(
        {
            "thread_id": st.session_state.thread_id,
            "accion": ultimo.get("accion"),
            "origen_respuesta": ultimo.get("origen_respuesta"),
            "llm_disponible": ultimo.get("llm_disponible"),
            "tools_decididas_por_llm": ultimo.get("tools_decididas_llm"),
            "tools_ejecutadas": ultimo.get("tools_usadas"),
            "preferencias": ultimo.get("preferencias"),
            "prendas_propias": ultimo.get("prendas_propias"),
            "colores_evitar": ultimo.get("colores_evitar"),
            "excluidos": ultimo.get("excluidos"),
            "recomendacion": ultimo.get("recomendacion"),
            "bloqueo": ultimo.get("bloqueo"),
        }
    )
