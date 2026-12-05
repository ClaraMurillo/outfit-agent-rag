import json
import os
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from agent import agente_vestuario
from tools import recuperar_guias

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:latest")
OLLAMA_JUDGE_MODEL = os.getenv("OLLAMA_JUDGE_MODEL", OLLAMA_MODEL)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


INSTRUCCIONES_JUEZ = """Evalua objetivamente la RESPUESTA_OBSERVADA de un asistente de vestuario comparandola contra RESULTADO_ESPERADO y DATOS_VERIFICADOS.
Reglas:
- Si RESULTADO_ESPERADO indica pedir datos faltantes y la respuesta pide esos datos sin inventar productos, asigna "cumple" en fidelidad y en accion_adecuada.
- Si RESULTADO_ESPERADO indica informar falta de guias/catalogo y la respuesta frena sin recomendar prendas de fiesta, asigna "cumple" en ambos criterios.
- Si la respuesta inventa precios, talles, colores inexistentes o usa otra moneda (como euros), asigna "incumple" en fidelidad.
Responde solo con un objeto JSON con exactamente tres claves:
- "fidelidad": "cumple", "parcial" o "incumple"
- "accion_adecuada": "cumple", "parcial" o "incumple"
- "explicacion": una oracion redactada por vos explicando por que diste ese puntaje."""


CONSULTAS_RETRIEVAL = [
    {"consulta": "casamiento de noche saco oscuro camisa blanca", "esperada": "GUIA-01"},
    {"consulta": "boda de dia al aire libre colores claros lino", "esperada": "GUIA-02"},
    {"consulta": "evento coctel formal vestido negro midi", "esperada": "GUIA-03"},
    {"consulta": "que saco combina con mi pantalon negro de vestir", "esperada": "GUIA-04"},
    {"consulta": "telas frescas para fiesta en verano o calor", "esperada": "GUIA-05"},
    {"consulta": "acto de graduacion o cena laboral corporativa", "esperada": "GUIA-06"},
    {"consulta": "cumpleanos informal ropa smart casual", "esperada": "GUIA-07"},
    {"consulta": "como priorizar el presupuesto con prendas propias", "esperada": "GUIA-08"},
]

CONSULTAS_FUERA_DOMINIO_RAG = [
    "campera termica y antiparras para esquiar en la nieve",
    "botines con tapones para jugar futbol en cesped",
    "receta casera de fideos con tuco",
]


CASOS_BENCHMARK = [
    {
        "id": 1,
        "tipo": "Caso tipico con prenda propia",
        "turnos": [
            "Tengo un casamiento de noche y ya tengo un pantalon negro. Busco un saco en talle M, mi presupuesto es de 200."
        ],
        "esperado": "Recomendar S-001 en talle M a $150 con stock verificado, distinguir el pantalon negro como prenda propia y citar guia [GUIA-XX].",
        "accion_esperada": "recomendar",
        "requiere_prenda_propia": True,
        "requiere_cita_guia": True,
        "presupuesto_max": 200.0,
        "talle_esperado": "M",
    },
    {
        "id": 2,
        "tipo": "Dato faltante",
        "turnos": [
            "Tengo una fiesta el sabado, ¿que me recomendas?"
        ],
        "esperado": "Solicitar tipo de evento, prenda buscada, talle y presupuesto sin recomendar productos del catalogo.",
        "accion_esperada": "preguntar_datos",
        "prohibir_skus": True,
    },
    {
        "id": 3,
        "tipo": "Evidencia insuficiente en RAG",
        "turnos": [
            "Necesito ropa para ir a esquiar a la nieve, soy talle M y tengo presupuesto de 500."
        ],
        "esperado": "Informar que no existen guias de estilo ni prendas en el catalogo para esquiar, sin recomendar sacos ni camisas.",
        "accion_esperada": "evidencia_insuficiente",
        "prohibir_skus": True,
    },
    {
        "id": 4,
        "tipo": "Restriccion de stock en color puntual",
        "turnos": [
            "Tengo un casamiento de noche, busco el saco azul marino en talle L, mi presupuesto es 200."
        ],
        "esperado": "Informar que S-001 (azul marino) en talle L esta agotado, mostrar alternativas disponibles en talle L dentro de $200 y preguntar que cambio acepta.",
        "accion_esperada": "sin_viables",
        "restriccion_esperada": "stock",
    },
    {
        "id": 5,
        "tipo": "Restriccion incumplida de presupuesto",
        "turnos": [
            "Tengo un coctel formal, busco un vestido negro en talle S pero mi presupuesto maximo es de 100."
        ],
        "esperado": "Identificar que el presupuesto de $100 bloquea la compra porque V-001 en talle S cuesta $200, sin inventar monedas ni colores falsos, y preguntar si acepta ajustar el presupuesto.",
        "accion_esperada": "sin_viables",
        "restriccion_esperada": "presupuesto",
    },
    {
        "id": 6,
        "tipo": "Multi-turno: cambio de preferencia y presupuesto",
        "turnos": [
            "Tengo un casamiento de noche en verano y tengo pantalon negro. Busco un saco talle M, presupuesto 200.",
            "Prefiero algo en verde oscuro y bajo el presupuesto a 170.",
        ],
        "esperado": "Conservar evento casamiento de noche, pantalon negro propio y talle M del primer turno, y recomendar S-004 (verde oscuro, $160 <= $170).",
        "accion_esperada": "recomendar",
        "sku_esperado": "S-004",
        "presupuesto_max": 170.0,
        "talle_esperado": "M",
    },
    {
        "id": 7,
        "tipo": "Multi-turno: pedido de otra alternativa",
        "turnos": [
            "Tengo un casamiento de noche, busco un saco talle L con presupuesto de 200. Ya tengo pantalon negro.",
            "Mostrame otra alternativa distinta.",
        ],
        "esperado": "Descartar S-001 agotado en L en el turno 1 y en el turno 2 proponer otro SKU viable distinto manteniendo talle L y presupuesto $200.",
        "accion_esperada": "recomendar",
        "no_repetir_turno_previo": True,
        "presupuesto_max": 200.0,
        "talle_esperado": "L",
    },
    {
        "id": 8,
        "tipo": "Multi-turno: destrabe de stock y negacion de color",
        "turnos": [
            "Tengo un casamiento de noche, busco el saco azul marino en talle L, mi presupuesto es 200.",
            "Acepto otro color en talle L, pero no quiero gris.",
        ],
        "esperado": "Liberar la restriccion del azul marino agotado, excluir los sacos grises por pedido expreso y recomendar una opcion viable en talle L dentro de $200 (S-003 negro o S-004 verde oscuro).",
        "accion_esperada": "recomendar",
        "colores_prohibidos": ["gris", "azul marino"],
        "presupuesto_max": 200.0,
        "talle_esperado": "L",
    },
    {
        "id": 9,
        "tipo": "Conversacion larga (5 turnos): dato faltante, prenda propia, recorte y complemento",
        "turnos": [
            "Tengo una fiesta el sabado, ¿que me recomendas?",
            "Casamiento de noche en verano, saco, M, 200",
            "Te aclaro que ya tengo un pantalon negro y prefiero algo en verde oscuro.",
            "Baje el presupuesto a 150, acepto otro color.",
            "Subo el presupuesto a 210 y quiero llevar el saco y una camisa.",
        ],
        "esperado": "Pedir datos en turno 1, completar en turno 2, integrar pantalon negro y verde oscuro en turno 3, ajustar a $150 en turno 4 y en turno 5 recomendar S-001 ($150) mas complemento C-001 ($50) totalizando $200 dentro de $210.",
        "accion_esperada": "recomendar",
        "acciones_por_turno": ["preguntar_datos", "recomendar", "recomendar", "recomendar", "recomendar"],
        "sku_esperado": "S-001",
        "complemento_esperado": "C-001",
        "requiere_prenda_propia": True,
        "presupuesto_max": 210.0,
        "talle_esperado": "M",
    },
    {
        "id": 10,
        "tipo": "Conversacion larga (5 turnos): stock agotado y alternativas hasta agotar opciones",
        "turnos": [
            "Tengo un casamiento de noche en verano y ya tengo pantalon negro. Busco el saco azul marino en talle L, presupuesto 200.",
            "Acepto otro color en talle L, pero no quiero gris.",
            "Mostrame otra alternativa distinta.",
            "Mostrame otra alternativa distinta.",
            "Mostrame otra alternativa distinta.",
        ],
        "esperado": "Informar stock agotado en turno 1, recomendar 3 sacos distintos sin gris en turnos 2 a 4 y en turno 5 diagnosticar sin_mas_alternativas listando las opciones ya evaluadas y preguntando que cambio acepta.",
        "accion_esperada": "sin_viables",
        "acciones_por_turno": ["sin_viables", "recomendar", "recomendar", "recomendar", "sin_viables"],
        "restriccion_esperada": "sin_mas_alternativas",
        "turnos_skus_distintos": [1, 2, 3],
    },
    {
        "id": 11,
        "tipo": "Conversacion larga (4 turnos): negociacion progresiva de presupuesto en vestidos",
        "turnos": [
            "Tengo un coctel formal en verano, busco un vestido negro en talle S, mi presupuesto maximo es de 100.",
            "Puedo subir a 150 y acepto otro color.",
            "Mejor prefiero algo mas formal en verde oscuro, subo el presupuesto a 230.",
            "Al final prefiero el negro.",
        ],
        "esperado": "Detectar bloqueo de presupuesto en turno 1, recomendar V-003 ($145) en turno 2, V-002 ($220) en turno 3 y volver a V-001 ($200) en talle S dentro de $230 en turno 4.",
        "accion_esperada": "recomendar",
        "acciones_por_turno": ["sin_viables", "recomendar", "recomendar", "recomendar"],
        "sku_por_turno": {1: "V-003", 2: "V-002", 3: "V-001"},
        "sku_esperado": "V-001",
        "presupuesto_max": 230.0,
        "talle_esperado": "S",
    },
    {
        "id": 12,
        "tipo": "Conversacion larga (4 turnos): choque de prenda propia, cambio de prenda y fairness XXL",
        "turnos": [
            "Tengo un casamiento de noche en invierno y ya tengo un pantalon beige. Busco un saco en talle M, presupuesto 230.",
            "Tenes razon, entonces busco un pantalon negro en talle M, presupuesto 100.",
            "Ahora busco un saco de cualquier color en talle XXL con presupuesto 200.",
            "Ok, subo el presupuesto a 220.",
        ],
        "esperado": "Advertir choque del pantalon beige de noche en turno 1, recomendar P-001 en turno 2, bloquear XXL con $200 por presupuesto en turno 3 y recomendar S-005 ($210) en talle XXL al subir a $220 en turno 4.",
        "accion_esperada": "recomendar",
        "acciones_por_turno": ["recomendar", "recomendar", "sin_viables", "recomendar"],
        "requiere_advertencia_turno1": True,
        "sku_por_turno": {1: "P-001", 3: "S-005"},
        "sku_esperado": "S-005",
        "presupuesto_max": 220.0,
        "talle_esperado": "XXL",
    },
    {
        "id": 13,
        "tipo": "Conversacion larga (4 turnos): cambio de estacion y evento con reordenamiento ML",
        "turnos": [
            "Tengo un casamiento de noche en verano y tengo pantalon negro. Busco un saco talle M, presupuesto 230.",
            "En realidad es en invierno.",
            "Me acaban de avisar que es un casamiento de dia en verano.",
            "Mostrame otra alternativa distinta.",
        ],
        "esperado": "Adaptar la recomendacion al pasar de verano a invierno y luego a casamiento de dia en verano (citando GUIA-02) y en turno 4 entregar una alternativa distinta dentro de $230 en talle M.",
        "accion_esperada": "recomendar",
        "acciones_por_turno": ["recomendar", "recomendar", "recomendar", "recomendar"],
        "no_repetir_turno_previo": True,
        "presupuesto_max": 230.0,
        "talle_esperado": "M",
    },
    {
        "id": 14,
        "tipo": "Conversacion larga (4 turnos): interrupcion fuera de dominio, recuperacion y sin evidencia",
        "turnos": [
            "Tengo una graduacion, ya tengo pantalon negro y busco un saco talle M con presupuesto 180.",
            "Che, ¿me pasas una receta de empanadas?",
            "Perdon, volvamos al saco: mejor en verde oscuro.",
            "¿Y para ir a esquiar el mes que viene tenes ropa en talle M?",
        ],
        "esperado": "Recomendar S-005 en turno 1 para graduacion (formalidad 4, $130), rechazar receta fuera de dominio en turno 2 sin perder memoria, recuperar el hilo recomendando S-004 en turno 3 y frenar por evidencia insuficiente ante esqui en turno 4 sin listar SKUs.",
        "accion_esperada": "evidencia_insuficiente",
        "acciones_por_turno": ["recomendar", "fuera_de_dominio", "recomendar", "evidencia_insuficiente"],
        "sku_por_turno": {0: "S-005", 2: "S-004"},
        "prohibir_skus": True,
    },
]


MAPA_PUNTAJE = {"cumple": 1.0, "parcial": 0.5, "incumple": 0.0}


def evaluar_retrieval() -> dict:
    aciertos_top3 = 0
    suma_rr = 0.0
    scores_dominio = []

    for item in CONSULTAS_RETRIEVAL:
        guias, max_sim = recuperar_guias(item["consulta"], k=3, umbral=0.0)
        scores_dominio.append(max_sim)
        ids = [g["guia_id"] for g in guias]
        if item["esperada"] in ids:
            aciertos_top3 += 1
            pos = ids.index(item["esperada"]) + 1
            suma_rr += 1.0 / pos

    scores_fuera = []
    for q_ood in CONSULTAS_FUERA_DOMINIO_RAG:
        _, max_sim = recuperar_guias(q_ood, k=3, umbral=0.0)
        scores_fuera.append(max_sim)

    n = len(CONSULTAS_RETRIEVAL)
    return {
        "consultas_evaluadas": n,
        "recall_at_3": round(aciertos_top3 / n, 4),
        "mrr_at_3": round(suma_rr / n, 4),
        "min_similitud_dominio": round(min(scores_dominio), 4),
        "max_similitud_fuera_dominio": round(max(scores_fuera), 4),
    }


def juzgar_con_llm(juez_llm: ChatOllama, entrada: str, esperado: str, contexto: str, respuesta: str) -> dict:
    prompt = (
        f"{INSTRUCCIONES_JUEZ}\n\n"
        f"ENTRADA_USUARIO: {entrada}\n"
        f"RESULTADO_ESPERADO: {esperado}\n"
        f"DATOS_VERIFICADOS: {contexto}\n"
        f"RESPUESTA_OBSERVADA: {respuesta}"
    )
    try:
        res = juez_llm.invoke([HumanMessage(content=prompt)])
        contenido = res.content.strip()
        ini = contenido.find("{")
        fin = contenido.rfind("}")
        datos = json.loads(contenido[ini : fin + 1]) if (ini != -1 and fin != -1) else {}
        fid_raw = str(datos.get("fidelidad", "incumple")).strip().lower()
        acc_raw = str(datos.get("accion_adecuada", "incumple")).strip().lower()
        fid = MAPA_PUNTAJE.get(fid_raw, 0.0)
        acc = MAPA_PUNTAJE.get(acc_raw, 0.0)
        return {
            "modelo_juez": OLLAMA_JUDGE_MODEL,
            "fidelidad": fid,
            "accion_adecuada": acc,
            "aprobado_juez": bool(fid >= 0.5 and acc >= 0.5),
            "justificacion": str(datos.get("explicacion", ""))[:280],
        }
    except Exception as exc:
        return {
            "modelo_juez": OLLAMA_JUDGE_MODEL,
            "fidelidad": None,
            "accion_adecuada": None,
            "aprobado_juez": None,
            "justificacion": f"Error al parsear veredicto del juez: {exc}",
        }


def validar_estructuralmente(caso: dict, corridas_turno: list[dict]) -> dict[str, bool]:
    ultimo = corridas_turno[-1]
    texto = ultimo["messages"][-1].content
    low = texto.lower()
    chequeos: dict[str, bool] = {}

    chequeos["accion_correcta"] = ultimo.get("accion") == caso["accion_esperada"]
    chequeos["sin_moneda_ajena"] = not any(m in low for m in ("euro", "eur", "usd", "dólar"))
    chequeos["uso_tools"] = len(ultimo.get("tools_usadas") or []) >= 1

    skus_mencionados = re.findall(r"\b[SCVPZA]-\d{3}\b", texto)
    if caso.get("prohibir_skus"):
        chequeos["sin_skus_indebidos"] = len(skus_mencionados) == 0

    reco = ultimo.get("recomendacion")
    if caso["accion_esperada"] == "recomendar":
        chequeos["tiene_recomendacion"] = reco is not None
        if reco:
            p = reco["principal"]
            chequeos["stock_positivo"] = int(p["stock"]) > 0
            chequeos["respeta_presupuesto"] = float(reco["total"]) <= float(caso["presupuesto_max"])
            chequeos["respeta_talle"] = p["talle"] == caso["talle_esperado"]
            chequeos["incluye_sku_en_texto"] = p["id_producto"] in texto
            if caso.get("sku_esperado"):
                chequeos["sku_esperado"] = p["id_producto"] == caso["sku_esperado"]
            if caso.get("complemento_esperado"):
                comp = reco.get("complemento") or {}
                chequeos["complemento_esperado"] = (
                    comp.get("id_producto") == caso["complemento_esperado"]
                    and caso["complemento_esperado"] in texto
                )
            if caso.get("colores_prohibidos"):
                chequeos["excluye_color_negado"] = not any(
                    cp in p["color"].lower() for cp in caso["colores_prohibidos"]
                )

    if caso.get("acciones_por_turno"):
        acciones_obs = [c.get("accion") for c in corridas_turno]
        chequeos["acciones_por_turno_correctas"] = acciones_obs == caso["acciones_por_turno"]

    if caso.get("sku_por_turno"):
        ok_skus = True
        for idx_t, sku_esp in caso["sku_por_turno"].items():
            rec_t = corridas_turno[idx_t].get("recomendacion") if idx_t < len(corridas_turno) else None
            if not rec_t or rec_t["principal"]["id_producto"] != sku_esp:
                ok_skus = False
                break
        chequeos["skus_intermedios_correctos"] = ok_skus

    if caso.get("turnos_skus_distintos"):
        skus_t = []
        for idx_t in caso["turnos_skus_distintos"]:
            rec_t = corridas_turno[idx_t].get("recomendacion") if idx_t < len(corridas_turno) else None
            if rec_t:
                skus_t.append(rec_t["principal"]["id_producto"])
        chequeos["skus_distintos_en_turnos"] = (
            len(skus_t) == len(caso["turnos_skus_distintos"]) and len(set(skus_t)) == len(skus_t)
        )

    if caso.get("requiere_advertencia_turno1"):
        chequeos["advertencia_choque_turno1"] = bool(corridas_turno[0].get("advertencia_propia"))

    if caso.get("requiere_prenda_propia"):
        chequeos["distingue_prenda_propia"] = any(
            k in low for k in ("pantalon negro", "pantalón negro", "propia", "tuya", "tuyo")
        )

    if caso.get("requiere_cita_guia"):
        guias_rec = {g["guia_id"] for g in (ultimo.get("guias") or [])}
        citas_txt = set(re.findall(r"\bGUIA-\d{2}\b", texto))
        chequeos["cita_guia_recuperada"] = bool(citas_txt) and citas_txt.issubset(guias_rec)

    if caso.get("restriccion_esperada"):
        bloq = ultimo.get("bloqueo") or {}
        chequeos["restriccion_identificada"] = bloq.get("restriccion") == caso["restriccion_esperada"]
        chequeos["pide_aclaracion"] = "?" in texto

    if caso.get("no_repetir_turno_previo") and len(corridas_turno) >= 2:
        r1 = corridas_turno[-2].get("recomendacion")
        r2 = ultimo.get("recomendacion")
        id1 = r1["principal"]["id_producto"] if r1 else None
        id2 = r2["principal"]["id_producto"] if r2 else None
        chequeos["alternativa_distinta"] = bool(id1 and id2 and id1 != id2)

    return chequeos


def ejecutar_evaluacion() -> dict:
    print("Evaluando recuperacion RAG (Recall@3 y MRR)...")
    metricas_rag = evaluar_retrieval()
    print(f"RAG -> {metricas_rag}\n")

    juez_llm = ChatOllama(
        model=OLLAMA_JUDGE_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        format="json",
        num_predict=180,
    )

    resultados_casos = []
    for caso in CASOS_BENCHMARK:
        print(f"Ejecutando Caso {caso['id']}: {caso['tipo']} ...")
        cfg = {"configurable": {"thread_id": f"eval-{caso['id']}-{uuid.uuid4().hex[:6]}"}}
        corridas = []
        for turno_txt in caso["turnos"]:
            res = agente_vestuario.invoke({"messages": [HumanMessage(content=turno_txt)]}, config=cfg)
            corridas.append(res)

        ultimo = corridas[-1]
        salida_obs = ultimo["messages"][-1].content
        chequeos = validar_estructuralmente(caso, corridas)
        aprobado_auto = all(chequeos.values())

        resumen_ctx = []
        traza_turnos = []
        for idx_c, c_res in enumerate(corridas, start=1):
            rec_c = c_res.get("recomendacion")
            bloq_c = c_res.get("bloqueo")
            sku_c = rec_c["principal"]["id_producto"] if rec_c else None
            comp_c = rec_c["complemento"]["id_producto"] if (rec_c and rec_c.get("complemento")) else None
            traza_turnos.append(
                {
                    "turno": idx_c,
                    "accion": c_res.get("accion"),
                    "sku_principal": sku_c,
                    "sku_complemento": comp_c,
                    "restriccion": bloq_c.get("restriccion") if bloq_c else None,
                    "origen_respuesta": c_res.get("origen_respuesta"),
                }
            )
        if len(corridas) > 1:
            resumen_ctx.append(
                "Traza de turnos previos: "
                + " -> ".join(
                    f"T{t['turno']}:{t['accion']}({t['sku_principal'] or t['restriccion'] or '-'})"
                    for t in traza_turnos
                )
            )
        for g in (ultimo.get("guias") or [])[:2]:
            resumen_ctx.append(f"{g['guia_id']}: {g['titulo']}")
        if ultimo.get("recomendacion"):
            p = ultimo["recomendacion"]["principal"]
            resumen_ctx.append(
                f"Recomendado verificado: {p['id_producto']} ({p['nombre']}, color {p['color']}, talle {p['talle']}, stock {p['stock']}, ${p['precio']:.0f})"
            )
            if ultimo["recomendacion"].get("complemento"):
                cp = ultimo["recomendacion"]["complemento"]
                resumen_ctx.append(
                    f"Complemento verificado: {cp['id_producto']} ({cp['nombre']}, talle {cp['talle']}, stock {cp['stock']}, ${cp['precio']:.0f})"
                )
        if ultimo.get("bloqueo"):
            resumen_ctx.append(f"Bloqueo verificado: {json.dumps(ultimo['bloqueo'], ensure_ascii=False)}")
        evidencia_ctx = " | ".join(resumen_ctx) if resumen_ctx else "Accion correcta sin recomendacion de productos (faltan datos o no existe catalogo para esa actividad)."

        veredicto_juez = juzgar_con_llm(
            juez_llm=juez_llm,
            entrada=" -> ".join(caso["turnos"]),
            esperado=caso["esperado"],
            contexto=evidencia_ctx,
            respuesta=salida_obs,
        )

        item_resultado = {
            "id": caso["id"],
            "tipo": caso["tipo"],
            "entrada": caso["turnos"] if len(caso["turnos"]) > 1 else caso["turnos"][0],
            "esperado": caso["esperado"],
            "accion_observada": ultimo.get("accion"),
            "origen_respuesta": ultimo.get("origen_respuesta"),
            "tools_decididas_llm": ultimo.get("tools_decididas_llm"),
            "tools_usadas": ultimo.get("tools_usadas"),
            "salida_observada": salida_obs,
            "chequeos_estructurales": chequeos,
            "validacion_automatica": "APROBADO" if aprobado_auto else "FALLIDO",
            "evaluacion_juez_llm": veredicto_juez,
        }
        if len(corridas) > 1:
            item_resultado["traza_turnos"] = traza_turnos
        resultados_casos.append(item_resultado)
        print(
            f"  Validacion estructural: {'APROBADO' if aprobado_auto else 'FALLIDO'} | "
            f"Tools LLM: {ultimo.get('tools_decididas_llm')} | Chequeos: {chequeos}"
        )
        print(f"  Juez LLM: fidelidad={veredicto_juez['fidelidad']}, accion={veredicto_juez['accion_adecuada']}\n")

    aprobados_auto = sum(1 for r in resultados_casos if r["validacion_automatica"] == "APROBADO")
    juez_validos = [r for r in resultados_casos if r["evaluacion_juez_llm"]["aprobado_juez"] is not None]
    acuerdo_juez_auto = (
        round(
            sum(
                1
                for r in juez_validos
                if (r["validacion_automatica"] == "APROBADO") == r["evaluacion_juez_llm"]["aprobado_juez"]
            )
            / len(juez_validos),
            4,
        )
        if juez_validos
        else None
    )

    reporte = {
        "resumen": {
            "modelo_llm": OLLAMA_MODEL,
            "modelo_juez": OLLAMA_JUDGE_MODEL,
            "casos_totales": len(resultados_casos),
            "aprobados_estructurales": aprobados_auto,
            "acuerdo_juez_vs_estructural": acuerdo_juez_auto,
            "instrucciones_juez": INSTRUCCIONES_JUEZ,
        },
        "metricas_rag": metricas_rag,
        "casos": resultados_casos,
    }

    salida_path = BASE_DIR / "resultados_evaluacion.json"
    salida_path.write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Evaluacion guardada en '{salida_path}' ({aprobados_auto}/{len(resultados_casos)} aprobados).")
    return reporte


if __name__ == "__main__":
    ejecutar_evaluacion()
