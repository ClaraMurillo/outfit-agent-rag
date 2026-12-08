from concurrent.futures import ThreadPoolExecutor
import json
import sys
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent
from agent import (
    _detectar_choque_prenda_propia,
    _diagnosticar_restriccion,
    _extracto_explicacion_guia,
    _normalizar_texto_basico,
    _validar_salida_rigurosa,
    agente_vestuario,
    nodo_evaluar_decision,
)
from evaluacion import CASOS_BENCHMARK, validar_estructuralmente
from modelo_ml import puntuar_candidato
import tools as tools_mod
from tools import buscar_estilo, buscar_fichas_productos, consultar_sqlite, recuperar_guias


def test_umbral_rag_filtra_consulta_esqui():
    guias, max_sim = recuperar_guias("campera termica para ir a esquiar a la nieve", k=3)
    assert guias == []
    assert max_sim < 0.50


def test_rag_recupera_guia_casamiento_noche():
    guias, max_sim = recuperar_guias("casamiento de noche saco oscuro y pantalon negro", k=3)
    assert len(guias) >= 1
    ids = {g["guia_id"] for g in guias}
    assert "GUIA-01" in ids or "GUIA-04" in ids
    assert max_sim >= 0.50


def test_sqlite_distingue_agotado_y_viable():
    filas_l = consultar_sqlite(id_producto="S-001", talle="L", presupuesto_maximo=200.0)
    assert len(filas_l) == 1
    assert filas_l[0]["estado"] == "agotado"
    assert filas_l[0]["viable"] is False

    filas_m = consultar_sqlite(id_producto="S-001", talle="M", presupuesto_maximo=200.0)
    assert len(filas_m) == 1
    assert filas_m[0]["estado"] == "viable"
    assert filas_m[0]["viable"] is True


def test_modelo_ml_asigna_mayor_puntaje_a_opcion_compatible():
    saco_noche = consultar_sqlite(id_producto="S-001", talle="M", presupuesto_maximo=200.0)[0]
    saco_playa = consultar_sqlite(id_producto="S-007", talle="M", presupuesto_maximo=200.0)[0]
    pedido = {
        "evento": "casamiento_noche",
        "estacion": "verano",
        "presupuesto": 200.0,
        "prendas_propias": ["pantalon negro"],
    }
    p_bueno = puntuar_candidato(saco_noche, pedido, sem_score=0.65)
    p_malo = puntuar_candidato(saco_playa, pedido, sem_score=0.45)
    assert p_bueno["compat_score"] > p_malo["compat_score"]
    assert "coincide_ocasion" in p_bueno["aportes"]


def test_normalizador_extrae_prenda_propia_talle_y_presupuesto():
    datos = _normalizar_texto_basico(
        "Tengo un casamiento de noche y ya tengo un pantalon negro. Busco un saco en talle M, mi presupuesto es de 200."
    )
    assert datos["evento"] == "casamiento_noche"
    assert datos["prenda_propia"] == "pantalon negro"
    assert datos["prenda_buscada"] == "saco"
    assert datos["talle"] == "M"
    assert datos["presupuesto"] == 200.0


def test_normalizador_detecta_negacion_color_y_liberacion():
    datos = _normalizar_texto_basico("Acepto otro color en talle L, pero no quiero gris.")
    assert datos.get("liberar_color") is True
    assert datos.get("colores_evitar") == ["gris"]
    assert "color_preferido" not in datos


def test_advertencia_choque_prenda_propia_beige_de_noche():
    adv = _detectar_choque_prenda_propia({"evento": "casamiento_noche"}, ["pantalon beige"])
    assert adv is not None
    assert "GUIA-04" in adv


def test_validador_rechaza_euros_y_colores_inventados():
    ok = _validar_salida_rigurosa(
        "El vestido V-001 negro cuesta $200 y supera tu presupuesto de $100.",
        ids_permitidos={"V-001"},
        id_obligatorio="V-001",
        guias_permitidas={"GUIA-03"},
        numeros_permitidos={100, 200},
        colores_permitidos={"negro"},
    )
    assert ok is True

    mal_moneda = _validar_salida_rigurosa(
        "El vestido V-001 negro cuesta 200 euros y supera 100 euros.",
        ids_permitidos={"V-001"},
        id_obligatorio="V-001",
        guias_permitidas={"GUIA-03"},
        numeros_permitidos={100, 200},
        colores_permitidos={"negro"},
    )
    assert mal_moneda is False

    mal_color = _validar_salida_rigurosa(
        "El vestido V-001 cuesta $200; busca uno azul por $100.",
        ids_permitidos={"V-001"},
        id_obligatorio="V-001",
        guias_permitidas={"GUIA-03"},
        numeros_permitidos={100, 200},
        colores_permitidos={"negro"},
    )
    assert mal_color is False

    mal_json = _validar_salida_rigurosa(
        "Segun las especificaciones del JSON, el vestido V-001 negro cuesta $200.",
        ids_permitidos={"V-001"},
        id_obligatorio="V-001",
        guias_permitidas={"GUIA-03"},
        numeros_permitidos={100, 200},
        colores_permitidos={"negro"},
    )
    assert mal_json is False

    mal_tercera = _validar_salida_rigurosa(
        "El usuario tiene presupuesto de $100 y el vestido V-001 negro cuesta $200.",
        ids_permitidos={"V-001"},
        id_obligatorio="V-001",
        guias_permitidas={"GUIA-03"},
        numeros_permitidos={100, 200},
        colores_permitidos={"negro"},
    )
    assert mal_tercera is False


def test_normalizador_multiples_prendas_y_variantes_talle_presupuesto():
    datos = _normalizar_texto_basico(
        "Para un casamiento de noche ya tengo un pantalon azul marino y una camisa blanca. "
        "Busco un saco en L, no mas de 180 pesos."
    )
    assert datos["prendas_propias"] == ["pantalon azul marino", "camisa blanca"]
    assert datos["prenda_buscada"] == "saco"
    assert datos["talle"] == "L"
    assert datos["presupuesto"] == 180.0

    datos_dec = _normalizar_texto_basico("Busco saco uso M hasta 200.0")
    assert datos_dec["talle"] == "M"
    assert datos_dec["presupuesto"] == 200.0


def test_buscar_fichas_productos_cubre_todos_los_sacos():
    raw = buscar_fichas_productos.invoke({"query": "saco casamiento noche verano", "tipo_prenda": "saco"})
    fichas = json.loads(raw)
    ids = {f["id_producto"] for f in fichas}
    assert len(ids) == 7
    assert {"S-001", "S-002", "S-003", "S-004", "S-005", "S-006", "S-007"}.issubset(ids)


def test_revalidacion_presupuesto_al_reutilizar_tool_inventario():
    filas_sin_tope = consultar_sqlite(tipo_prenda="vestido", talle="S", presupuesto_maximo=0.0)
    assert all(f["viable"] for f in filas_sin_tope)

    estado = {
        "messages": [
            HumanMessage(content="Tengo un coctel formal, busco un vestido negro en talle S presupuesto 100."),
            ToolMessage(content="[GUIA-03] Coctel formal", name="buscar_estilo", tool_call_id="t1"),
            ToolMessage(
                content=json.dumps(filas_sin_tope, ensure_ascii=False),
                name="consultar_inventario",
                tool_call_id="t2",
            ),
        ],
        "indice_inicio_turno": 1,
        "preferencias": {
            "evento": "coctel",
            "prenda_buscada": "vestido",
            "talle": "S",
            "presupuesto": 100.0,
            "color_preferido": "negro",
        },
        "prendas_propias": [],
        "colores_evitar": [],
        "excluidos": [],
    }
    res = nodo_evaluar_decision(estado)
    assert res["accion"] == "sin_viables"
    assert res["bloqueo"]["restriccion"] == "presupuesto"
    assert res["bloqueo"]["producto_afectado"] == "V-001"


def test_diagnosticar_restriccion_alternativas_agotadas_y_color_descartado():
    filas_l = consultar_sqlite(tipo_prenda="saco", talle="L", presupuesto_maximo=200.0)
    viables_ids = {f["id_producto"] for f in filas_l if f["viable"]}

    bloq_agotadas = _diagnosticar_restriccion(
        "saco", "L", 200.0, "", filas_l, colores_evitar=[], excluidos=viables_ids
    )
    assert bloq_agotadas["restriccion"] == "sin_mas_alternativas"

    colores_todos = [f["color"].lower() for f in filas_l if f["viable"]]
    bloq_color = _diagnosticar_restriccion(
        "saco", "L", 200.0, "", filas_l, colores_evitar=colores_todos, excluidos=set()
    )
    assert bloq_color["restriccion"] == "color_descartado"


def test_normalizador_respuestas_cortas_en_turno_2():
    datos_cortos = _normalizar_texto_basico("Casamiento de noche, saco, M, 200", esperando_datos=True)
    assert datos_cortos["evento"] == "casamiento_noche"
    assert datos_cortos["prenda_buscada"] == "saco"
    assert datos_cortos["talle"] == "M"
    assert datos_cortos["presupuesto"] == 200.0

    datos_tengo = _normalizar_texto_basico("Un saco, soy talle L y tengo 180", esperando_datos=True)
    assert datos_tengo["prenda_buscada"] == "saco"
    assert datos_tengo["talle"] == "L"
    assert datos_tengo["presupuesto"] == 180.0


def test_extracto_guia_omite_solo_titulo_y_conserva_explicacion():
    guias, _ = recuperar_guias("casamiento de noche saco oscuro", k=1)
    assert len(guias) == 1
    extracto = _extracto_explicacion_guia(guias[0])
    assert extracto != f"{guias[0]['titulo']}."
    assert len(extracto) > 40


def test_flujos_conversacion_larga_casos_9_a_14(monkeypatch):
    monkeypatch.setattr(agent, "llm", None)
    monkeypatch.setattr(agent, "llm_con_tools", None)

    casos_largos = [c for c in CASOS_BENCHMARK if c["id"] >= 9]
    assert len(casos_largos) == 6

    for caso in casos_largos:
        cfg = {"configurable": {"thread_id": f"test-largo-{caso['id']}-{uuid.uuid4().hex[:6]}"}}
        corridas = [
            agente_vestuario.invoke({"messages": [HumanMessage(content=t)]}, config=cfg)
            for t in caso["turnos"]
        ]
        chequeos = validar_estructuralmente(caso, corridas)
        assert all(chequeos.values()), f"Fallo en Caso {caso['id']} ({caso['tipo']}): {chequeos}"


def test_otra_alternativa_con_color_unico_informa_sin_mas_en_color(monkeypatch):
    monkeypatch.setattr(agent, "llm", None)
    monkeypatch.setattr(agent, "llm_con_tools", None)

    cfg = {"configurable": {"thread_id": f"test-color-unico-{uuid.uuid4().hex[:6]}"}}
    turnos = [
        "Tengo una fiesta el sabado, ¿que me recomendas?",
        "Casamiento de noche en verano, saco, M, 200",
        "Te aclaro que ya tengo un pantalon negro y prefiero algo en verde oscuro.",
        "Subo el presupuesto a 210 y quiero llevar el saco y una camisa",
        "Mostrame otra alternativa distinta.",
    ]
    corridas = [
        agente_vestuario.invoke({"messages": [HumanMessage(content=t)]}, config=cfg)
        for t in turnos
    ]
    ultimo = corridas[-1]
    assert ultimo["accion"] == "sin_viables"
    assert ultimo["bloqueo"]["restriccion"] == "sin_mas_en_color"
    assert ultimo["bloqueo"]["producto_afectado"] == "S-004"
    texto = ultimo["messages"][-1].content
    assert "verde oscuro" in texto.lower()
    assert "S-001" in texto
    assert "$220 o $220" not in texto

    # Al aceptar otro color en el turno siguiente, recomienda otra opcion viable (S-001)
    destrabe = agente_vestuario.invoke(
        {"messages": [HumanMessage(content="Acepto otro color en mi talle.")]},
        config=cfg,
    )
    assert destrabe["accion"] == "recomendar"
    assert destrabe["recomendacion"]["principal"]["id_producto"] == "S-001"


def test_tools_rag_son_seguras_en_llamadas_paralelas_en_frio():
    tools_mod._VECTORSTORES_CACHE.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_estilo = pool.submit(buscar_estilo.invoke, {"query": "casamiento de noche"})
        f_fichas = pool.submit(
            buscar_fichas_productos.invoke, {"query": "saco noche", "tipo_prenda": "saco"}
        )
        res_estilo = f_estilo.result()
        res_fichas = f_fichas.result()
    assert "GUIA-" in res_estilo
    assert len(json.loads(res_fichas)) == 7
