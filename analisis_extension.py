import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate

from modelo_ml import FORMALIDAD_EVENTO, METRICS_PATH, puntuar_candidato
from tools import consultar_sqlite, recuperar_fichas_productos

BASE_DIR = Path(__file__).resolve().parent

ESCENARIOS_RANKING = [
    {"evento": "casamiento_noche", "estacion": "verano", "prenda": "saco", "talle": "M", "presupuesto": 200.0, "propias": ["pantalon negro"]},
    {"evento": "casamiento_noche", "estacion": "verano", "prenda": "saco", "talle": "L", "presupuesto": 200.0, "propias": ["pantalon negro"]},
    {"evento": "casamiento_noche", "estacion": "invierno", "prenda": "saco", "talle": "M", "presupuesto": 230.0, "propias": ["pantalon negro"]},
    {"evento": "casamiento_noche", "estacion": "invierno", "prenda": "saco", "talle": "L", "presupuesto": 190.0, "propias": ["pantalon gris"]},
    {"evento": "casamiento_dia", "estacion": "verano", "prenda": "saco", "talle": "M", "presupuesto": 170.0, "propias": ["pantalon beige"]},
    {"evento": "casamiento_dia", "estacion": "verano", "prenda": "saco", "talle": "L", "presupuesto": 170.0, "propias": ["pantalon azul"]},
    {"evento": "coctel", "estacion": "verano", "prenda": "vestido", "talle": "S", "presupuesto": 210.0, "propias": []},
    {"evento": "coctel", "estacion": "verano", "prenda": "vestido", "talle": "M", "presupuesto": 225.0, "propias": []},
    {"evento": "casamiento_noche", "estacion": "verano", "prenda": "vestido", "talle": "M", "presupuesto": 230.0, "propias": []},
    {"evento": "graduacion", "estacion": "verano", "prenda": "saco", "talle": "M", "presupuesto": 180.0, "propias": ["pantalon negro"]},
    {"evento": "graduacion", "estacion": "invierno", "prenda": "saco", "talle": "M", "presupuesto": 180.0, "propias": ["pantalon negro"]},
    {"evento": "evento_laboral", "estacion": "invierno", "prenda": "saco", "talle": "L", "presupuesto": 160.0, "propias": ["pantalon gris"]},
    {"evento": "evento_laboral", "estacion": "verano", "prenda": "saco", "talle": "M", "presupuesto": 165.0, "propias": ["pantalon negro"]},
    {"evento": "cumpleanos", "estacion": "verano", "prenda": "saco", "talle": "M", "presupuesto": 130.0, "propias": ["pantalon beige"]},
    {"evento": "cena_formal", "estacion": "invierno", "prenda": "saco", "talle": "M", "presupuesto": 230.0, "propias": ["pantalon negro"]},
    {"evento": "cena_formal", "estacion": "verano", "prenda": "saco", "talle": "L", "presupuesto": 180.0, "propias": ["pantalon negro"]},
    {"evento": "fiesta_informal", "estacion": "verano", "prenda": "saco", "talle": "S", "presupuesto": 160.0, "propias": ["pantalon beige"]},
    {"evento": "coctel", "estacion": "invierno", "prenda": "saco", "talle": "M", "presupuesto": 230.0, "propias": ["pantalon negro"]},
    {"evento": "casamiento_dia", "estacion": "verano", "prenda": "vestido", "talle": "S", "presupuesto": 210.0, "propias": []},
    {"evento": "casamiento_noche", "estacion": "verano", "prenda": "camisa", "talle": "M", "presupuesto": 70.0, "propias": ["pantalon negro"]},
]

TELAS_FRESCAS = {"lino", "mezcla lino", "lana tropical", "gasa", "algodon"}
TELAS_ABRIGADAS = {"lana peinada", "terciopelo"}


def _relevancia_estilista_independiente(fila: dict, esc: dict) -> int:
    if int(fila["stock"]) <= 0 or float(fila["precio"]) > float(esc["presupuesto"]):
        return 0

    ocasiones = {o.strip() for o in fila["ocasiones"].split(",")}
    if esc["evento"] not in ocasiones:
        return 0

    puntos = 1.0
    mat = fila["material"].lower()
    if esc["estacion"] == "verano":
        if mat in TELAS_FRESCAS:
            puntos += 1.2
        elif mat in TELAS_ABRIGADAS:
            puntos -= 0.8
        else:
            puntos += 0.6
    elif esc["estacion"] == "invierno":
        if mat in TELAS_ABRIGADAS:
            puntos += 1.3
        elif mat in ("lino", "gasa"):
            puntos -= 0.6
        else:
            puntos += 0.7

    form_esp = FORMALIDAD_EVENTO.get(esc["evento"], 4)
    dif_form = abs(form_esp - int(fila["formalidad"]))
    if dif_form == 0:
        puntos += 1.0
    elif dif_form == 1:
        puntos += 0.4

    prop_txt = " ".join(esc["propias"])
    col = fila["color"].lower()
    if "pantalon negro" in prop_txt:
        if col in ("azul marino", "bordo", "blanca"):
            puntos += 0.9
        elif col in ("verde oscuro", "gris oscuro", "negro"):
            puntos += 0.6
        elif col == "beige":
            puntos -= 1.0
    elif "pantalon beige" in prop_txt and col in ("azul marino", "celeste", "gris", "blanca"):
        puntos += 0.8

    return int(np.clip(round(puntos), 0, 4))


def _ndcg_at_k(relevancias: list[int], ideales: list[int], k: int = 3) -> float:
    def _dcg(vals: list[int]) -> float:
        return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(vals[:k]))

    idcg = _dcg(sorted(ideales, reverse=True))
    return (_dcg(relevancias) / idcg) if idcg > 0 else 1.0


def _kendall_tau(orden_a: list[str], orden_b: list[str]) -> float:
    if len(orden_a) < 2:
        return 1.0
    pos_b = {pid: idx for idx, pid in enumerate(orden_b)}
    c = d = 0
    for i in range(len(orden_a)):
        for j in range(i + 1, len(orden_a)):
            if pos_b.get(orden_a[i], 999) < pos_b.get(orden_a[j], 999):
                c += 1
            else:
                d += 1
    return (c - d) / max(c + d, 1)


def comparar_ordenamientos() -> dict:
    ndcg_sem = []
    ndcg_ml = []
    taus = []
    viable_top1_sem = 0
    viable_top1_ml = 0

    for esc in ESCENARIOS_RANKING:
        q = f"{esc['prenda']} {esc['evento'].replace('_', ' ')} {esc['estacion']} {' '.join(esc['propias'])}"
        fichas = recuperar_fichas_productos(q, tipo_prenda=esc["prenda"], k=10)
        sem_map = {f["id_producto"]: f["similitud_semantica"] for f in fichas}

        filas = consultar_sqlite(
            tipo_prenda=esc["prenda"],
            talle=esc["talle"],
            presupuesto_maximo=esc["presupuesto"],
        )
        pedido = {
            "evento": esc["evento"],
            "estacion": esc["estacion"],
            "presupuesto": esc["presupuesto"],
            "prendas_propias": esc["propias"],
        }
        items = []
        for f in filas:
            s_sem = sem_map.get(f["id_producto"], 0.25)
            s_ml = puntuar_candidato(f, pedido, s_sem)["compat_score"]
            rel = _relevancia_estilista_independiente(f, esc)
            items.append({**f, "sem": s_sem, "ml": s_ml, "rel": rel})

        ideales = [x["rel"] for x in items]
        ord_sem = sorted(items, key=lambda x: x["sem"], reverse=True)
        ord_ml = sorted(items, key=lambda x: (x["viable"], x["ml"]), reverse=True)

        ndcg_sem.append(_ndcg_at_k([x["rel"] for x in ord_sem], ideales, k=3))
        ndcg_ml.append(_ndcg_at_k([x["rel"] for x in ord_ml], ideales, k=3))
        taus.append(
            _kendall_tau(
                [x["id_producto"] for x in ord_sem],
                [x["id_producto"] for x in ord_ml],
            )
        )

        if ord_sem and ord_sem[0]["viable"]:
            viable_top1_sem += 1
        if ord_ml and ord_ml[0]["viable"]:
            viable_top1_ml += 1

    n = len(ESCENARIOS_RANKING)
    return {
        "consultas_evaluadas": n,
        "semantica_pura": {
            "ndcg_at_3": round(float(np.mean(ndcg_sem)), 4),
            "tasa_top1_viable": round(viable_top1_sem / n, 4),
        },
        "compatibilidad_ml_con_stock": {
            "ndcg_at_3": round(float(np.mean(ndcg_ml)), 4),
            "tasa_top1_viable": round(viable_top1_ml / n, 4),
        },
        "correlacion_kendall_tau_promedio": round(float(np.mean(taus)), 4),
    }


def analizar_explicabilidad() -> dict:
    metricas_globales = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    filas_m = consultar_sqlite(id_producto="S-001", talle="M", presupuesto_maximo=200.0)
    ejemplo_prod = filas_m[0]
    pedido_ejemplo = {
        "evento": "casamiento_noche",
        "estacion": "verano",
        "presupuesto": 200.0,
        "prendas_propias": ["pantalon negro"],
    }
    detalle_local = puntuar_candidato(ejemplo_prod, pedido_ejemplo, sem_score=0.68)
    return {
        "importancia_global_coeficientes": metricas_globales["pesos_estandarizados"],
        "importancia_permutacion_roc_auc": metricas_globales.get("importancia_permutacion_roc_auc", {}),
        "metricas_test_clasificador": {
            "accuracy": metricas_globales["accuracy_test"],
            "precision": metricas_globales.get("precision_test"),
            "recall": metricas_globales.get("recall_test"),
            "f1": metricas_globales["f1_test"],
            "roc_auc": metricas_globales["roc_auc_test"],
            "matriz_confusion": metricas_globales.get("matriz_confusion_test"),
        },
        "explicacion_local_ejemplo": {
            "producto": "S-001 (Saco sastrero azul marino, talle M, $150)",
            "pedido": pedido_ejemplo,
            "probabilidad_compatibilidad": detalle_local["compat_score"],
            "valores_features": detalle_local["features"],
            "aporte_log_odds_por_feature": detalle_local["aportes"],
        },
    }


def analizar_fairness_por_talle() -> dict:
    talles = ["S", "M", "L", "XL", "XXL"]
    escenarios_base = [
        ("saco", 180.0),
        ("saco", 200.0),
        ("camisa", 60.0),
        ("pantalon", 100.0),
        ("vestido", 210.0),
        ("vestido", 235.0),
    ]

    registros = []
    for talle in talles:
        grupo = "Estandar (S-M-L)" if talle in ("S", "M", "L") else "Grande (XL-XXL)"
        for tipo, pres in escenarios_base:
            filas = consultar_sqlite(tipo_prenda=tipo, talle=talle, presupuesto_maximo=pres)
            viables = [f for f in filas if f["viable"]]
            tiene_opcion = 1 if len(viables) > 0 else 0
            precio_min = float(min(v["precio"] for v in viables)) if viables else np.nan
            registros.append(
                {
                    "talle": talle,
                    "grupo_talle": grupo,
                    "tipo": tipo,
                    "presupuesto": pres,
                    "tiene_opcion_viable": tiene_opcion,
                    "precio_min_viable": precio_min,
                }
            )

    df = pd.DataFrame(registros)
    y_true = np.ones(len(df), dtype=int)
    y_pred = df["tiene_opcion_viable"].to_numpy()

    mf = MetricFrame(
        metrics={"tasa_cobertura_viable": selection_rate},
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=df["grupo_talle"],
    )

    por_grupo = {}
    for grp, sub in df.groupby("grupo_talle"):
        precios_val = sub["precio_min_viable"].dropna()
        por_grupo[grp] = {
            "consultas_evaluadas": int(len(sub)),
            "tasa_cobertura_viable": round(float(mf.by_group.loc[grp, "tasa_cobertura_viable"]), 4),
            "precio_promedio_minimo": round(float(precios_val.mean()), 2) if len(precios_val) > 0 else None,
        }

    diferencia_paridad = round(
        float(mf.difference(method="between_groups")["tasa_cobertura_viable"]), 4
    )
    return {
        "atributo_sensible": "grupo_talle (S-M-L vs XL-XXL)",
        "herramienta": "fairlearn.metrics.MetricFrame",
        "resultados_por_grupo": por_grupo,
        "brecha_cobertura_entre_grupos": diferencia_paridad,
        "conclusion": (
            "Los talles XL y XXL presentan menor tasa de cobertura viable y precios minimos mas altos "
            "debido al menor stock cargado por variante y al recargo de precio en talles grandes."
        ),
    }


def main() -> None:
    salida = {
        "comparacion_rankings": comparar_ordenamientos(),
        "explicabilidad_ml": analizar_explicabilidad(),
        "fairness_talles": analizar_fairness_por_talle(),
    }
    (BASE_DIR / "resultados_extension.json").write_text(
        json.dumps(salida, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(salida, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
