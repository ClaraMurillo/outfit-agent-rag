import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = DATA_DIR / "modelo_compatibilidad.joblib"
METRICS_PATH = DATA_DIR / "metricas_ml.json"
DATASET_PATH = DATA_DIR / "entrenamiento_compatibilidad.csv"

FEATURES = [
    "coincide_ocasion",
    "coincide_temporada",
    "combina_color_propia",
    "formalidad_acorde",
    "ajuste_presupuesto",
    "similitud_semantica",
]

FORMALIDAD_EVENTO = {
    "casamiento_noche": 5,
    "cena_formal": 5,
    "coctel": 4,
    "graduacion": 4,
    "casamiento_dia": 3,
    "evento_laboral": 4,
    "cumpleanos": 2,
    "fiesta_informal": 2,
}

COMPATIBILIDAD_COLOR = {
    "negro": {
        "azul marino": 0.95,
        "negro": 0.85,
        "gris oscuro": 0.85,
        "gris": 0.75,
        "verde oscuro": 0.88,
        "bordo": 0.80,
        "blanca": 0.95,
        "celeste": 0.80,
        "beige": 0.25,
    },
    "gris": {
        "azul marino": 0.90,
        "negro": 0.85,
        "gris oscuro": 0.70,
        "bordo": 0.80,
        "verde oscuro": 0.75,
        "blanca": 0.95,
        "celeste": 0.85,
        "beige": 0.50,
    },
    "azul": {
        "blanca": 0.95,
        "celeste": 0.85,
        "gris": 0.85,
        "beige": 0.80,
        "azul marino": 0.65,
        "negro": 0.70,
    },
    "beige": {
        "azul marino": 0.85,
        "blanca": 0.90,
        "celeste": 0.85,
        "verde oscuro": 0.75,
        "gris": 0.55,
        "negro": 0.30,
        "bordo": 0.55,
        "beige": 0.45,
    },
}


def _color_base_propia(prendas_propias: list[str]) -> str | None:
    texto = " ".join(prendas_propias).lower()
    for clave in ("negro", "beige", "gris", "azul"):
        if clave in texto:
            return clave
    return None


def calcular_features(producto: dict, pedido: dict, sem_score: float) -> dict[str, float]:
    evento = pedido.get("evento") or ""
    estacion = pedido.get("estacion") or ""
    presupuesto = float(pedido.get("presupuesto") or 0)
    prendas_propias = pedido.get("prendas_propias") or []
    color_pref = (pedido.get("color_preferido") or "").lower().strip()
    colores_evitar = [c.lower() for c in (pedido.get("colores_evitar") or [])]

    ocasiones_prod = [o.strip() for o in str(producto.get("ocasiones", "")).split(",") if o.strip()]
    coincide_ocasion = 1.0 if (not evento or evento in ocasiones_prod) else 0.0

    temp_prod = producto.get("temporada", "todo_el_anio")
    if not estacion or temp_prod == "todo_el_anio" or temp_prod == estacion:
        coincide_temporada = 1.0 if temp_prod == estacion else 0.85
    else:
        coincide_temporada = 0.15

    base_propia = _color_base_propia(prendas_propias)
    color_prod = str(producto.get("color", "")).lower()
    if base_propia and base_propia in COMPATIBILIDAD_COLOR:
        combina_color = COMPATIBILIDAD_COLOR[base_propia].get(color_prod, 0.60)
    else:
        combina_color = 0.70

    if any(ev in color_prod for ev in colores_evitar):
        combina_color = 0.05
    elif color_pref:
        combina_color = min(1.0, combina_color + 0.25) if color_pref in color_prod else max(0.05, combina_color - 0.45)

    form_esp = FORMALIDAD_EVENTO.get(evento, 4)
    form_prod = int(producto.get("formalidad", 4))
    formalidad_acorde = max(0.0, 1.0 - abs(form_esp - form_prod) * 0.30)

    precio = float(producto.get("precio", 0))
    if presupuesto <= 0:
        ajuste_presupuesto = 0.7
    elif precio > presupuesto:
        ajuste_presupuesto = 0.0
    else:
        ratio = precio / presupuesto
        ajuste_presupuesto = round(1.0 - 0.25 * min(ratio, 1.0), 4)

    return {
        "coincide_ocasion": round(coincide_ocasion, 4),
        "coincide_temporada": round(coincide_temporada, 4),
        "combina_color_propia": round(combina_color, 4),
        "formalidad_acorde": round(formalidad_acorde, 4),
        "ajuste_presupuesto": round(ajuste_presupuesto, 4),
        "similitud_semantica": round(float(np.clip(sem_score, 0.0, 1.0)), 4),
    }


def generar_dataset_entrenamiento(n_muestras: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    filas = []
    for _ in range(n_muestras):
        oc = float(rng.choice([1.0, 0.0], p=[0.65, 0.35]))
        temp = float(rng.choice([1.0, 0.85, 0.15], p=[0.45, 0.30, 0.25]))
        col = float(np.round(rng.uniform(0.20, 1.0), 3))
        form = float(rng.choice([1.0, 0.7, 0.4, 0.1], p=[0.45, 0.30, 0.15, 0.10]))
        pres = float(0.0 if rng.random() < 0.22 else np.round(rng.uniform(0.55, 1.0), 3))
        sem = float(np.round(rng.uniform(0.25, 0.92), 3))

        logit = (
            -7.2
            + 2.4 * oc
            + 1.5 * temp
            + 2.0 * col
            + 1.6 * form
            + 2.1 * pres
            + 1.0 * sem
            + rng.normal(0.0, 0.45)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        compatible = int(prob >= 0.5 and pres > 0.0 and oc > 0.0)
        if rng.random() < 0.04:
            compatible = 1 - compatible

        filas.append(
            {
                "coincide_ocasion": oc,
                "coincide_temporada": temp,
                "combina_color_propia": col,
                "formalidad_acorde": form,
                "ajuste_presupuesto": pres,
                "similitud_semantica": sem,
                "compatible": compatible,
            }
        )
    return pd.DataFrame(filas)


def entrenar_y_guardar_modelo() -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    df = generar_dataset_entrenamiento()
    df.to_csv(DATASET_PATH, index=False)

    X = df[FEATURES]
    y = df["compatible"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()

    perm = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42
    )
    imp_perm = {
        feat: round(float(val), 4)
        for feat, val in zip(FEATURES, perm.importances_mean)
    }

    coefs = pipeline.named_steps["clf"].coef_[0]
    pesos = {feat: round(float(c), 4) for feat, c in zip(FEATURES, coefs)}

    metricas = {
        "modelo": "LogisticRegression con StandardScaler",
        "variable_objetivo": "compatible (1 = conjunto adecuado y dentro de restricciones, 0 = no compatible)",
        "muestras_totales": int(len(df)),
        "muestras_train": int(len(X_train)),
        "muestras_test": int(len(X_test)),
        "accuracy_test": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_test": round(float(precision_score(y_test, y_pred)), 4),
        "recall_test": round(float(recall_score(y_test, y_pred)), 4),
        "f1_test": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc_test": round(float(roc_auc_score(y_test, y_prob)), 4),
        "matriz_confusion_test": cm,
        "pesos_estandarizados": pesos,
        "importancia_permutacion_roc_auc": imp_perm,
    }

    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    return metricas


_CACHED_PIPELINE = None


def _cargar_pipeline():
    global _CACHED_PIPELINE
    if _CACHED_PIPELINE is None:
        if not MODEL_PATH.exists():
            entrenar_y_guardar_modelo()
        _CACHED_PIPELINE = joblib.load(MODEL_PATH)
    return _CACHED_PIPELINE


def puntuar_candidato(producto: dict, pedido: dict, sem_score: float) -> dict:
    feats = calcular_features(producto, pedido, sem_score)
    pipe = _cargar_pipeline()
    X_row = pd.DataFrame([feats], columns=FEATURES)
    prob = float(pipe.predict_proba(X_row)[0, 1])

    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    z = scaler.transform(X_row)[0]
    aportes = {
        feat: round(float(z_val * coef), 4)
        for feat, z_val, coef in zip(FEATURES, z, clf.coef_[0])
    }
    return {
        "compat_score": round(prob, 4),
        "features": feats,
        "aportes": aportes,
    }
