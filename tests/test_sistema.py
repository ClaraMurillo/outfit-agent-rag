import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import _detectar_choque_prenda_propia, _normalizar_texto_basico, _validar_salida_rigurosa
from modelo_ml import puntuar_candidato
from tools import consultar_sqlite, recuperar_guias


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
