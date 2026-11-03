"""D-EXP-13 — funciones puras de la medición por rank (línea .5 y R1 en ranks 3-5).

Lo que importa: el evento de la línea es el de D-PROD-2a; R1 se mide con los
extremos PUBLICADOS (enteros, acotados en 0, variante absoluta con dispersión
0); cada (rank, pieza) tiene su puerta de dos lados con resolución mínima; la
contigüidad corta en el primer rank que no cruza; la muestra de auditoría toma
una fila por frontera sin rellenar las vacías.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "_top5", Path(__file__).resolve().parent.parent / "scripts" / "experiment_destacados_top5.py")
t5 = importlib.util.module_from_spec(_SPEC)
sys.modules["_top5"] = t5
_SPEC.loader.exec_module(t5)


def test_linea_es_la_de_dprod2a():
    assert t5.linea_acierta([28, 27, 28, 27], [27.5, 27.5, 28.0, 28.0]).tolist() == [
        True, False, True, False]


def test_r1_extremos_enteros_y_acotados_en_cero():
    lo, hi = t5.r1_extremos([10.0, 2.0], [2.0, 2.0], q=1.9, q_abs=7.5)
    # 10 ± 3.8 -> [ceil(6.2), floor(13.8)] = [7, 13]; 2 ± 3.8 -> [0, 5]
    assert lo.tolist() == [7.0, 0.0] and hi.tolist() == [13.0, 5.0]


def test_r1_con_dispersion_cero_usa_la_variante_absoluta():
    lo, hi = t5.r1_extremos([10.0], [0.0], q=1.9, q_abs=7.5)
    assert lo.tolist() == [3.0] and hi.tolist() == [17.0]


def test_r1_cubre_incluye_los_extremos():
    assert t5.r1_cubre([7, 13, 6, 14], [7] * 4, [13] * 4).tolist() == [True, True, False, False]


@pytest.mark.parametrize("pieza, agg, fold, cruza", [
    ("linea", 0.48, 0.50, True), ("linea", 0.5201, 0.50, False),
    ("linea", 0.50, 0.4499, False), ("linea", 0.50, 0.55, True),
    ("r1", 0.78, 0.80, True), ("r1", 0.8201, 0.80, False),
    ("r1", 0.80, 0.7499, False), ("r1", 0.80, 0.85, True),
])
def test_puerta_de_dos_lados_por_pieza(pieza, agg, fold, cruza):
    assert t5.puerta(pieza, agg, [0.80 if pieza == "r1" else 0.50] * 5 + [fold],
                     n=10_000)["cruza"] is cruza


def test_puerta_sin_resolucion_no_cruza():
    r = t5.puerta("linea", 0.50, [0.50] * 6, n=t5.N_MIN_RANK - 1)
    assert r["resolucion"] is False and r["cruza"] is False


@pytest.mark.parametrize("cruza, k", [
    ({3: True, 4: True, 5: True}, 5), ({3: True, 4: True, 5: False}, 4),
    ({3: True, 4: False, 5: True}, 3), ({3: False, 4: True, 5: True}, 2),
])
def test_contiguidad_corta_en_el_primer_rank_que_no_cruza(cruza, k):
    assert t5.contiguidad(cruza) == k


def _cands() -> pd.DataFrame:
    filas = []
    for r in (3, 4, 5):
        for i in range(20):
            filas.append({"rank": r, "filtro_movio_puesto": i == 0,
                          "previos_10_justos": i == 1, "dispersion_0": r == 3 and i == 2})
    return pd.DataFrame(filas)


def test_auditoria_diez_por_rank_con_una_fila_por_frontera():
    c = _cands()
    elegidas, info = t5.elegir_auditoria(c)
    assert len(elegidas) == 30 and len(set(elegidas)) == 30
    for r in (3, 4, 5):
        sub = c.loc[[i for i in elegidas if c.loc[i, "rank"] == r]]
        assert len(sub) == 10
        assert sub["filtro_movio_puesto"].any() and sub["previos_10_justos"].any()
    assert c.loc[[i for i in elegidas if c.loc[i, "rank"] == 3], "dispersion_0"].any()


def test_auditoria_no_rellena_una_frontera_vacia_pero_declara():
    elegidas, info = t5.elegir_auditoria(_cands())
    assert info["4"]["fronteras_vacias"] == ["dispersion_0"]
    assert info["3"]["fronteras_vacias"] == []


def test_auditoria_es_determinista():
    assert t5.elegir_auditoria(_cands())[0] == t5.elegir_auditoria(_cands())[0]


def test_sha256_del_archivo(tmp_path):
    p = tmp_path / "x.json"
    p.write_bytes(b"abc")
    assert t5.sha256_archivo(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
