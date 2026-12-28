"""Tests unitarios de D-EXP-15 (sin red): aritmética del rango, puertas y leakage."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "experiment_rango_d15",
    Path(__file__).parent.parent / "scripts" / "experiment_rango_d15.py")
x = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(x)


def test_enteros_y_cota_en_cero():
    lo, hi = x.enteros([-3.2, 10.1, 7.0], [4.9, 20.9, 9.0])
    assert lo.tolist() == [0, 11, 7] and hi.tolist() == [4, 20, 9]


@pytest.mark.parametrize("lo, hi, b0, esperado, n", [
    (10, 30, 20, (10, 30), 0), (22, 30, 20, (19, 30), 1), (5, 18, 20, (5, 20), 1),
    (20, 30, 20, (19, 30), 1), (5, 20, 19.5, (5, 20), 0), (0, 3, 0, (0, 3), 1)])
def test_la_linea_siempre_queda_dentro(lo, hi, b0, esperado, n):
    a, b, fuera = x.incluir_linea([lo], [hi], [b0])
    assert (a[0], b[0]) == esperado and fuera == n
    if b0 > 0:
        assert a[0] < np.ceil(b0) - 0.5 < b[0]


def test_cqr_cubre_el_nivel_en_datos_frescos():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 5, 20000)
    q = x.cqr_q(y[:10000], np.full(10000, -1.0), np.full(10000, 1.0))
    assert np.mean(np.abs(y[10000:]) <= 1 + q) == pytest.approx(0.80, abs=0.015)


def test_se_agrupado_igual_al_iid_sin_grupos_y_mayor_con_repetidos():
    z = np.random.default_rng(1).normal(size=500)
    assert x.se_agrupado(z, np.arange(500)) == pytest.approx(z.std() / 500 ** 0.5)
    r = np.repeat(z, 4)
    assert x.se_agrupado(r, np.repeat(np.arange(500), 4)) == pytest.approx(z.std() / 500 ** 0.5)


def _r(cob=0.80, ancho=18.0, folds=(0.8,) * 6):
    return {"cobertura": cob, "ancho": ancho,
            "cobertura_por_fold": {str(i): c for i, c in enumerate(folds)}}


def _c(rel=0.03, lo=0.1, folds=6):
    return {"mejora_rel": rel, "ic95": [lo, 1.0], "folds_mejores": folds}


@pytest.mark.parametrize("m, c, falla", [
    (_r(), _c(), None), (_r(cob=0.83), _c(), "a_cobertura"),
    (_r(folds=(0.8,) * 5 + (0.74,)), _c(), "a_cobertura"), (_r(), _c(rel=0.019), "b_winkler"),
    (_r(), _c(lo=-0.01), "b_winkler"), (_r(), _c(folds=4), "c_folds"),
    (_r(ancho=18.5), _c(), "d_ancho")])
def test_puerta_1_exige_todas(m, c, falla):
    p = x.puerta_1(m, _r(ancho=18.45), c)
    assert p["cruza"] is (falla is None)
    assert [k for k, v in p.items() if not v and k != "cruza"] == ([falla] if falla else [])


def test_puerta_2_y_confirmacion():
    r0 = _r(ancho=22.0)
    assert x.puerta_2(_r(ancho=19.8), r0, _c())["cruza"]
    assert not x.puerta_2(_r(ancho=19.9), r0, _c())["cruza"]
    assert x.puerta_confirmacion(_r(cob=0.76), r0, _c())["cruza"]
    assert not x.puerta_confirmacion(_r(cob=0.759), r0, _c())["cruza"]
    assert not x.puerta_confirmacion(_r(), r0, _c(lo=-0.1))["cruza"]


def test_comparar_positivo_si_el_candidato_es_mejor():
    c = x.comparar([10.0, 10.0, 10.0], [8.0, 9.0, 11.0], [1, 2, 3], ["a", "a", "b"])
    assert c["media"] == pytest.approx(2 / 3) and c["folds_mejores"] == 1


def test_la_calibracion_es_la_ultima_del_train_y_nunca_la_validada():
    assert x.particion(["2019-20", "2018-19", "2020-21"]) == (["2018-19", "2019-20"], "2020-21")
    with pytest.raises(ValueError):
        x.particion(["2018-19"])
    b = pd.DataFrame({"season": ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22"],
                      "con_pdf": [False, True, True, True, True]})
    assert x.train_m(b, "2020-21")["season"].tolist() == ["2018-19", "2019-20"]


def test_ajustar_no_mira_los_puntos_de_la_prueba():
    rng = np.random.default_rng(2)
    d = pd.DataFrame(rng.normal(size=(900, len(x.FEATURES))), columns=list(x.FEATURES))
    d["pts"] = 20 + 3 * d["B0_pts"] + rng.normal(0, 4, 900)
    d["season"] = ["2018-19"] * 400 + ["2019-20"] * 300 + ["2020-21"] * 200
    te = d[d["season"] == "2020-21"]
    lo, hi, info = x.ajustar(d[d["season"] < "2020-21"], te, x._lineal)
    lo2, hi2, _ = x.ajustar(d[d["season"] < "2020-21"], te.assign(pts=999.0), x._lineal)
    assert np.array_equal(lo, lo2) and np.array_equal(hi, hi2) and (lo < hi).all()
    assert info["n_ajuste"] == 400 and info["n_calibracion"] == 300
    assert np.mean((te["pts"] >= lo) & (te["pts"] <= hi)) == pytest.approx(0.8, abs=0.09)


def test_bajas_solo_con_partidos_previos_y_del_mismo_equipo():
    fechas = pd.date_range("2025-01-01", periods=11, freq="2D")
    filas = [{"game_id": f"g{i}", "game_date": f, "team_id": 10, "player_id": p, "minutes": m}
             for i, f in enumerate(fechas) for p, m in ((1, 36.0), (2, 30.0), (3, 20.0))
             if not (i == 10 and p != 1)]
    pl = pd.DataFrame(filas)
    outs = pd.DataFrame({"game_id": ["g10", "g10"], "team_id": [10, 10], "player_id": [2, 3],
                         "game_date": [fechas[10]] * 2})
    f = pd.DataFrame({"game_id": ["g10", "g9"], "player_id": [1, 1], "team_id": [10, 10]})
    assert x.bajas_por_fila(f, outs, pl).tolist() == [30.0, 0.0]   # el de 20 min no es fuerte
