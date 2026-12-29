"""Puertas y piezas puras de D-EXP-16 y D-EXP-17, con datos sintéticos."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parent.parent / "scripts"


def _cargar(nombre: str) -> Any:
    sp = importlib.util.spec_from_file_location(f"_t_{nombre}", _S / f"{nombre}.py")
    m = importlib.util.module_from_spec(sp)
    sys.modules[f"_t_{nombre}"] = m
    sp.loader.exec_module(m)
    return m


d16 = _cargar("experiment_partidos_v2_d16")
d17 = _cargar("experiment_destacados_d17")


@pytest.mark.parametrize("mod", [d16, d17])
def test_sin_sello_no_se_mide(mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "SELLO", None)
    monkeypatch.setattr(sys, "argv", ["x", "medir"])
    monkeypatch.setattr(mod, "preparar", lambda: pytest.fail("no debe cargar datos"))
    with pytest.raises(SystemExit, match="no está sellado"):
        mod.main()


@pytest.mark.parametrize("cambio,cruza", [
    ({}, True), ({"ic95": [0.0, 1]}, False), ({"media": 0.0099}, False),
    ({"folds_mejores": 4}, False)])
def test_puerta_modelo(cambio: dict, cruza: bool) -> None:
    c = {"ic95": [0.005, 0.02], "media": 0.010, "folds_mejores": 5, **cambio}
    assert d16.puerta_modelo(c, 0.015, 1.9)["cruza"] is cruza


def test_puerta_modelo_exige_calibracion() -> None:
    c = {"ic95": [0.005, 0.02], "media": 0.02, "folds_mejores": 6}
    assert not d16.puerta_modelo(c, -0.016, 0.0)["cruza"]
    assert not d16.puerta_modelo(c, 0.0, -1.97)["cruza"]


def test_puerta_talento() -> None:
    assert d16.puerta_talento({"ic95": [1e-6, 1], "folds_mejores": 4})["cruza"]
    assert not d16.puerta_talento({"ic95": [1e-6, 1], "folds_mejores": 3})["cruza"]
    assert not d16.puerta_talento({"ic95": [-1e-6, 1], "folds_mejores": 6})["cruza"]


def test_spiegelhalter_detecta_descalibracion() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 6000)
    y = rng.random(6000) < p
    assert abs(d16.spiegelhalter(y, p)) < 2.5
    extrema = np.clip(p + 0.15 * np.sign(p - 0.5), 0.01, 0.99)
    assert d16.spiegelhalter(y, extrema) > 5


def test_comparar_positivo_si_el_candidato_mejora() -> None:
    c = d16.comparar([1.0, 1.2, 1.1, 1.3], [0.9, 1.0, 1.0, 1.3], ["a", "a", "b", "b"])
    assert c["media"] == pytest.approx(0.1) and c["folds_mejores"] == 2


def test_disponibilidad_servida() -> None:
    rot = pd.DataFrame({"game_id": "g", "team_id": 1, "player_id": [1, 2], "value": [30.0, 10.0]})
    assert d16.servir_ausencias(rot, {("g", 2)}).tolist() == [0.75]


def test_columnas_por_stat() -> None:
    c = d17.columnas("reb")
    assert len(c) == 13 and "B0_reb" in c and "roll_min" in c
    assert not any("pts" in x for x in c)
    assert d17.columnas("pts") == list(d17.d15.FEATURES)


def test_linea_punto_cinco() -> None:
    assert d17.linea([12.0, 12.1, 12.9, 13.0, -0.3]).tolist() == [12.5, 12.5, 12.5, 13.5, 0.5]


def test_rango_contiene_la_linea() -> None:
    lo, hi = d17.incluir(np.array([5.0, 9.0]), np.array([12.0, 20.0]), np.array([12.5, 8.5]))
    assert lo.tolist() == [5.0, 8.0] and hi.tolist() == [13.0, 20.0]


def test_puertas_de_destacados() -> None:
    c = {"ic95": [0.01, 0.1], "mejora_rel": 0.03, "folds_mejores": 6}
    assert d17.puerta_centro(c)["cruza"]
    assert not d17.puerta_centro({**c, "mejora_rel": 0.0299})["cruza"]
    assert not d17.puerta_centro({**c, "folds_mejores": 5})["cruza"]
    assert d17.puerta_linea(0.52, [0.45, 0.55])["cruza"]
    assert not d17.puerta_linea(0.521, [0.5])["cruza"]
    assert not d17.puerta_linea(0.50, [0.449])["cruza"]


def test_ajustes_por_stat_corren_y_calibran() -> None:
    rng = np.random.default_rng(3)
    n = 1800
    d = pd.DataFrame({c: rng.normal(size=n) for c in d17.columnas("reb")})
    d["season"] = np.repeat(["a", "b", "c"], n // 3)
    d["reb"] = np.maximum(0, np.round(8 + 2 * d["B0_reb"] + rng.normal(0, 2, n)))
    tr, te = d[d["season"] < "c"], d[d["season"] == "c"]
    centro = d17.ajustar_centro(tr, te, "reb")
    assert np.abs(centro - (8 + 2 * te["B0_reb"])).mean() < 0.5
    lo, hi = d17.ajustar_rango(tr, te, "reb")
    assert 0.70 < ((te["reb"] >= lo) & (te["reb"] <= hi)).mean() < 0.90
