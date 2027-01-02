"""D-EXP-7b fase 0: bloqueo de 2026-27 y aritmética de potencia."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = importlib.util.spec_from_file_location(
    "_d7b", Path(__file__).resolve().parents[1] / "scripts" / "experiment_destacados_d7b.py")
d7b = importlib.util.module_from_spec(_S)
_S.loader.exec_module(d7b)


def test_bloquea_la_temporada_viva():
    d7b.assert_sin_temporada_viva(pd.Series(["2024-25", "2025-26"]))
    with pytest.raises(RuntimeError, match="2026-27"):
        d7b.assert_sin_temporada_viva(pd.Series(["2025-26", "2026-27"]))


def test_design_effect_filas_independientes_y_duplicadas():
    d = np.random.default_rng(42).normal(size=2000)
    assert d7b.design_effect(d, np.arange(2000)) == pytest.approx(1.0, abs=0.01)
    # Cada jugador repite su valor 4 veces: la información real es 1/4.
    assert d7b.design_effect(np.repeat(d, 4), np.repeat(np.arange(2000), 4)) == pytest.approx(
        4.0, abs=0.02)


def test_prob_de_cruzar_en_el_umbral_es_la_mitad():
    assert d7b.prob_cruzar(0.03, 0.005, 0.03) == pytest.approx(0.5)
    # Con error grande manda el IC95, no el 3%.
    assert d7b.prob_cruzar(0.03, 0.02, 0.03) < 0.5


def test_intermedia_separa_segun_la_enmienda() -> None:
    def f(rank: int, ventana: int, v: str) -> dict:
        return {"game_id": "g", "player_id": rank, "rank": rank, "games_in_window": ventana,
                "pts_median": 20.0, "v": v}
    filas = [f(1, 10, "evaluado"), f(2, 10, "no_jugo"), f(1, 6, "evaluado"), f(3, 10, "evaluado")]
    ok, c = d7b.separar(filas, lambda r: {"veredicto": r["v"]})
    assert len(ok) == 1 and c["publicados_rank_1_2"] == 3 and c["ventana_corta"] == 1
    assert c["no_evaluables"] == 0.5 and c["hallazgo_selector"]


def test_contraste_positivo_si_c2_acierta_mas() -> None:
    d = pd.DataFrame({"pts": [20.0, 10.0, 30.0], "B0_pts": [24.0, 14.0, 25.0],
                      "C2_pts": [21.0, 12.0, 27.0], "player_id": [1, 2, 3],
                      "game_date": ["2026-11-10", "2026-11-11", "2026-12-01"]})
    r = d7b.contraste(d, "pts")
    assert r["mae_b0"] == pytest.approx(13 / 3) and r["mejora_rel"] == pytest.approx(7 / 13)
    assert set(r["mejora_rel_por_mes"]) == {"2026-11", "2026-12"}
