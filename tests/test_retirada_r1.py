"""Retirada del "80%" del mensaje 2 (regla adjudicada en D-EXP-7).

El monitor vivo de R1 dio 68% en los últimos 100 rangos evaluados (partidos hasta
el 2026-12-27), bajo el 72% que obliga a volver a "rango de sus últimos 10" sin
número. Desde R1_RANGE_END_DATE, inclusive: rango [mín, máx] y ningún "80%". Antes
de esa fecha nada cambia: es lo que permite comparar el deploy byte a byte.
"""
from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_predictor.api import weekly_scoreboard as ws
from nba_predictor.api.daily_predictions import format_players_message
from nba_predictor.api.player_highlights import (
    MODE_R1,
    build_game_highlights,
    player_window_stats,
    r1_pts_range,
    rank_team_candidates,
)
from nba_predictor.config import R1_RANGE_END_DATE
from test_dprod2 import (
    D13,
    D14,
    D15,
    _attach,
    _dia,
    _fila_log,
    _hist_basico,
    _StoreAttach,
)

_SPEC = importlib.util.spec_from_file_location(
    "seguimiento_destacados",
    Path(__file__).parent.parent / "scripts" / "seguimiento_destacados.py")
seg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(seg)

FIN = R1_RANGE_END_DATE
VISPERA = FIN - timedelta(days=1)


def _hist_variado(n=12, pid=1, mins=30.0):
    h = _hist_basico(n, pid, mins=mins, desde="2026-11-20")
    h["pts"] = [4 + 3 * i for i in range(n - 1)] + [60]   # asimétrica: R1 != [mín, máx]
    return h


def test_el_endpoint_cambia_justo_en_la_fecha():
    antes, extra_antes = _attach(_StoreAttach(outs={}), VISPERA)
    desde, extra_desde = _attach(_StoreAttach(outs={}), FIN)
    assert extra_antes["r1_range"] is True and extra_desde["r1_range"] is False
    # La retirada solo toca el rango: mismos jugadores, línea y split.
    clave = [(p.player_id, p.rank, p.pts_line, p.pts_median, p.split) for p in antes.players]
    assert clave == [(p.player_id, p.rank, p.pts_line, p.pts_median, p.split)
                     for p in desde.players]
    assert [(p.pts_min, p.pts_max) for p in antes.players] != [
        (p.pts_min, p.pts_max) for p in desde.players]


def test_rango_minimo_maximo_y_ventana_corta_con_rango_sin_linea():
    h = pd.concat([_hist_variado(12, 1), _hist_variado(6, 2, mins=25.0)], ignore_index=True)
    c = {x["player_id"]: x for x in rank_team_candidates(
        h, 100, {}, target_date=FIN, mode=MODE_R1, line=True, r1_range=False)}
    s1 = player_window_stats(h[h["player_id"] == 1])
    assert (c[1]["pts_min"], c[1]["pts_max"]) == (s1["pts_min"], s1["pts_max"]) == (10.0, 60.0)
    r1 = r1_pts_range(h[h["player_id"] == 1])
    assert (r1["pts_min"], r1["pts_max"]) != (10.0, 60.0)
    assert c[1]["pts_line"] is not None
    assert (c[2]["pts_min"], c[2]["pts_max"]) == (4.0, 60.0) and "pts_line" not in c[2]


def test_el_top5_tambien_sale_sin_r1():
    h = pd.concat([_hist_variado(12, p, mins=36.0 - p) for p in range(1, 6)], ignore_index=True)
    ps = build_game_highlights(h, home_team_id=100, away_team_id=200, statuses_by_tid={},
                               player_map={}, target_date=FIN, mode=MODE_R1, dprod2=True,
                               per_team=5, line_max_rank=3, r1_range=False)
    assert [p.rank for p in ps] == [1, 2, 3, 4, 5]
    assert all((p.pts_min, p.pts_max) == (10.0, 60.0) for p in ps)


@pytest.mark.parametrize("fecha", [D13, D14, D15])
@pytest.mark.parametrize("dprod2", [True, False])
def test_titulo_sin_porcentaje_y_no_mas_largo(fecha, dprod2):
    con = _dia(fecha, dprod2=dprod2)
    sin = _dia(fecha, dprod2=dprod2)
    sin.highlights_r1_range = False
    a, b = format_players_message(con), format_players_message(sin)
    assert "80%" in a and "80%" not in b
    assert len(b) < len(a)
    assert a.splitlines()[1:] == b.splitlines()[1:]        # solo cambia el título
    if dprod2:
        assert b.splitlines()[0].endswith("(línea 50/50 y rango de sus últimos 10)")


def test_marcador_cuenta_r1_solo_antes_de_la_fecha():
    rec = [_fila_log("g1", 1, "19:00:00", game_date=VISPERA.isoformat()),
           _fila_log("g2", 1, "19:00:00", game_date=FIN.isoformat())]
    played = {("g1", 1): (100, 20.0), ("g2", 1): (100, 20.0)}
    c = ws.evaluate(rec, played, {100: "AAA"}, date(2026, 10, 20))
    assert c == {"line_hits": 2, "line_n": 2, "range_hits": 1, "range_n": 1}


@pytest.mark.parametrize("line_n, final", [
    (90, "líneas 50/50 acertaron 45 de 90"), (20, "muestra insuficiente")])
def test_marcador_de_una_semana_sin_r1_no_menciona_el_80(line_n, final, monkeypatch):
    # Con el rango M activo desde el 30-dic no hay semana entera sin rango al 80%;
    # la rama queda para el caso de que esa fecha se mueva.
    monkeypatch.setattr(ws, "RANGE_M_START_DATE", FIN + timedelta(days=60))
    ini = FIN - timedelta(days=FIN.weekday()) + timedelta(days=7)
    texto = ws.render(ini, ini + timedelta(days=6), {
        "line_hits": 45, "line_n": line_n, "range_hits": 0, "range_n": 0})
    assert texto.endswith(": " + final) and "80%" not in texto


def test_el_monitor_no_mezcla_el_rango_nuevo_con_r1():
    def ev(d, dentro):
        return {"game_date": d.isoformat(), "game_id": "g", "veredicto": "evaluado",
                "games_in_window": 10, "pts_en_rango": dentro}

    evals = [ev(VISPERA, i >= 32) for i in range(100)] + [ev(FIN, True)] * 100
    m = seg.monitor_r1(evals, date(2026, 10, 20))
    assert m["filas_r1"] == 100 and m["cobertura_ultimos_100"] == 0.68
    assert m["veredicto"] == "ALERTA"
