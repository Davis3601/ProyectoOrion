"""Rango M en producción (D-EXP-15, v26): activación, dónde NO sale, título y monitor.

La equivalencia numérica con el experimento, sobre los destacados publicados, la
comprueba scripts/calibrar_rango_m.py (necesita BigQuery). Aquí: lógica pura.
"""
from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_predictor.api import daily_predictions as dp
from nba_predictor.api import range_model as rm
from nba_predictor.api import weekly_scoreboard as ws
from nba_predictor.api.daily_predictions import AvailabilityFlag, format_players_message
from nba_predictor.api.player_highlights import MODE_R1, build_game_highlights
from nba_predictor.config import R1_RANGE_END_DATE, RANGE_M_START_DATE
from test_dprod2 import (
    _NOMBRES,
    D13,
    _dia,
    _fila_log,
    _hist_basico,
    _sg_gp,
    _StoreAttach,
)

_SPEC = importlib.util.spec_from_file_location(
    "seguimiento_destacados",
    Path(__file__).parent.parent / "scripts" / "seguimiento_destacados.py")
seg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(seg)

M = RANGE_M_START_DATE
CTX = {t: {"def_rating": 112.0, "pace": 99.0, "b2b": 0.0} for t in (100, 200)}


def _equipos(target: date, n: int = 12, equipos=(100, 200)) -> pd.DataFrame:
    """Partidos entre los dos equipos, el último la víspera de target."""
    filas = []
    for i in range(n):
        for t, h in zip(equipos, (1, 0)):
            filas.append({"game_id": f"t{i}", "team_id": t, "is_home": h,
                          "game_date": pd.Timestamp(target) - timedelta(days=2 * (n - i) - 1),
                          "fgm": 40 + (i + t) % 5, "fg3m": 12, "fga": 88 + i % 3, "fta": 20,
                          "oreb": 10, "dreb": 33, "tov": 13, "ftm": 16})
    return pd.DataFrame(filas)


class _Store(_StoreAttach):
    def load_games(self):
        t = _equipos(M)[["game_id", "game_date"]].drop_duplicates()
        return pd.concat([super().load_games(), t], ignore_index=True)

    def load_team_game_stats(self, season=None, team_id=None):
        d = _equipos(M).drop(columns="game_date")
        return d if season == "2026-27" else d.iloc[0:0]


def _attach(store, target, flag=AvailabilityFlag.OK, **kw):
    sg, gp = _sg_gp(target)
    gp.availability_flag = flag
    extra: dict = {}
    dp._attach_highlights(store=store, target_date=target, scheduled=[sg], game_preds=[gp],
                          statuses_by_tid={100: {50: "Out"}}, player_map=_NOMBRES, extra=extra,
                          tricode_by_tid={100: "AAA", 200: "BBB"}, **kw)
    return gp, extra


# ── Activación y ausencia declarada ──

def test_se_activa_justo_en_la_fecha_y_solo_cambia_el_rango():
    antes, ea = _attach(_Store(outs={}), M - timedelta(days=1))
    desde, ed = _attach(_Store(outs={}), M)
    assert R1_RANGE_END_DATE <= M
    assert ea["range_m"] is False and ed["range_m"] is True
    assert all(p.pts_min is not None for p in desde.players)
    k = [(p.player_id, p.rank, p.pts_line, p.pts_median, p.reb_median) for p in antes.players]
    assert k == [(p.player_id, p.rank, p.pts_line, p.pts_median, p.reb_median)
                 for p in desde.players]


@pytest.mark.parametrize("flag", [AvailabilityFlag.NYS, AvailabilityFlag.FEED_DOWN])
def test_sin_rango_si_el_reporte_no_esta_confirmado(flag):
    gp, _ = _attach(_Store(outs={}), M, flag=flag)
    assert gp.players and all(p.pts_min is None and p.pts_max is None for p in gp.players)
    assert any(p.pts_line is not None for p in gp.players)


def test_sin_stats_de_equipo_hay_destacados_sin_rango():
    class _Roto(_Store):
        def load_team_game_stats(self, season=None, team_id=None):
            raise RuntimeError("caído")

    gp, extra = _attach(_Roto(outs={}), M)
    assert extra["range_m"] is True and gp.players
    assert all(p.pts_min is None for p in gp.players)


def test_ranks_3_a_5_y_ventana_corta_sin_rango():
    h = pd.concat([_hist_basico(12, p, mins=36.0 - p, desde="2026-11-20") for p in (1, 3, 4, 5)]
                  + [_hist_basico(6, 2, mins=35.5, desde="2026-11-20")], ignore_index=True)
    ps = build_game_highlights(h, home_team_id=100, away_team_id=200, statuses_by_tid={},
                               player_map={}, target_date=M, mode=MODE_R1, dprod2=True,
                               per_team=5, r1_range=False, range_m=True, team_ctx=CTX)
    con = {p.player_id: p.pts_min is not None for p in ps}
    assert [p.player_id for p in ps][:2] == [2, 1]
    assert con == {2: False, 1: True, 3: False, 4: False, 5: False}


def test_ningun_valor_usa_el_partido_del_dia():
    a, _ = _attach(_Store(outs={}), M)
    b, _ = _attach(_Store(outs={}, del_dia=M), M)
    assert [vars(p) for p in a.players] == [vars(p) for p in b.players]


def test_el_regimen_de_arranque_no_usa_m():
    _, extra = _attach(_Store(outs={}), M, force_mode="regimen")
    assert extra["range_m"] is False


# ── Covariables ──

def test_contexto_de_equipo_ultimos_diez_y_b2b():
    t = _equipos(M)
    c = rm.team_context(t, M)
    assert set(c) == {100, 200} and c[100]["b2b"] == 1.0
    viejo = t.copy()
    viejo.loc[viejo["game_id"].isin(["t0", "t1"]), "fgm"] = 5      # fuera de los 10 últimos
    assert rm.team_context(viejo, M) == c
    assert rm.team_context(t, M + timedelta(days=1))[100]["b2b"] == 0.0
    d = t[(t["team_id"] == 200) & ~t["game_id"].isin(["t0", "t1"])]
    pts = (2 * d["fgm"] + d["fg3m"] + d["ftm"]).mean()
    assert c[100]["def_rating"] == pytest.approx(100 * pts / c[100]["pace"])


def test_covariables_a_mano():
    h = _hist_basico(14, 1, desde="2026-11-20")
    h["pts"] = [10, 30] * 7
    h["minutes"] = np.arange(20, 34, dtype=float)
    mate = _hist_basico(14, 9, desde="2026-11-20", mins=30.0)
    mate["game_id"] = h["game_id"].to_numpy()
    f = rm.player_features(pd.concat([h, mate.tail(4)], ignore_index=True), 1, 100, target_date=M,
                           is_home=True, own=CTX[100], opponent=CTX[200],
                           statuses={9: "Out", 1: "Questionable"})
    assert (f["B0_pts"], f["C1_pts"], f["C5_pts"], f["disp_pts"]) == (20, 20, 20, 10)
    assert f["roll_min"] == 28.5 and f["sd_min"] == pytest.approx(np.std(range(10), ddof=1))
    assert f["min_perdidos"] == pytest.approx(30.0 * 0.4)          # juntos 4 de sus 10
    assert (f["marca_q"], f["is_home"]) == (1.0, 1.0)
    w = 0.5 ** (np.arange(14)[::-1] / 5)
    assert f["C2_pts"] == pytest.approx((h["pts"] * w).sum() / w.sum())
    assert rm.player_features(h.tail(9), 1, 100, target_date=M, is_home=True, own=CTX[100],
                              opponent=CTX[200], statuses={}) is None


def test_media_de_temporada_con_menos_de_tres_partidos_usa_la_anterior():
    prev = _hist_basico(12, 1, desde="2026-03-01", pts=30)
    act = _hist_basico(2, 1, desde="2026-12-01", pts=10)
    f = rm.player_features(pd.concat([prev, act], ignore_index=True), 1, 100, target_date=M,
                           is_home=False, own=CTX[100], opponent=CTX[200], statuses={})
    assert f["C5_pts"] == 30.0


def test_rango_entero_ordenado_y_con_la_linea_dentro():
    f = dict.fromkeys(rm.load_model()["q10"]["coef"], 0.0) | {"B0_pts": 20.0}

    def modelo(a, b, corr=0.5):
        return {"q10": {"intercepto": a, "coef": {}}, "q90": {"intercepto": b, "coef": {}},
                "correccion": corr}

    assert rm.pts_range(f, modelo(10.2, 30.9)) == (10.0, 31.0)
    assert rm.pts_range(f, modelo(30.9, 10.2)) == (10.0, 31.0)     # cuantiles cruzados
    assert rm.pts_range(f, modelo(25.0, 30.0)) == (19.0, 30.0)     # la línea 19.5 queda dentro
    assert rm.pts_range(f, modelo(-5.0, 30.0))[0] == 0.0
    with pytest.raises(ValueError):
        rm.pts_range(f, modelo(float("nan"), 30.0))


def test_el_modelo_versionado_es_el_confirmado():
    m = rm.load_model()
    assert (m["n_ajuste"], m["n_calibracion"], m["calibra"]) == (21891, 3537, "2025-26")
    assert m["correccion"] == pytest.approx(0.11913330420446044)
    assert len(m["q10"]["coef"]) == len(m["q90"]["coef"]) == 13


# ── Mensaje, marcador y monitor ──

def test_titulo_con_80_solo_si_alguna_linea_lleva_rango():
    r = _dia(D13, dprod2=True)
    r.highlights_r1_range, r.highlights_range_m = False, True
    assert format_players_message(r).splitlines()[0].endswith(
        "(últimos 10 · línea 50/50 y rango de puntos al 80%)")
    for g in r.games:
        for p in g.players:
            p.pts_min = p.pts_max = None
    msg = format_players_message(r)
    assert msg.splitlines()[0].endswith("(últimos 10 · línea 50/50)") and "80%" not in msg


def test_el_marcador_cuenta_r1_y_m_pero_no_el_minimo_maximo():
    dias = [R1_RANGE_END_DATE - timedelta(days=1), R1_RANGE_END_DATE, M]
    rec = [_fila_log(f"g{i}", 1, "19:00:00", game_date=d.isoformat()) for i, d in enumerate(dias)]
    rec.append(_fila_log("g9", 1, "19:00:00", game_date=M.isoformat(), pts_min=None, pts_max=None))
    played = {(r["game_id"], 1): (100, 20.0) for r in rec}
    c = ws.evaluate(rec, played, {100: "AAA"}, date(2026, 10, 20))
    assert c["line_n"] == 4 and c["range_n"] == (2 if M > R1_RANGE_END_DATE else 3)


def test_monitor_de_300():
    def ev(d, dentro, rank=1):
        return {"game_date": d.isoformat(), "game_id": "g", "veredicto": "evaluado",
                "games_in_window": 10, "pts_en_rango": dentro, "rank": rank}

    previos = [ev(M - timedelta(days=1), False)] * 50 + [ev(M, False, rank=4)] * 50
    casi = previos + [ev(M, True)] * 299 + [ev(M, None)] * 9
    assert seg.monitor_rango_m(casi)["ventana"] == "ventana incompleta, 299/300"
    ok = seg.monitor_rango_m(previos + [ev(M, i >= 84) for i in range(300)])       # 72%
    mal = seg.monitor_rango_m(previos + [ev(M, i >= 85) for i in range(300)])      # 71.7%
    assert ok["veredicto"] == "ok" and mal["veredicto"] == "REVERSIÓN"
