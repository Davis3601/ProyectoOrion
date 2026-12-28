"""D-PROD-3 — cinco destacados por equipo en 1 a 4 mensajes (diseño sellado
2026-11-02T23:29:05Z, anexos y D-EXP-13).

Lo que fijan estos tests:
- antes de TOP5_START_DATE el mensaje 2 es el de v23 byte a byte, ahora dentro
  de una lista de un elemento;
- con D-PROD-3 activo: cinco por equipo, línea .5 solo hasta el rank 3, R1 en
  los cinco, mensajes cortados ENTRE partidos dentro del presupuesto, título y
  marcador en el primero, "(continuación k/n)" en los siguientes, leyenda Q en
  el último;
- la escalera: más de 4 mensajes = vuelta declarada al top 2; un bloque de más
  de 4 000 = ese partido a top 2;
- el log registra lo publicado, rank 1 a 5;
- el marcador cuenta todo y su desglose por rank suma el agregado;
- los monitores vivos separan rank <= 2 de los ranks nuevos.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_predictor.api import daily_predictions as dp
from nba_predictor.api import weekly_scoreboard as ws
from nba_predictor.api.daily_predictions import (
    PLAYERS_MESSAGE_BUDGET,
    AvailabilityFlag,
    DailyResult,
    GamePrediction,
    PlayerHighlight,
    apply_players_length_budget,
    apply_top5_layout,
    format_players_message,
    format_players_messages,
)
from nba_predictor.api.player_predictions_log import build_player_log_rows
from nba_predictor.config import (
    HIGHLIGHTS_PER_TEAM_TOP5,
    LINE_MAX_RANK,
    RANGE_M_MAX_RANK,
    PLAYERS_MAX_MESSAGES,
    TOP5_START_DATE,
)

FIX = Path(__file__).parent / "fixtures"
TOP5 = json.loads((FIX / "dprod3_top5_days.json").read_text(encoding="utf-8"))["dias"]
V2 = json.loads((FIX / "dprod2_budget_days.json").read_text(encoding="utf-8"))["dias"]
GOLDEN_V21 = json.loads((FIX / "dprod2_golden_v21.json").read_text(encoding="utf-8"))["dias"]


def _tip_cdmx(tip_et: str | None) -> str | None:
    """ET -> CDMX en nov-dic (EST, una hora menos); solo ordena los bloques."""
    if not tip_et:
        return None
    h, m = tip_et.split(":")
    return f"{(int(h) - 1) % 24}:{m} CDMX"


def _dia_top5(fecha: str, *, q_rank1: bool = False, scoreboard: str | None = None,
              games: list[dict] | None = None) -> DailyResult:
    gps = []
    for g in games or TOP5[fecha]:
        players = [PlayerHighlight(**p) for p in g["players"]]
        if q_rank1:
            for p in players:
                if p.rank == 1:
                    p.status = "Q"
        gps.append(GamePrediction(
            home_tricode=g["home"], away_tricode=g["away"], game_date=fecha,
            probability_home=0.5, home_absences=[], away_absences=[],
            availability_flag=AvailabilityFlag.OK, model_version="x", game_id=g["game_id"],
            tip_off_cdmx=_tip_cdmx(g.get("tip")), players=players,
            players_data_available=bool(players)))
    return DailyResult(target_date=fecha, games=gps, feed_down=False, feed_down_reason=None,
                       model_version="x", highlights_mode="r1",
                       highlights_prev_season="2025-26", highlights_dprod2=True,
                       highlights_top5=True, scoreboard=scoreboard)


def _lineas_jugador(mensajes: list[str]) -> list[str]:
    return [ln for m in mensajes for ln in m.split("\n") if ln.startswith("• ")]


# ---------------------------------------------------------------------------
# Constantes y activación
# ---------------------------------------------------------------------------

def test_constantes_selladas():
    # Diferida el 2026-11-30 (Antonio): el 18-nov pasó sin activar.
    assert TOP5_START_DATE == date(2027, 1, 11)
    assert HIGHLIGHTS_PER_TEAM_TOP5 == 5
    assert LINE_MAX_RANK == 3            # D-EXP-13: contigüidad de la línea
    assert PLAYERS_MAX_MESSAGES == 4


@pytest.mark.parametrize("fecha", ["2026-12-16", "2027-04-09", "2026-12-23"])
def test_sin_top5_la_lista_es_el_mensaje_de_siempre(fecha):
    """El golden de v21 (dprod2=False) sigue saliendo byte a byte, ahora como
    único elemento de players_messages; players_message es ese mismo texto."""
    from tests.test_dprod2 import _dia

    r = _dia(fecha, dprod2=False)
    apply_players_length_budget(r)
    assert format_players_messages(r) == [GOLDEN_V21[fecha]["message"]]
    assert format_players_message(r) == GOLDEN_V21[fecha]["message"]


def test_sin_destacados_lista_vacia():
    r = DailyResult(target_date="2026-12-23", games=[], feed_down=False,
                    feed_down_reason=None, model_version=None)
    assert format_players_messages(r) == [] and format_players_message(r) == ""


def _hist_equipo(team: int, pids: range, desde="2026-09-01") -> pd.DataFrame:
    filas = []
    for i, pid in enumerate(pids):
        for j in range(12):
            filas.append({"game_id": f"{team}_{j}", "player_id": pid, "team_id": team,
                          "game_date": pd.Timestamp(desde) + pd.Timedelta(days=2 * j),
                          "minutes": 36.0 - i, "fgm": 5 + i % 3, "fg3m": 1 + j % 2,
                          "ftm": 2, "oreb": 1, "dreb": 4, "ast": 3})
    return pd.DataFrame(filas)


class _Store:
    """Seis jugadores por equipo con ventana completa: hay de sobra para 5."""

    def __init__(self):
        self.h = pd.concat([_hist_equipo(100, range(1, 7)), _hist_equipo(200, range(11, 17))],
                           ignore_index=True)

    def load_games(self):
        g = self.h[["game_id", "game_date"]].drop_duplicates()
        return pd.concat([g, pd.DataFrame({"game_id": ["0022600001"],
                                           "game_date": [pd.Timestamp("2026-10-20")]})])

    def load_player_game_stats(self, season=None):
        # Como la tabla real: sin game_date (llega por el JOIN con games).
        h = self.h.drop(columns=["game_date"])
        return h if season == "2026-27" else h.iloc[0:0]

    def load_roster_signals(self, start_date=None, end_date=None):
        raise RuntimeError("sin señales")

    def load_player_predictions_log(self, start_date, end_date):
        return []


_NOMBRES = {pid: f"Jugador {pid}" for pid in list(range(1, 7)) + list(range(11, 17))}


def _attach(target: date):
    from nba_predictor.ingestion.future_schedule import ScheduledGame

    sg = ScheduledGame(game_id="0022699999", game_date=target, home_team_id=100,
                       away_team_id=200, home_tricode="AAA", away_tricode="BBB",
                       season="2026-27")
    gp = GamePrediction(home_tricode="AAA", away_tricode="BBB", game_date=target.isoformat(),
                        probability_home=0.5, home_absences=[], away_absences=[],
                        availability_flag=AvailabilityFlag.OK, model_version="v",
                        game_id="0022699999")
    extra: dict = {}
    dp._attach_highlights(store=_Store(), target_date=target, scheduled=[sg],
                          game_preds=[gp], statuses_by_tid={}, player_map=_NOMBRES,
                          extra=extra, tricode_by_tid={100: "AAA", 200: "BBB"})
    return gp, extra


def test_activacion_por_fecha():
    antes, ex_antes = _attach(TOP5_START_DATE - timedelta(days=1))
    assert ex_antes["dprod2"] is True and ex_antes["top5"] is False
    assert sorted(p.rank for p in antes.players) == [1, 1, 2, 2]

    hoy, ex_hoy = _attach(TOP5_START_DATE)
    assert ex_hoy["top5"] is True
    for lado in ("home", "away"):
        assert [p.rank for p in hoy.players if p.team == lado] == [1, 2, 3, 4, 5]


def test_linea_hasta_el_rank_3_y_sin_rango_desde_el_3():
    gp, _ = _attach(TOP5_START_DATE)
    assert len(gp.players) == 10
    for p in gp.players:
        assert p.games_in_window == 10
        assert (p.pts_line is not None) is (p.rank <= LINE_MAX_RANK)
        # Desde el rango M (D-EXP-15), medido solo en el top 2, los ranks 3 a 5 van
        # sin rango. Hasta v25 este test exigía R1 en los cinco (D-EXP-13).
        if p.rank > RANGE_M_MAX_RANK:
            assert p.pts_min is None and p.pts_max is None


def test_el_endpoint_jamas_fuerza_top5():
    from nba_predictor.api import server

    assert "force_top5" not in inspect.getsource(server.predictions_today)


def test_el_endpoint_devuelve_la_lista_y_conserva_el_singular():
    from nba_predictor.api import server

    fuente = inspect.getsource(server.predictions_today)
    assert '"players_messages": format_players_messages(result)' in fuente
    assert '"players_message": format_players_message(result)' in fuente


# ---------------------------------------------------------------------------
# Formato de los ranks 4 y 5 y corte por bloques, sobre días reales
# ---------------------------------------------------------------------------

def test_rank_4_y_5_mediana_entera_con_r1():
    r = _dia_top5("2026-12-23")
    lineas = {ln for ln in _lineas_jugador(format_players_messages(r))}
    for gp in r.games:
        for p in gp.players:
            if p.rank <= LINE_MAX_RANK or p.games_in_window < 10:
                continue
            tri = gp.home_tricode if p.team == "home" else gp.away_tricode
            esperado = (f"• {p.player_name} ({tri}): {dp._round_half_up(p.pts_median)} pts "
                        f"({dp._round_half_up(p.pts_min)}-{dp._round_half_up(p.pts_max)})")
            assert any(ln.startswith(esperado) for ln in lineas), esperado


@pytest.mark.parametrize("fecha, n_partidos, n_mensajes", [
    ("2026-12-23", 15, 3), ("2026-12-16", 13, 3), ("2026-11-18", 12, 2), ("2026-11-20", 9, 2),
])
def test_dias_reales_mensajes_dentro_del_presupuesto(fecha, n_partidos, n_mensajes):
    r = _dia_top5(fecha)
    apply_top5_layout(r)
    ms = format_players_messages(r)
    assert len(r.games) == n_partidos and len(ms) == n_mensajes
    assert not r.top5_fallback and r.games_top2_by_length == []
    assert all(len(m) <= PLAYERS_MESSAGE_BUDGET for m in ms)
    assert len(_lineas_jugador(ms)) == sum(len(gp.players) for gp in r.games)


def test_corte_entre_partidos_y_cabeceras():
    r = _dia_top5("2026-12-23", scoreboard="📊 Semana 14-20 dic: muestra insuficiente")
    ms = format_players_messages(r)
    n = len(ms)
    assert ms[0].startswith("🏀 Destacados · 23 dic 2026 (últimos 10 · línea 50/50")
    assert ms[0].split("\n")[1].startswith("📊 Semana")
    for k, m in enumerate(ms[1:], start=2):
        assert m.split("\n")[0] == f"🏀 Destacados · 23 dic 2026 (continuación {k}/{n})"
        assert "📊" not in m
    # Cada partido vive entero en un solo mensaje, en el orden del día.
    orden = [f"{gp.away_tricode} @ {gp.home_tricode}"
             for gp in sorted(r.games, key=dp._tip_sort_key)]
    vistos = [ln for m in ms for ln in m.split("\n") if " @ " in ln and not ln.startswith("•")]
    assert vistos == orden
    for gp in r.games:
        bloque = "\n".join(dp._player_block(gp))
        assert sum(bloque in m for m in ms) == 1


def test_leyenda_q_solo_en_el_ultimo_y_pesimista_dentro_del_presupuesto():
    r = _dia_top5("2026-12-23", q_rank1=True,
                  scoreboard="📊 Semana 14-20 dic: líneas 50/50 acertaron 152 de 301 · "
                             "rango 80% cubrió 239 de 298")
    apply_top5_layout(r)
    ms = format_players_messages(r)
    assert all(len(m) <= PLAYERS_MESSAGE_BUDGET for m in ms)
    assert ms[-1].endswith(dp._Q_LEGEND)
    assert all(dp._Q_LEGEND not in m for m in ms[:-1])


def test_singular_es_el_primero_de_la_lista():
    r = _dia_top5("2026-12-23")
    assert format_players_message(r) == format_players_messages(r)[0]


# ---------------------------------------------------------------------------
# Escalera
# ---------------------------------------------------------------------------

def test_mas_de_cuatro_mensajes_vuelve_declarado_al_top2():
    juegos = TOP5["2026-12-23"] + TOP5["2026-12-16"]          # 28 partidos
    r = _dia_top5("2026-12-23", games=juegos)
    assert len(format_players_messages(r)) > PLAYERS_MAX_MESSAGES
    apply_top5_layout(r)
    assert r.top5_fallback
    ms = format_players_messages(r)
    assert len(ms) == 1
    assert ms[0].split("\n")[1] == dp._PLAYERS_TOP2_FALLBACK_LINE
    assert all(p.rank <= 2 for gp in r.games for p in gp.players)


def test_bloque_de_mas_de_4000_cae_a_top2_solo_ese_partido():
    juegos = json.loads(json.dumps(TOP5["2026-11-20"]))
    for p in juegos[0]["players"]:
        p["player_name"] = "X" * 420
    r = _dia_top5("2026-11-20", games=juegos)
    apply_top5_layout(r)
    assert r.games_top2_by_length == [juegos[0]["game_id"]]
    assert all(p.rank <= 2 for p in r.games[0].players)
    assert any(p.rank == 5 for gp in r.games[1:] for p in gp.players)
    assert not r.top5_fallback


def test_equipos_con_menos_de_cinco_se_cuentan_sin_rellenar():
    juegos = json.loads(json.dumps(TOP5["2026-11-20"]))
    g = juegos[0]
    g["players"] = [p for p in g["players"] if not (p["team"] == "home" and p["rank"] > 3)]
    r = _dia_top5("2026-11-20", games=juegos)
    apply_top5_layout(r)
    assert r.players_short_teams == 1
    assert sum(p.team == "home" for p in r.games[0].players) == 3


# ---------------------------------------------------------------------------
# Evidencia y marcador
# ---------------------------------------------------------------------------

def test_log_registra_los_cinco_con_su_linea():
    r = _dia_top5("2026-12-23")
    apply_top5_layout(r)
    filas = build_player_log_rows(r, served_by="rev", model_version="m")
    assert len(filas) == 150
    assert {f["rank"] for f in filas} == {1, 2, 3, 4, 5}
    for f in filas:
        if f["games_in_window"] == 10:
            assert (f["pts_line"] is not None) is (f["rank"] <= LINE_MAX_RANK)
        assert f["rank"] <= 3 or f["pts_line"] is None


def test_marcador_desglose_por_rank_suma_el_agregado():
    inicio = date(2026, 10, 20)

    def fila(gid, pid, rank, linea, lo, hi):
        return {"game_id": gid, "player_id": pid, "rank": rank, "team_tricode": "AAA",
                "pts_line": linea, "pts_min": lo, "pts_max": hi, "games_in_window": 10,
                "game_date": "2026-11-20"}

    rec = [fila("g1", 1, 1, 19.5, 10, 30), fila("g1", 2, None, 9.5, 2, 18),
           fila("g1", 3, 3, 12.5, 5, 20), fila("g1", 4, 4, None, 5, 15),
           fila("g1", 5, 5, None, 0, 8)]
    played = {("g1", p): (100, pts) for p, pts in ((1, 25), (2, 8), (3, 13), (4, 16), (5, 3))}
    agg = ws.evaluate(rec, played, {100: "AAA"}, inicio)
    por = ws.evaluate_by_rank(rec, played, {100: "AAA"}, inicio)
    assert sorted(por) == [1, 3, 4, 5]                # rank None cuenta como 1
    for k in agg:
        assert agg[k] == sum(v[k] for v in por.values())
    assert por[4]["line_n"] == 0 and por[4]["range_n"] == 1


# ---------------------------------------------------------------------------
# Monitores vivos (enmienda de D-PROD-3)
# ---------------------------------------------------------------------------

_SPEC = importlib.util.spec_from_file_location(
    "_seguimiento_d3", Path(__file__).resolve().parent.parent / "scripts"
    / "seguimiento_destacados.py")
seg = importlib.util.module_from_spec(_SPEC)
sys.modules["_seguimiento_d3"] = seg
_SPEC.loader.exec_module(seg)


def _ev(d: str, i: int, rank, *, en_rango=True, linea_ok=True):
    return {"veredicto": "evaluado", "game_date": d, "game_id": f"g{i}", "rank": rank,
            "games_in_window": 10, "pts_en_rango": en_rango, "linea_ok": linea_ok}


def test_monitor_r1_separa_rank_1_2_de_los_nuevos():
    evs = ([_ev("2026-11-20", i, 1 + i % 2, en_rango=True) for i in range(100)]
           + [_ev("2026-11-20", 1000 + i, 3 + i % 3, en_rango=i < 60) for i in range(100)])
    inicio = date(2026, 10, 20)
    top2 = seg.monitor_r1(evs, inicio, seg.RANKS_TOP2)
    nuevos = seg.monitor_r1(evs, inicio, seg.RANKS_R1_NUEVOS)
    assert top2["veredicto"] == "ok" and top2["cobertura_ultimos_100"] == 1.0
    assert nuevos["veredicto"] == "ALERTA" and nuevos["cobertura_ultimos_100"] == 0.6


def test_monitor_linea_reversion_tras_14_dias_fuera():
    evs = []
    for d in range(16):
        dia = (date(2026, 11, 20) + pd.Timedelta(days=d)).isoformat()
        evs += [_ev(dia, d * 1000 + i, 1, linea_ok=False) for i in range(100)]
    res = seg.monitor_linea(evs, seg.RANKS_TOP2)
    assert res["veredicto"] == "REVERSIÓN" and res["dias_fuera_seguidos"] == 16
    assert seg.monitor_linea(evs, seg.RANKS_LINEA_NUEVOS)["veredicto"] == "insuficiente"


def test_monitor_linea_alerta_antes_de_14_y_ok_en_banda():
    evs = []
    for d in range(3):
        dia = (date(2026, 11, 20) + pd.Timedelta(days=d)).isoformat()
        evs += [_ev(dia, d * 1000 + i, 3, linea_ok=i < 70) for i in range(100)]
    assert seg.monitor_linea(evs, (3,))["veredicto"] == "ALERTA"
    mitad = [_ev("2026-11-20", i, 2, linea_ok=i % 2 == 0) for i in range(100)]
    assert seg.monitor_linea(mitad)["veredicto"] == "ok"


def test_monitor_linea_reporta_ventana_incompleta_hasta_llenarse():
    """Definición confirmada el 2026-11-03: sin 100 líneas no hay evaluación, y el
    script lo dice con el conteo; con 100 el campo desaparece."""
    parcial = [_ev("2026-11-12", i, 1) for i in range(37)]
    res = seg.monitor_linea(parcial)
    assert res["veredicto"] == "insuficiente"
    assert res["ventana"] == "ventana incompleta, 37/100"
    assert "ventana" not in seg.monitor_linea([_ev("2026-11-12", i, 1) for i in range(100)])


def test_monitor_linea_dia_sin_partidos_no_rompe_la_racha():
    """Días fuera el 20 y el 22, sin partidos el 21: racha de 2, no de 1."""
    evs = []
    for k, dia in enumerate(["2026-11-20", "2026-11-22"]):
        evs += [_ev(dia, k * 1000 + i, 1, linea_ok=False) for i in range(100)]
    res = seg.monitor_linea(evs)
    assert res["dias_fuera_seguidos"] == 2 and res["veredicto"] == "ALERTA"
