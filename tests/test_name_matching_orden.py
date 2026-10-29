"""Bug de matching de nombres del 2026-10-29 y fix del marcador contra calendario.

Inventario de los PDFs publish del 2026-10-20 al 10-29 (513 filas de la fecha
objetivo): tres nombres sin match, los tres EXISTENTES en el catálogo:

  Yang,Hansen      POR Available x1  catálogo "Yang Hansen"        (orden)
  deLarrea,Sergio  DAL Out       x1  catálogo "Sergio de Larrea"   (parser: "Larrea,Sergio")
  Udeh,Jr.,Ernest  CLE Out       x3  catálogo "Ernest Udeh, Jr."   (parser: "Udeh,Jr.")

El primero es del NameIndex (el catálogo escribe el apellido primero); los
otros dos son del parser, que recortaba el nombre antes de llegar al índice.
Cada caso real entra aquí como test, con sus ids reales.
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import pytest

from nba_predictor.api import daily_predictions as dp
from nba_predictor.api import weekly_scoreboard as ws
from nba_predictor.ingestion.future_schedule import fetch_future_schedule
from nba_predictor.ingestion.injury_report import (
    _PLAYER_PAT,
    _SUFFIX_AFTER_COMMA_PAT,
    _SUFFIX_COMPRESS_PAT,
    NameIndex,
)

_CATALOGO = {
    1642905: "Yang Hansen",
    1643547: "Sergio de Larrea",
    200771: "Sergio Rodriguez",
    1643640: "Ernest Udeh, Jr.",
    1642869: "Tristan da Silva",
    2544: "LeBron James",
    202681: "Kyrie Irving",
}


@pytest.fixture
def idx() -> NameIndex:
    return NameIndex.from_player_map(_CATALOGO)


def _nombre_del_parser(texto_columna: str) -> str:
    """Los mismos pasos que parse_pdf aplica a la columna de jugador."""
    t = _SUFFIX_AFTER_COMMA_PAT.sub(r" \1,", texto_columna)
    t = _SUFFIX_COMPRESS_PAT.sub(r"\1 \2", t)
    m = _PLAYER_PAT.search(t)
    assert m is not None, texto_columna
    return m.group(1).strip()


# ---------------------------------------------------------------------------
# NameIndex: orden del PDF como segundo intento
# ---------------------------------------------------------------------------

def test_yang_hansen_resuelve_por_el_orden_del_pdf(idx):
    assert idx.match("Yang,Hansen") == 1642905


def test_nombre_normal_sigue_resolviendo_por_el_orden_invertido(idx):
    assert idx.match("James,LeBron") == 2544
    assert idx.match("Irving,Kyrie") == 202681


def test_dos_jugadores_distintos_segun_el_orden_es_none_con_warning(caplog):
    idx = NameIndex.from_player_map({1: "Hansen Yang", 2: "Yang Hansen"})
    with caplog.at_level(logging.WARNING):
        assert idx.match("Yang,Hansen") is None
    assert "ambiguo por orden" in caplog.text


def test_ambiguo_en_el_orden_invertido_no_lo_rescata_el_otro_orden(caplog):
    idx = NameIndex.from_player_map({1: "John Smith", 2: "John Smith", 3: "Smith John"})
    with caplog.at_level(logging.WARNING):
        assert idx.match("Smith,John") is None
    assert "Nombre ambiguo" in caplog.text


def test_sin_match_en_ningun_orden_sigue_siendo_warning(idx, caplog):
    with caplog.at_level(logging.WARNING):
        assert idx.match("Sorber,Thomas") is None
    assert "Nombre sin match en el índice" in caplog.text


# ---------------------------------------------------------------------------
# Parser: partícula en minúscula y sufijo entre comas (texto literal del PDF)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("columna, esperado", [
    ("deLarrea,Sergio", "deLarrea,Sergio"),      # antes: "Larrea,Sergio"
    ("daSilva,Tristan", "daSilva,Tristan"),      # antes: "Silva,Tristan"
    ("Udeh,Jr.,Ernest", "Udeh Jr.,Ernest"),      # antes: "Udeh,Jr."
    ("ButlerIII,Jimmy", "Butler III,Jimmy"),     # fix (a), sin cambio
    ("JacksonJr.,Jaren", "Jackson Jr.,Jaren"),   # fix (a), sin cambio
    ("Yang,Hansen", "Yang,Hansen"),
    ("McConnell,T.J.", "McConnell,T.J."),
])
def test_nombre_que_entrega_el_parser(columna, esperado):
    assert _nombre_del_parser(columna) == esperado


@pytest.mark.parametrize("columna, pid", [
    ("deLarrea,Sergio", 1643547),   # DAL, Out el 2026-10-28
    ("Udeh,Jr.,Ernest", 1643640),   # CLE, Out el 24, 26 y 28-oct
    ("daSilva,Tristan", 1642869),   # corpus histórico, 21 apariciones
])
def test_casos_del_inventario_resuelven_de_punta_a_punta(idx, columna, pid):
    assert idx.match(_nombre_del_parser(columna)) == pid


def test_de_larrea_no_cae_en_el_otro_sergio(idx):
    assert idx.match(_nombre_del_parser("deLarrea,Sergio")) != 200771


# ---------------------------------------------------------------------------
# Marcador: la regla del lunes contra el CALENDARIO, no contra lo jugado
# ---------------------------------------------------------------------------

def _juegos(*fechas: str) -> pd.DataFrame:
    return pd.DataFrame({"game_id": [f"00226{i:05d}" for i in range(len(fechas))],
                         "game_date": pd.to_datetime(list(fechas))})


def test_jueves_con_partidos_programados_no_lleva_marcador_aunque_no_esten_jugados():
    """El artefacto del dry-run del 12-nov: lo jugado estaba vacío y el marcador
    salía un jueves. Con el calendario, lunes a miércoles tienen partidos."""
    jueves = date(2026, 11, 12)
    calendario = lambda desde, hasta: {date(2026, 11, 9), date(2026, 11, 10),  # noqa: E731
                                       date(2026, 11, 11)}
    dias = dp._dias_con_partidos(jueves, _juegos(), calendario)
    assert not ws.should_publish(jueves, dias)
    # La regla vieja (lo jugado, aquí vacío) lo habría publicado:
    assert ws.should_publish(jueves, dp._dias_con_partidos(jueves, _juegos(), None))


def test_lunes_no_consulta_el_calendario():
    def no_llamar(desde, hasta):
        raise AssertionError("el lunes no necesita calendario")
    lunes = date(2026, 11, 16)
    assert ws.should_publish(lunes, dp._dias_con_partidos(lunes, _juegos(), no_llamar))


def test_martes_tras_lunes_sin_partidos_lleva_marcador():
    martes = date(2026, 12, 8)                     # el lunes 12-07 no tiene partidos 002
    calendario = lambda desde, hasta: set()        # noqa: E731
    assert ws.should_publish(martes, dp._dias_con_partidos(martes, _juegos(), calendario))


def test_calendario_caido_vuelve_a_lo_jugado_con_warning(caplog):
    def roto(desde, hasta):
        raise RuntimeError("CDN y S3 caídos")
    jueves = date(2026, 11, 12)
    with caplog.at_level(logging.WARNING):
        dias = dp._dias_con_partidos(jueves, _juegos("2026-11-10"), roto)
    assert date(2026, 11, 10) in dias
    assert "Calendario de la semana no disponible" in caplog.text


def test_calendario_pide_la_semana_correcta():
    pedidos = []
    def cal(desde, hasta):
        pedidos.append((desde, hasta))
        return set()
    dp._dias_con_partidos(date(2026, 11, 12), _juegos(), cal)
    assert pedidos == [(date(2026, 11, 9), date(2026, 11, 11))]


def test_weekly_scoreboard_usa_el_calendario():
    class _SinLog:
        def load_player_predictions_log(self, start_date, end_date):
            raise AssertionError("un día que no lleva marcador no lee el log")
    hist = pd.DataFrame(columns=["game_id", "player_id", "team_id", "pts", "minutes"])
    sb = dp._weekly_scoreboard(
        _SinLog(), date(2026, 11, 12), _juegos(), hist, {}, date(2026, 10, 20),
        calendar_fn=lambda d, h: {date(2026, 11, 10)})
    assert sb is None


# ---------------------------------------------------------------------------
# Calendario: include_finished en el lector del schedule CDN
# ---------------------------------------------------------------------------

class _CDNFalso:
    def fetch_season_schedule(self, season):
        juegos = [
            {"gameId": "0022600140", "gameStatus": 3, "gameDateEst": "2026-11-09T00:00:00Z",
             "gameDateTimeEst": "2026-11-09T19:00:00Z", "gameDateTimeUTC": "2026-11-10T00:00:00Z",
             "homeTeam": {"teamId": 1, "teamTricode": "AAA"},
             "awayTeam": {"teamId": 2, "teamTricode": "BBB"}},
            {"gameId": "0022600150", "gameStatus": 1, "gameDateEst": "2026-11-12T00:00:00Z",
             "gameDateTimeEst": "2026-11-12T19:00:00Z", "gameDateTimeUTC": "2026-11-13T00:00:00Z",
             "homeTeam": {"teamId": 3, "teamTricode": "CCC"},
             "awayTeam": {"teamId": 4, "teamTricode": "DDD"}},
        ]
        return None, {"leagueSchedule": {"seasonYear": "2026-27",
                                         "gameDates": [{"games": juegos}]}}


def test_include_finished_es_aditivo():
    desde = date(2026, 11, 9)
    por_defecto = fetch_future_schedule("2026-27", from_date=desde, cdn_client=_CDNFalso())
    calendario = fetch_future_schedule("2026-27", from_date=desde, cdn_client=_CDNFalso(),
                                       include_finished=True)
    assert [g.game_id for g in por_defecto] == ["0022600150"]
    assert [g.game_id for g in calendario] == ["0022600140", "0022600150"]
