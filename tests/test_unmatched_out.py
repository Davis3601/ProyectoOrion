"""v27 (2026-12-28): bajas Out que no resolvían contra el catálogo.

Inventario de los 64 PDFs de record (2026-10-20 a 12-28, 4 264 filas): dos
nombres sin match, 11 bajas Out perdidas.
  ShannonJr,Terrence     MIN  "Jr" sin punto: el parser lo recortaba a "Jr,Terrence"
  CenacJr.,Christopher   BOS  el catálogo lo tiene como "Chris Cenac Jr."
"""
from __future__ import annotations

import logging

import pytest

from nba_predictor.api.daily_predictions import (
    AvailabilityFlag,
    DailyResult,
    GamePrediction,
    format_daily_message,
)
from nba_predictor.ingestion.injury_report import InjuryStatus, NameIndex, display_pdf_name
from tests.test_name_matching_orden import _nombre_del_parser
from tests.test_team_resolution_and_force import _build, _row

_CATALOGO = {1630545: "Terrence Shannon Jr", 1643416: "Chris Cenac Jr.",
             203082: "Terrence Ross", 203093: "Terrence Jones",
             202710: "Jimmy Butler III", 1643640: "Ernest Udeh, Jr."}


@pytest.fixture
def idx() -> NameIndex:
    return NameIndex.from_player_map(_CATALOGO)


@pytest.mark.parametrize("columna,nombre,pid", [
    ("ShannonJr,Terrence", "Shannon Jr,Terrence", 1630545),
    ("CenacJr.,Christopher", "Cenac Jr.,Christopher", 1643416),
    ("Udeh,Jr,Ernest", "Udeh Jr,Ernest", 1643640),       # entre comas y sin punto
    ("Udeh,Jr.,Ernest", "Udeh Jr.,Ernest", 1643640),     # los de siempre no cambian
    ("ButlerIII,Jimmy", "Butler III,Jimmy", 202710),
])
def test_del_pdf_al_player_id(idx, columna, nombre, pid):
    assert _nombre_del_parser(columna) == nombre
    assert idx.match(nombre) == pid


def test_el_alias_es_explicito_no_una_regla_de_apodos(caplog):
    idx = NameIndex.from_player_map({1: "Chris Paul"})
    with caplog.at_level(logging.WARNING):
        assert idx.match("Paul,Christopher") is None
    assert "sin match" in caplog.text


def test_el_alias_solo_rescata():
    """Si el catálogo trae el nombre completo, gana él."""
    idx = NameIndex.from_player_map({1: "Chris Cenac Jr.", 2: "Christopher Cenac"})
    assert idx.match("Cenac Jr.,Christopher") == 2


def test_display():
    assert display_pdf_name("ShannonJr,Terrence") == "Terrence Shannon Jr"
    assert display_pdf_name("Niederhauser,YanicKonan") == "Yanic Konan Niederhauser"


class TestAvisoEnElMensaje:
    AVISO = "⚠️ Baja PHI sin identificar, fuera del cálculo: Nadie Conocido"

    def test_out_sin_match_se_declara_y_no_dice_sin_bajas(self):
        r = _build([_row("Philadelphia76ers", "Conocido,Nadie")])
        assert r.games[0].away_unmatched_out == ["Nadie Conocido"]
        assert r.games[0].away_absence_ids == []
        msg = format_daily_message(r)
        assert self.AVISO in msg
        assert "Bajas PHI" not in msg
        assert "Bajas NYK: –" in msg

    def test_convive_con_las_bajas_reconocidas(self):
        r = _build([_row("Philadelphia76ers", "Embiid,Joel"),
                    _row("Philadelphia76ers", "Conocido,Nadie")])
        assert f"Bajas PHI: Joel Embiid\n{self.AVISO}" in format_daily_message(r)

    def test_solo_out(self):
        r = _build([_row("Philadelphia76ers", "Conocido,Nadie", InjuryStatus.QUESTIONABLE)])
        assert "sin identificar" not in format_daily_message(r)

    def test_con_feed_caido_no_hay_aviso(self):
        r = _build([_row("Philadelphia76ers", "Conocido,Nadie")], force=True)
        assert "sin identificar" not in format_daily_message(r)

    def test_seguro_en_parse_mode_html(self):
        msg = format_daily_message(_build([_row("Philadelphia76ers", "Conocido,Nadie")]))
        assert not set("<>&") & set(msg)

    def test_sin_casos_el_mensaje_no_cambia(self):
        gp = GamePrediction("BOS", "LAL", "2026-12-29", 0.6, ["A B"], [],
                            AvailabilityFlag.NYS, "v1", nys_tricodes=["LAL"])
        msg = format_daily_message(DailyResult("2026-12-29", [gp], False, None, "v1"))
        assert "Bajas BOS: A B\n⚠️ Disponibilidad LAL sin confirmar\n\n" in msg
