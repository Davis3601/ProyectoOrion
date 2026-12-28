"""Regla del 2026-11-30 — fuera del régimen de arranque, la pretemporada deja de
contar como observación de la temporada (D-PRE-10 acotado).

Casos reales que la destaparon (seguimiento del 2026-11-30): Kennedy Chandler
(PHX) salió como destacado 15 de 15 veces desde el 1-nov y Kevin Porter Jr.
(MIL) 14 de 14 sin jugar ninguna. Su única observación de 2026-27 era la
pretemporada; sus minutos de abril (con otro equipo) los mantenían dentro de
los 250 días de recencia.

Contraejemplo que fija por qué el injury report SÍ sigue contando: Brandon
Ingram (LAC) volvió de lesión el 2026-11-23 sin un solo partido previo de la
temporada, figurando a diario en el reporte, y jugó 27 minutos ese día. Una
regla de "al menos un partido de temporada regular" lo habría quitado.

Medido sobre los 596 destacados publicados del 10 al 30-nov: la regla quita
exactamente 20 (Porter 10, Chandler 10) y conserva a Ingram.

Ids reales: Chandler 1631113, Porter Jr. 1629645, Ingram 1627742; PHX
1610612756, MIL 1610612749, ORL 1610612753, LAC 1610612746, UTA 1610612762,
TOR 1610612761.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd

from nba_predictor.api.player_highlights import (
    MODE_R1,
    MODE_REGIMEN,
    observed_this_season,
    rank_team_candidates,
)

PHX, MIL, ORL, LAC, UTA, TOR = (1610612756, 1610612749, 1610612753, 1610612746,
                                1610612762, 1610612761)
CHANDLER, PORTER, INGRAM = 1631113, 1629645, 1627742
REGULAR_2026 = 1642998   # sintético: jugó partidos oficiales de 2026-27 con PHX
T_OBS = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


def _filas(pid, tid, n, *, minutes, desde, gid0, prefijo="00225"):
    return pd.DataFrame({
        "player_id": [pid] * n,
        "team_id": [tid] * n,
        "game_id": [f"{prefijo}{gid0 + i:05d}" for i in range(n)],
        "game_date": pd.date_range(desde, periods=n, freq="2D"),
        "minutes": [minutes] * n,
        "pts": [15.0] * n, "reb": [4.0] * n, "ast": [3.0] * n, "fg3m": [1.0] * n,
    })


def _senal(pid, tid, d, *, source, ref):
    return {"player_id": pid, "team_id": tid, "source": source, "ref_id": ref,
            "game_date": date.fromisoformat(d), "observed_at": T_OBS}


def _hist():
    """Abril de 2026: Chandler con UTA (11 partidos, como en la tabla real),
    Porter con MIL, Ingram con TOR. REGULAR_2026 juega con PHX en noviembre."""
    return pd.concat([
        _filas(CHANDLER, UTA, 11, minutes=34.0, desde="2026-03-20", gid0=0),
        _filas(PORTER, MIL, 10, minutes=33.0, desde="2026-03-20", gid0=100),
        _filas(INGRAM, TOR, 10, minutes=32.0, desde="2026-03-20", gid0=200),
        _filas(REGULAR_2026, PHX, 10, minutes=25.0, desde="2026-10-21", gid0=300,
               prefijo="00226"),
    ], ignore_index=True)


def _senales():
    filas = [
        _senal(CHANDLER, PHX, "2026-10-16", source="preseason", ref="0012600063"),
        _senal(PORTER, MIL, "2026-10-14", source="preseason", ref="0012600050"),
        _senal(INGRAM, LAC, "2026-10-14", source="preseason", ref="0012600064"),
        _senal(REGULAR_2026, PHX, "2026-10-10", source="preseason", ref="0012600010"),
    ]
    # Ingram en el injury report de LAC a diario hasta la víspera de su regreso.
    for d in pd.date_range("2026-10-24", "2026-11-22", freq="D"):
        filas.append(_senal(INGRAM, LAC, d.date().isoformat(), source="injury_report",
                            ref=f"{d.date().isoformat()}_11_45PM"))
    return pd.DataFrame(filas)


def _ids(team, target, mode, senales=None):
    return [c["player_id"] for c in rank_team_candidates(
        _hist(), team, {}, target_date=target,
        roster_signals=_senales() if senales is None else senales, mode=mode)]


def test_chandler_no_es_candidato_de_phx_fuera_del_regimen():
    assert CHANDLER not in _ids(PHX, date(2026, 11, 29), MODE_R1)


def test_porter_no_es_candidato_de_mil_fuera_del_regimen():
    assert PORTER not in _ids(MIL, date(2026, 11, 20), MODE_R1)


def test_ingram_sigue_siendo_candidato_por_el_injury_report():
    """El día de su regreso (23-nov) no tiene ningún partido de 2026-27, pero
    el reporte lo nombra con LAC: sigue en la plantilla."""
    assert INGRAM in _ids(LAC, date(2026, 11, 23), MODE_R1)


def test_quien_jugo_esta_temporada_sigue_siendo_candidato():
    assert REGULAR_2026 in _ids(PHX, date(2026, 11, 29), MODE_R1)


def test_en_el_regimen_la_pretemporada_sigue_contando():
    """D-PRE-10 intacto en el arranque: el primer día de temporada nadie tiene
    filas de 2026-27 y la pretemporada es la única observación disponible."""
    assert CHANDLER in _ids(PHX, date(2026, 10, 25), MODE_REGIMEN)
    assert PORTER in _ids(MIL, date(2026, 10, 25), MODE_REGIMEN)


def test_sin_modo_el_comportamiento_no_cambia():
    """mode=None (llamadores y tests previos a D-PRE-11): la pretemporada cuenta."""
    assert CHANDLER in _ids(PHX, date(2026, 11, 29), None)


def test_sin_senales_el_filtro_no_se_aplica():
    """Degradación de D-PRE-10, intacta: si roster_signals no carga, la regla no
    vacía el mensaje 2 por un fallo de carga (vuelve a D-PRE-6). Sin señales el
    equipo actual de Chandler es el de su última fila jugada (UTA, abril)."""
    vacio = _senales().iloc[0:0]
    assert CHANDLER in _ids(UTA, date(2026, 11, 29), MODE_R1, senales=vacio)
    assert REGULAR_2026 in _ids(PHX, date(2026, 11, 29), MODE_R1, senales=vacio)


def test_observed_this_season_sin_pretemporada():
    hist, sen, d = _hist(), _senales(), date(2026, 11, 29)
    con = observed_this_season(hist, sen, d)
    sin = observed_this_season(hist, sen, d, include_preseason=False)
    assert {CHANDLER, PORTER, INGRAM, REGULAR_2026} <= con
    assert CHANDLER not in sin and PORTER not in sin
    assert INGRAM in sin and REGULAR_2026 in sin


def test_una_senal_de_injury_report_vieja_no_cuenta():
    """Solo la temporada en curso: un reporte de abril de 2026 no observa 2026-27."""
    sen = pd.concat([_senales(), pd.DataFrame([_senal(
        CHANDLER, PHX, "2026-04-10", source="injury_report", ref="2026-04-10_01_00PM")])],
        ignore_index=True)
    assert CHANDLER not in _ids(PHX, date(2026, 11, 29), MODE_R1, senales=sen)
