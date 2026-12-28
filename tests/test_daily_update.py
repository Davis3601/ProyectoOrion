"""Actualización de las 15:20 (D-PUB-2, sellado 2026-12-28T23:29:19Z)."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from nba_predictor.api import daily_predictions as dp
from nba_predictor.api import daily_update as du
from nba_predictor.api import server as srv
from nba_predictor.config import UPDATE_MIN_DELTA
from nba_predictor.ingestion.future_schedule import ScheduledGame
from nba_predictor.storage.local import LocalDataStore
from tests.test_server import _running_client

DIA = date(2026, 12, 28)
CRON = datetime(2026, 12, 28, 19, 0, 47, tzinfo=timezone.utc)      # 13:00:47 CDMX
AHORA = datetime(2026, 12, 28, 21, 20, tzinfo=timezone.utc)        # 15:20 CDMX
NOMBRES = {1: "Stephen Curry", 2: "Draymond Green", 3: "Devin Booker", 9: "Otro Más"}


def _sg(gid="g1", home="PHX", away="GSW", tip=AHORA + timedelta(hours=5), **k):
    ids = {"PHX": 21, "GSW": 44, "BOS": 38, "CLE": 39}
    return ScheduledGame(game_id=gid, game_date=DIA, home_team_id=ids[home],
                         away_team_id=ids[away], home_tricode=home, away_tricode=away,
                         season="2026-27", tip_off_utc=tip, **k)


def _gp(gid="g1", home="PHX", away="GSW", p=0.664, hid=(), aid=(), **k):
    return dp.GamePrediction(home, away, str(DIA), p, [], [], dp.AvailabilityFlag.OK, "v1",
                             game_id=gid, home_absence_ids=list(hid), away_absence_ids=list(aid),
                             tip_off_cdmx="20:00 CDMX", **k)


def _row(gid="g1", p=0.537, hid=(), aid=(), at=CRON):
    return {"game_id": gid, "game_date": DIA, "p_home_win": p, "predicted_at_utc": at,
            "absences_applied": json.dumps({"home": list(hid), "away": list(aid)})}


def _cmp(gp, row, pending=(), dest=()):
    return du.compare_game(gp, row, pending=set(pending), highlight_ids=set(dest),
                           player_map=NOMBRES, min_delta=UPDATE_MIN_DELTA)


class TestRegla:
    def test_umbral_sellado(self):
        assert UPDATE_MIN_DELTA == 0.02

    @pytest.mark.parametrize("p1,entra", [(0.52, True), (0.48, True), (0.5199, False), (0.5, False)])
    def test_borde_de_dos_puntos(self, p1, entra):
        assert (_cmp(_gp(p=p1, aid=[1]), _row(p=0.5)) is not None) is entra

    def test_sin_cambio_de_bajas_la_probabilidad_no_basta(self):
        assert _cmp(_gp(p=0.9, aid=[1]), _row(p=0.5, aid=[1])) is None

    def test_pendiente_entra_aunque_no_cambie_nada(self):
        g = _cmp(_gp(p=0.537), _row(), pending=["GSW"])
        assert g.reasons == ["pendiente"] and g.pending_before == ["GSW"]

    def test_destacado_out_entra_aunque_no_mueva_dos_puntos(self):
        g = _cmp(_gp(p=0.54, aid=[1]), _row(), dest=[1, 3])
        assert g.reasons == ["destacado"] and g.highlights_out == ["Stephen Curry"]

    def test_nuevas_y_retiradas_por_equipo(self):
        g = _cmp(_gp(p=0.6, hid=[3], aid=[2, 1]), _row(aid=[9]))
        assert g.new_out == {"PHX": ["Devin Booker"], "GSW": ["Draymond Green", "Stephen Curry"]}
        assert g.back == {"GSW": ["Otro Más"]}


class TestRecord:
    def test_la_mas_cercana_a_las_13(self):
        a, b = _row(p=0.1, at=CRON - timedelta(minutes=8)), _row(p=0.2)
        assert du.select_record_rows([a, b], DIA)["g1"]["p_home_win"] == 0.2

    def test_dry_run_de_otro_dia_no_cuenta(self):
        assert du.select_record_rows([_row(at=CRON - timedelta(days=1))], DIA) == {}

    def test_fuera_de_ventana_la_mas_temprana(self):
        a, b = (_row(p=p, at=CRON + timedelta(hours=h)) for p, h in ((0.3, 3), (0.2, 2)))
        assert du.select_record_rows([a, b], DIA)["g1"]["p_home_win"] == 0.2

    def test_texto_iso_de_sqlite(self):
        r = _row(at=CRON.isoformat())
        assert du.select_record_rows([r], DIA)["g1"] is r


class TestMensaje:
    def _res(self, *games, **k):
        return du.UpdateResult(str(DIA), games=list(games), record_time_cdmx="13:00", **k)

    def test_texto_exacto(self):
        g = _cmp(_gp(aid=[1, 2]), _row(), pending=["GSW"], dest=[1])
        assert du.format_update_message(self._res(g)) == (
            "🔄 Actualización de bajas · 28 dic 2026\n\n"
            "GSW @ PHX · 20:00 CDMX\n"
            "PHX 66% — GSW 34% (a las 13:00: PHX 54%)\n"
            "Bajas nuevas GSW: Stephen Curry, Draymond Green\n"
            "Destacado que ya no juega: Stephen Curry\n\n"
            "Predicciones estadísticas — no constituyen consejo de apuestas.")

    def test_pendiente_sin_bajas_lo_dice(self):
        msg = du.format_update_message(self._res(_cmp(_gp(p=0.537), _row(), pending=["GSW"])))
        assert "Reporte GSW recibido: sin bajas nuevas" in msg

    def test_baja_sin_identificar_se_declara(self):
        gp = _gp(p=0.537, away_unmatched_out=["Nadie Conocido"])
        msg = du.format_update_message(self._res(_cmp(gp, _row(), pending=["GSW"])))
        assert "⚠️ Baja GSW sin identificar, fuera del cálculo: Nadie Conocido" in msg
        assert "sin bajas nuevas" not in msg

    def test_sin_partidos_vacio(self):
        assert du.format_update_message(self._res()) == ""

    def test_longitud_quince_partidos_y_html(self):
        g = replace(_cmp(_gp(aid=[1]), _row(), pending=["GSW"]),
                    new_out={"GSW": ["Nombre Apellido Largo"] * 7, "PHX": ["Nombre Largo"] * 7})
        cinco = du.format_update_message(self._res(*[g] * 5))
        lleno = du.format_update_message(self._res(*[g] * 15))
        assert "Bajas nuevas" in cinco and len(cinco) <= dp.PLAYERS_MESSAGE_BUDGET
        assert len(lleno) <= dp.PLAYERS_MESSAGE_BUDGET and du._NO_LISTS_LINE in lleno
        assert not set("<>&") & set(cinco + lleno)


class _Store:
    """Doble del almacén: solo lo que la actualización lee."""

    def __init__(self, rows, dest=()):
        self.rows, self.dest = rows, dest

    def load_predictions_log(self, d):
        if isinstance(self.rows, Exception):
            raise self.rows
        return self.rows

    def load_player_predictions_log(self, a, b):
        return [{"game_id": g, "player_id": p, "predicted_at_utc": CRON} for g, p in self.dest]

    def load_teams(self):
        import pandas as pd
        return pd.DataFrame([{"team_id": 44, "name": "Golden State Warriors"}])


def _build(store, sgs, gps, *, nys=(), feed_down=False, now=AHORA, fetch_error=None):
    """Orquestador con el núcleo sustituido; devuelve (resultado, llamadas al núcleo)."""
    llamadas = []

    def nucleo(d, s, *, scheduled_games=None, with_highlights=True, **k):
        ids = None if scheduled_games is None else {g.game_id for g in scheduled_games}
        llamadas.append((ids, with_highlights))
        return dp.DailyResult(str(d), [g for g in gps if ids is None or g.game_id in ids],
                              feed_down, "x" if feed_down else None, "v1")

    def fetch(**k):
        llamadas.append(k["now_et"])
        assert k["save_raw"] is False
        if fetch_error:
            raise fetch_error
        return {}, set(nys), {}, []

    with (patch.object(dp, "build_daily_predictions", nucleo),
          patch.object(dp, "_fetch_absences", fetch)):
        r = du.build_daily_update(DIA, store, season="2026-27", version_name="v1",
                                  player_map=NOMBRES, now_utc=now, scheduled_games=sgs)
    return r, llamadas


class TestOrquestacion:
    def test_solo_partidos_sin_empezar(self):
        sgs = [_sg("g1"), _sg("g2", "BOS", "CLE", tip=AHORA),              # empieza justo ahora
               _sg("g3", "BOS", "CLE", tip=None, tip_off_tbd=True), _sg("g4", "BOS", "CLE")]
        filas = [_row(g) for g in ("g1", "g2", "g3")]                      # g4 sin fila
        r, ll = _build(_Store(filas), sgs, [_gp(aid=[1])])
        assert ll[0] == ({"g1"}, False)                                    # sin destacados
        assert (r.evaluated, r.skipped) == (1, 3)
        assert [g.game_id for g in r.games] == ["g1"]
        assert [g.game_id for g in r.published.games] == ["g1"]

    def test_relee_el_corte_de_la_servida_de_record(self):
        r, ll = _build(_Store([_row()]), [_sg()], [_gp(p=0.537)], nys=[44])
        assert ll[1] == CRON
        assert r.games[0].reasons == ["pendiente"]

    def test_si_no_se_puede_releer_quedan_las_otras_reglas(self):
        r, _ = _build(_Store([_row()]), [_sg()], [_gp(aid=[1])], fetch_error=RuntimeError("403"))
        assert r.pending_known is False and r.games[0].reasons == ["bajas"]

    def test_sigue_pendiente_no_entra_y_se_cuenta(self):
        r, _ = _build(_Store([_row()]), [_sg()], [_gp(aid=[1], nys_tricodes=["GSW"])], nys=[44])
        assert r.games == [] and r.still_pending == ["GSW"]

    def test_feed_caido_no_publica(self):
        r, _ = _build(_Store([_row()]), [_sg()], [_gp()], feed_down=True)
        assert r.feed_down and du.format_update_message(r) == ""

    def test_destacado_publicado(self):
        r, _ = _build(_Store([_row()], dest=[("g1", 1)]), [_sg()], [_gp(p=0.54, aid=[1])])
        assert r.games[0].reasons == ["destacado"]

    def test_rescate_sin_filas(self):
        r, ll = _build(_Store([]), [_sg()], [_gp()])
        assert r.rescue and ll == [({"g1"}, True)]                         # con destacados
        lineas = du.format_update_message(r).split("\n")
        assert lineas[0] == "🏀 Predicciones NBA · 28 dic 2026" and lineas[1] == du._LATE_LINE

    def test_dia_sin_partidos_no_es_rescate(self):
        r, _ = _build(_Store([]), [], [])
        assert not r.rescue and du.format_update_message(r) == ""

    def test_log_ilegible_no_es_rescate(self):
        with pytest.raises(RuntimeError, match="BigQuery"):
            _build(_Store(RuntimeError("BigQuery caído")), [_sg()], [_gp()])


class TestEndpoint:
    def _get(self, result):
        with (_running_client() as c, patch.object(srv, "build_daily_update", return_value=result),
              patch.object(srv, "write_predictions_log") as wp,
              patch.object(srv, "write_player_predictions_log") as wj):
            return c.get("/predictions/update?date=2026-12-28").json(), wp, wj

    def test_actualizacion_registra_solo_lo_publicado(self):
        r, _ = _build(_Store([_row()]), [_sg()], [_gp(aid=[1])])
        body, wp, wj = self._get(r)
        assert body["update_message"].startswith("🔄") and body["players_message"] == ""
        assert "published" not in body["data"]
        assert [f["game_id"] for f in wp.call_args[0][1]] == ["g1"]
        wj.assert_not_called()

    def test_sin_cambios_no_registra_nada(self):
        r, _ = _build(_Store([_row()]), [_sg()], [_gp(p=0.537)])
        body, wp, wj = self._get(r)
        assert body["update_message"] == ""
        wp.assert_not_called()
        wj.assert_not_called()

    def test_rescate_registra_los_dos_logs(self):
        r, _ = _build(_Store([]), [_sg()], [_gp()])
        body, wp, wj = self._get(r)
        assert "Publicación tardía" in body["update_message"] and body["data"]["rescue"]
        wp.assert_called_once()
        wj.assert_called_once()


def test_lector_local_ida_y_vuelta(tmp_path):
    s = LocalDataStore(db_path=tmp_path / "x.sqlite", raw_dir=tmp_path)
    s.save_predictions_log([{**_row(), "game_date": str(DIA), "home_team": "PHX",
                             "away_team": "GSW", "model_version": "v1", "served_by": "t"}])
    filas = du.select_record_rows(s.load_predictions_log(DIA), DIA)
    assert filas["g1"]["p_home_win"] == 0.537
    assert s.load_predictions_log(date(2026, 12, 29)) == []


def test_lector_de_nube_no_usa_to_dataframe():
    """Capa 5: la SA del endpoint no tiene readsessions."""
    import inspect

    from nba_predictor.storage.cloud import CloudDataStore
    src = inspect.getsource(CloudDataStore.load_predictions_log)
    assert "to_dataframe(" not in src and "@dia" in src
