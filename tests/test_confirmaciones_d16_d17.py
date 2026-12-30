"""Confirmaciones de D-EXP-16 y D-EXP-17: cerrojos, regla de record y puertas. Sintético."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parent.parent / "scripts"


def _cargar(nombre: str) -> Any:
    sp = importlib.util.spec_from_file_location(f"_tc_{nombre}", _S / f"{nombre}.py")
    m = importlib.util.module_from_spec(sp)
    sys.modules[f"_tc_{nombre}"] = m
    sp.loader.exec_module(m)
    return m


d16 = _cargar("experiment_partidos_v2_d16")
d17 = _cargar("experiment_destacados_d17")
CASOS = [(d16, "CRITERIO_ADJUDICADO", date(2027, 2, 19)), (d17, "LECTURA_D7B", date(2027, 1, 1))]


@pytest.mark.parametrize("mod,marca,_dia", CASOS)
def test_confirmar_esta_bloqueado_hoy(mod: Any, marca: str, _dia: date,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, marca, None)
    monkeypatch.setattr(sys, "argv", ["x", "confirmar"])
    monkeypatch.setattr(mod, "preparar", lambda: pytest.fail("no debe cargar datos"))
    with pytest.raises(SystemExit, match="BLOQUEADA"):
        mod.main()


@pytest.mark.parametrize("mod,marca,dia", CASOS)
def test_cerrojos_uno_a_uno(mod: Any, marca: str, dia: date, tmp_path: Path,
                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(mod, marca, "hecho")
    (tmp_path / "results.json").write_text(json.dumps({"puerta_modelo": {"cruza": True}}))
    assert "faltan partidos" in mod.motivo_bloqueo(date.fromisoformat(mod.CONF_HASTA))
    assert mod.motivo_bloqueo(dia) is None
    (tmp_path / "confirmacion.json").write_text("{}")
    assert "UNA lectura" in mod.motivo_bloqueo(dia)


def test_d16_sin_puerta_no_se_confirma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d16, "OUT_DIR", tmp_path)
    monkeypatch.setattr(d16, "CRITERIO_ADJUDICADO", "hecho")
    (tmp_path / "results.json").write_text(json.dumps({"puerta_modelo": {"cruza": False}}))
    assert "no cruzó" in d16.motivo_bloqueo(date(2027, 3, 1))


def _fila(g: str, hora_utc: str, p: float, home: list[int] | None = None) -> dict:
    return {"game_id": g, "game_date": "2026-12-01", "p_home_win": p,
            "predicted_at_utc": datetime.fromisoformat(f"2026-12-{hora_utc}+00:00"),
            "absences_applied": json.dumps({"home": home or [], "away": [9]})}


def test_servida_de_record_y_partido_ya_iniciado() -> None:
    filas = [_fila("a", "01T19:00:40", 0.6, [1]), _fila("a", "01T21:20:00", 0.9, [1, 2]),
             _fila("b", "01T19:00:40", 0.7), _fila("c", "02T02:00:00", 0.5),
             _fila("d", "01T05:59:00", 0.4)]          # d: servida la víspera en CDMX
    tip = {"a": datetime(2026, 12, 2, 0, tzinfo=timezone.utc),
           "b": datetime(2026, 12, 1, 18, tzinfo=timezone.utc)}
    ref, bajas, fuera = d16.servidas_de_record(filas, tip)
    assert ref.set_index("game_id")["p_ref"].to_dict() == {"a": 0.6, "c": 0.5}
    assert bajas == {("a", 1), ("a", 9), ("c", 9)} and fuera == ["b"]


def test_partido_aplazado_solo_cuenta_el_dia_jugado() -> None:
    filas = [_fila("a", "01T19:00:40", 0.6), {**_fila("a", "05T19:00:40", 0.8),
                                              "game_date": "2026-12-05"}, _fila("x", "01T19:00:40", 0.5)]
    r = d16.del_dia_jugado(filas, {"a": "2026-12-05"})
    assert [(f["game_id"], f["p_home_win"]) for f in r] == [("a", 0.8), ("x", 0.5)]


def test_d16_pasa_solo_si_el_ic_excluye_cero() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 4000)
    y = (rng.random(4000) < p).astype(int)
    m = np.repeat(["x", "y"], 2000)
    assert d16.evaluar_confirmacion(y, np.full(4000, y.mean()), p, m)["pasa"] is True
    assert d16.evaluar_confirmacion(y, p, np.full(4000, y.mean()), m)["pasa"] is False
    assert d16.evaluar_confirmacion(y, p, p, m)["pasa"] is False


def test_variables_a_no_ven_el_resultado_del_dia() -> None:
    dias = pd.date_range("2025-11-01", periods=16, freq="2D")
    games = pd.DataFrame({"game_id": [f"{i:03d}" for i in range(16)], "season": "2025-26",
                          "game_date": dias, "home_team_id": [1, 2] * 8, "away_team_id": [2, 1] * 8,
                          "home_pts": 110, "away_pts": 100, "neutral_site": 0})
    pgs = pd.DataFrame([{"game_id": g, "game_date": d, "team_id": t, "player_id": 10 * t + k,
                         "minutes": 20.0 + k} for g, d in zip(games["game_id"], dias)
                        for t in (1, 2) for k in range(5)])
    a = d16.variables_a(games, pgs, {("015", 10)}).set_index("game_id")
    g2, p2 = games.copy(), pgs.copy()
    g2.loc[15, ["home_pts", "away_pts"]] = [80, 140]
    p2.loc[p2["game_id"] == "015", "minutes"] = 1.0
    b = d16.variables_a(g2, p2, {("015", 10)}).set_index("game_id")
    cols = list(d16.v2.V2_BASE_COLS)
    pd.testing.assert_series_equal(a.loc["015", cols], b.loc["015", cols])
    # 015: visitante el equipo 1, sin el jugador 10 (20 de 110 minutos).
    assert a.at["015", "availability_diff"] == pytest.approx(20 / 110)


def _datos(sesgo_mediana: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    n = 2400
    cols = sorted({c for s in d17.STATS for c in d17.columnas(s)})
    d = pd.DataFrame({c: rng.normal(size=n) for c in cols})
    d["season"] = np.repeat(["a", "b", "c", "d"], n // 4)
    d["player_id"], d["fecha"] = np.arange(n) % 60, "2026-11-20"
    for s in d17.STATS:
        señal = 12 + 2 * rng.normal(size=n)
        d[f"B0_{s}"] = señal + sesgo_mediana
        d[s] = np.maximum(0, np.round(señal + rng.normal(0, 3, n)))
        d[f"min_{s}"], d[f"max_{s}"] = 0.0, 40.0
    return d[d["season"] < "d"], d[d["season"] == "d"].reset_index(drop=True)


def test_d17_confirma_una_mejora_real_y_respeta_las_piezas() -> None:
    tr, c = _datos(sesgo_mediana=5.0)
    out, _ = d17.evaluar_confirmacion(tr, c, {"centro": ["pts", "reb"], "linea": ["pts"],
                                              "rango": ["reb"]})
    assert set(out["centro"]) == {"pts", "reb"} and set(out["rango"]) == {"reb"}
    assert all(k["pasa"] for k in out["centro"].values())
    assert out["rango"]["reb"]["puerta"]["cruza"] and 0.76 <= out["rango"]["reb"]["nuevo"]["cobertura"]


def test_d17_sin_linea_no_se_publica_el_centro_de_puntos() -> None:
    tr, c = _datos(sesgo_mediana=5.0)
    c = c.assign(pts=c["pts"] + 1.5)                  # la línea pasa a acertar de más
    out, _ = d17.evaluar_confirmacion(tr, c, {"centro": ["pts", "reb"], "linea": ["pts"], "rango": []})
    assert out["centro"]["pts"]["pasa"] and not out["linea_pts"]["pasa"]
    assert out["publicable"]["centro"] == ["reb"]


def test_d17_sin_mejora_no_confirma() -> None:
    tr, c = _datos(sesgo_mediana=0.0)
    out, _ = d17.evaluar_confirmacion(tr, c, {"centro": ["ast"], "linea": [], "rango": []})
    assert not out["centro"]["ast"]["pasa"] and out["publicable"]["centro"] == []


def test_bajas_del_log() -> None:
    p = pd.DataFrame({"home_team_id": [1], "away_team_id": [2], "game_date": ["2026-12-01"]},
                     index=["g"])
    b = d17.bajas_del_log({"g": '{"home":[5],"away":[6,7]}', "otro": '{"home":[8]}'}, p)
    assert list(zip(b["team_id"], b["player_id"])) == [(1, 5), (2, 6), (2, 7)]
    assert d17.bajas_del_log({}, p).empty
