"""Piezas del candidato v2 (D-EXP-16): sin fuga, y vivo == histórico."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_predictor.features import team_strength as ts
from nba_predictor.models import logistic_v2 as v2

_BOX = ("fgm", "fga", "fg3m", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf")


def _liga(n: int = 60, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liga sintética de 4 equipos con 8 jugadores cada uno, en dos temporadas."""
    rng = np.random.default_rng(seed)
    games, rows = [], []
    for i in range(n):
        h, a = [(1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3)][i % 6]
        gid, dia = f"00{i:04d}", pd.Timestamp("2024-03-01") + pd.Timedelta(days=i // 2)
        games.append({"game_id": gid, "season": "2023-24" if i < n // 2 else "2024-25",
                      "game_date": dia, "home_team_id": h, "away_team_id": a,
                      "home_pts": int(rng.integers(90, 130)), "away_pts": int(rng.integers(90, 130)),
                      "neutral_site": 0})
        for t in (h, a):
            for p in range(8):
                if rng.random() < 0.15:
                    continue
                m = 0.0 if rng.random() < 0.1 else float(rng.uniform(5, 38))
                rows.append({"game_id": gid, "team_id": t, "player_id": 10 * t + p,
                             "game_date": dia, "minutes": m,
                             **{c: int(rng.integers(0, 9)) if m else 0 for c in _BOX}})
    return pd.DataFrame(games), pd.DataFrame(rows)


def test_margen_actualiza_a_mano() -> None:
    r = ts.MarginRating(step=0.1, carry=0.5, cap=20, home=3)
    r.start_season("a")
    r.update(1, 2, 13, neutral=False)
    assert r.ratings == {1: pytest.approx(1.0), 2: pytest.approx(-1.0)}
    r.start_season("b")
    assert r.diff(1, 2) == pytest.approx(1.0)
    r.update(1, 2, 60, neutral=True)  # tope 20; esperado 1.0 sin ventaja de local
    assert r.ratings[1] == pytest.approx(0.5 + 0.1 * 19)


def test_margen_no_usa_el_resultado_propio() -> None:
    g, _ = _liga()
    base = ts.margin_rating_diffs(g)
    g2 = g.copy()
    g2.loc[40, ["home_pts", "away_pts"]] = [300, 10]
    nuevo = ts.margin_rating_diffs(g2)
    assert base.iloc[:41].equals(nuevo.iloc[:41])
    assert not base.iloc[41:].equals(nuevo.iloc[41:])


@pytest.mark.parametrize("i", [0, 7, 30, 45, 59])
def test_margen_vivo_igual_al_historico(i: int) -> None:
    g, _ = _liga()
    x = g.iloc[i]
    vivo = ts.margin_rating_live(g, x.home_team_id, x.away_team_id, x.game_date, x.season)
    assert vivo == pytest.approx(ts.margin_rating_diffs(g)[x.game_id], abs=1e-12)


def test_partido_sin_marcador_se_ignora() -> None:
    g, _ = _liga()
    g.loc[len(g)] = {**g.iloc[-1].to_dict(), "game_id": "fut", "home_pts": np.nan}
    assert "fut" not in ts.margin_rating_diffs(g)


@pytest.mark.parametrize("i", [20, 41, 59])
def test_talento_vivo_igual_al_historico(i: int) -> None:
    """Vivo = solo filas anteriores más el partido futuro en team_games."""
    g, p = _liga()
    tg = ts.team_games_long(g)
    hist = ts.rotation_values(ts.player_values(p), tg, "value", current_team_only=True)
    x = g.iloc[i]
    antes = p[p["game_date"] < x.game_date]
    ids = set(antes["game_id"]) | {x.game_id}
    vivo = ts.rotation_values(ts.player_values(antes), tg[tg["game_id"].isin(ids)], "value",
                              current_team_only=True)
    k = ["team_id", "player_id"]
    a = hist[hist["game_id"] == x.game_id].sort_values(k).reset_index(drop=True)
    b = vivo[vivo["game_id"] == x.game_id].sort_values(k).reset_index(drop=True)
    assert len(a) > 8
    pd.testing.assert_frame_equal(a, b)


def test_talento_descuenta_ausentes() -> None:
    rot = pd.DataFrame({"game_id": ["g"] * 3, "team_id": [1, 1, 2], "player_id": [11, 12, 21],
                        "value": [5.0, 3.0, 4.0]})
    s = ts.talent_sum(rot, [("g", 12), ("otro", 11)])
    assert s.to_dict() == {("g", 1): 5.0, ("g", 2): 4.0}
    g = pd.DataFrame({"game_id": ["g"], "home_team_id": [1], "away_team_id": [2]})
    assert ts.home_minus_away(s, g).tolist() == [1.0]


def test_traspasado_deja_de_contar() -> None:
    d = pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-05", "2025-01-02"])
    tg = pd.DataFrame({"game_id": ["a", "b", "c", "x"], "team_id": [1, 1, 1, 2], "game_date": d})
    r = pd.DataFrame({"game_id": ["a", "x"], "team_id": [1, 2], "player_id": [7, 7],
                      "game_date": d[[0, 3]], "value": [4.0, 4.0]})
    todos = ts.rotation_values(r, tg, "value")
    actual = ts.rotation_values(r, tg, "value", current_team_only=True)
    assert set(todos.loc[todos["team_id"] == 1, "game_id"]) == {"b", "c"}
    assert actual[actual["team_id"] == 1].empty


def test_ventana_de_la_rotacion() -> None:
    tg = pd.DataFrame({"game_id": list("abcd"), "team_id": 1,
                       "game_date": pd.date_range("2025-01-01", periods=4)})
    r = pd.DataFrame({"game_id": ["a", "b"], "team_id": 1, "player_id": 7,
                      "game_date": tg["game_date"][:2], "value": [1.0, 2.0]})
    e = ts.rotation_values(r, tg, "value", window=2).set_index("game_id")["value"].to_dict()
    assert e == {"b": 1.0, "c": 2.0, "d": 2.0}  # el valor más reciente, y caduca a los 2


def test_intercepto_iguala_la_tasa_reciente() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(size=n)
    season = np.where(np.arange(n) < 2000, "2018-19", np.where(np.arange(n) < 3000, "2019-20",
                                                               "2020-21"))
    local = np.where(season == "2018-19", 0.8, 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-(x + local)))).astype(int)
    df = pd.DataFrame({"f": x, "season": season, "home_won": y})
    m = v2.fit_v2(df, ("f",))
    rec = df[df["season"] >= "2019-20"]
    assert m.predict(rec).mean() == pytest.approx(rec["home_won"].mean(), abs=1e-6)
    assert m.shift < 0


def test_nan_en_train_es_error() -> None:
    df = pd.DataFrame({"f": [1.0, np.nan], "season": "a", "home_won": [0, 1]})
    with pytest.raises(ValueError, match="NaN"):
        v2.fit_v2(df, ("f",))
    with pytest.raises(ValueError, match="degenerada"):
        v2.intercept_shift(np.zeros(3), np.ones(3))
