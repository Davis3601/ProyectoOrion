"""Rango M de puntos (D-EXP-15): regresión cuantílica lineal + corrección conformal.

Reemplaza al [mín, máx] en el mensaje 2 desde RANGE_M_START_DATE. Medido: 79.8% de
cobertura en 20 505 destacados históricos y 81.5% en 1 144 ya publicados, con un
ancho medio de 17.9 puntos (el [mín, máx] mide 21.2 en esos mismos).

SOLO LECTURA DE CONSTANTES: los coeficientes viven en range_m_v1.json, generados por
scripts/calibrar_rango_m.py con el ajuste de la etapa `confirmar`. No hay sklearn en
el camino de producción ni recalibración en caliente. scripts/calibrar_rango_m.py
comprueba que estas funciones dan los mismos enteros que el experimento.

DÓNDE NO VALE (fuera de la población medida, el rango es None): arranque de
temporada, ventana de menos de 10 jugados, partidos con reporte de lesiones pendiente
o caído, y ranks mayores que RANGE_M_MAX_RANK.

ANTI-LEAKAGE: el llamador entrega solo filas ANTERIORES al partido, como en
player_highlights.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

_MODEL_PATH = Path(__file__).with_name("range_m_v1.json")
_WINDOW = 10
_HALFLIFE = 5
_SEASON_MIN_GAMES = 3


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    return json.loads(_MODEL_PATH.read_text(encoding="utf-8"))


def team_context(
    team_stats: "pd.DataFrame", target_date: date
) -> dict[int, dict[str, float]]:
    """{team_id: def_rating, pace, b2b} al día de target_date.

    Usa compute_team_rolling_ratings, la MISMA fórmula de las features oficiales y
    del experimento, con una fila vacía por equipo fechada en target_date: el
    shift(1) hace que solo vea los 10 partidos anteriores. `team_stats`:
    team_game_stats con game_date, todo anterior a target_date.
    """
    import pandas as pd

    from nba_predictor.features._shared import add_opponent_stats
    from nba_predictor.features.ratings import _STAT_COLS, compute_team_rolling_ratings

    dia = pd.Timestamp(target_date)
    hist = add_opponent_stats(team_stats, _STAT_COLS)
    ultimo = hist.groupby("team_id")["game_date"].max()
    vacias = pd.DataFrame({"team_id": ultimo.index, "game_date": dia,
                           "game_id": [f"_{t}" for t in ultimo.index]})
    r = compute_team_rolling_ratings(pd.concat([hist, vacias], ignore_index=True))
    r = r[r["game_date"] == dia].set_index("team_id")
    ayer = dia - timedelta(days=1)
    return {int(t): {"def_rating": float(r.at[t, "def_rating"]),
                     "pace": float(r.at[t, "poss_rolling"]),
                     "b2b": float(ultimo[t] == ayer)} for t in r.index}


def lost_minutes(
    hist_pgs: "pd.DataFrame", player_id: int, team_id: int, statuses: dict[int, str]
) -> float:
    """min_perdidos de D-EXP-9: por cada compañero Out con rolling >= 25 minutos, su
    rolling x la fracción de los últimos 10 jugados del destacado en que ese
    compañero jugó con el mismo equipo. Una baja ya absorbida pesa 0."""
    from nba_predictor.api.player_highlights import minutes_rolling
    from nba_predictor.config import SPLIT_MIN_MATE_MINUTES

    outs = [int(m) for m, s in statuses.items() if s == "Out" and int(m) != int(player_id)]
    if not outs:
        return 0.0
    jugados = hist_pgs[hist_pgs["minutes"] > 0]
    mios = jugados[jugados["player_id"] == player_id].sort_values(
        "game_date", kind="stable").tail(_WINDOW)
    claves = set(zip(mios["game_id"], mios["team_id"]))
    total = 0.0
    for mate in outs:
        rolling = minutes_rolling(hist_pgs, mate)
        if rolling is None or rolling < SPLIT_MIN_MATE_MINUTES:
            continue
        suyos = jugados[jugados["player_id"] == mate]
        juntos = sum(k in claves for k in zip(suyos["game_id"], suyos["team_id"]))
        total += rolling * juntos / len(claves)
    return float(total)


def player_features(
    hist_pgs: "pd.DataFrame",
    player_id: int,
    team_id: int,
    *,
    target_date: date,
    is_home: bool,
    own: dict[str, float],
    opponent: dict[str, float],
    statuses: dict[int, str],
) -> dict[str, float] | None:
    """Las 13 covariables de M, o None con menos de 10 jugados."""
    from nba_predictor.api.player_highlights import recent_seasons, season_of

    h = hist_pgs[(hist_pgs["player_id"] == player_id) & (hist_pgs["minutes"] > 0)]
    h = h.sort_values("game_date", kind="stable")
    if len(h) < _WINDOW:
        return None
    pts = h["pts"].astype(float)
    ult, mins = pts.tail(_WINDOW), h["minutes"].tail(_WINDOW)
    c1 = float(ult.mean())
    temporada = h["game_date"].map(lambda d: season_of(d.date()))
    actual = pts[temporada == season_of(target_date)]
    previa = pts[temporada == recent_seasons(target_date, 2)[0]]
    if len(actual) >= _SEASON_MIN_GAMES:
        c5 = float(actual.mean())
    else:
        c5 = float(previa.tail(_WINDOW).mean()) if len(previa) else c1
    return {
        "B0_pts": float(ult.median()), "C1_pts": c1,
        "C2_pts": float(pts.ewm(halflife=_HALFLIFE, adjust=True).mean().iloc[-1]),
        "C5_pts": c5,
        "disp_pts": float(np.mean(np.abs(ult - c1))),
        "roll_min": float(mins.mean()), "sd_min": float(mins.std()),
        "opp_def_rating": opponent["def_rating"], "opp_pace": opponent["pace"],
        "is_home": float(is_home), "b2b": own["b2b"],
        "min_perdidos": lost_minutes(hist_pgs, player_id, team_id, statuses),
        "marca_q": float(statuses.get(player_id) == "Questionable"),
    }


def pts_range(features: dict[str, float], model: dict[str, Any] | None = None
              ) -> tuple[float, float]:
    """Rango publicado: cuantiles 10 y 90 ordenados, ± corrección, en enteros
    [ceil, floor] acotados en 0 y extendido hasta contener la línea .5."""
    m = model or load_model()
    q = sorted(m[c]["intercepto"] + sum(b * features[f] for f, b in m[c]["coef"].items())
               for c in ("q10", "q90"))
    if not all(math.isfinite(v) for v in q):
        raise ValueError(f"covariable no finita: {features}")
    lo = max(0.0, float(math.ceil(q[0] - m["correccion"])))
    hi = max(0.0, float(math.floor(q[1] + m["correccion"])))
    c = float(math.ceil(features["B0_pts"]))
    return max(0.0, min(lo, c - 1)), max(hi, c)
