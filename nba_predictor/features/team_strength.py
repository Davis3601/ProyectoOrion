"""Fuerza de equipo con memoria larga — candidato v2 (D-EXP-16). NO usado en producción.

B-limpia solo mira los últimos 10 partidos. Aquí hay dos piezas que recuerdan más:

- MarginRating: tipo ELO, pero aprende de la DIFERENCIA DE PUNTOS y no solo de quién
  gana. Cada partido corrige el rating de los dos equipos según el error de lo esperado.
- rotation_values / talent_sum: calidad de la rotación reciente, descontando ausentes.

Una sola implementación para histórico y vivo: el partido futuro entra como una fila
más de `team_games`, así que no hay dos fórmulas que puedan divergir.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Fijados con 2016-17..2019-20 (medición exploratoria del 2026-12-29); jamás con las
# temporadas de validación.
MARGIN_STEP = 0.03
MARGIN_CARRY = 0.80
# Tope de la diferencia: una paliza de 40 no informa el doble que una de 20.
MARGIN_CAP = 20.0
MARGIN_HOME = 2.8

TALENT_WINDOW = 20
TALENT_MIN_GAMES = 3
# Game Score por minuto que daría un suplente cualquiera (nivel de reemplazo).
REPLACEMENT_PER_MIN = 0.25


@dataclass
class MarginRating:
    """Ratings en puntos (0 = equipo medio). Predecir SIEMPRE antes de actualizar."""

    step: float = MARGIN_STEP
    carry: float = MARGIN_CARRY
    cap: float = MARGIN_CAP
    home: float = MARGIN_HOME
    ratings: dict[int, float] = field(default_factory=dict)
    season: str | None = None

    def start_season(self, season: str) -> None:
        """Al cambiar de temporada, los ratings encogen hacia la media (0)."""
        if self.season is not None and season != self.season:
            self.ratings = {t: r * self.carry for t, r in self.ratings.items()}
        self.season = season

    def diff(self, home_id: int, away_id: int) -> float:
        return self.ratings.get(home_id, 0.0) - self.ratings.get(away_id, 0.0)

    def update(self, home_id: int, away_id: int, margin: float, neutral: bool) -> None:
        esperado = self.diff(home_id, away_id) + (0.0 if neutral else self.home)
        error = float(np.clip(margin, -self.cap, self.cap)) - esperado
        self.ratings[home_id] = self.ratings.get(home_id, 0.0) + self.step * error
        self.ratings[away_id] = self.ratings.get(away_id, 0.0) - self.step * error


def _played(games: pd.DataFrame) -> pd.DataFrame:
    g = games.dropna(subset=["home_pts", "away_pts"]).copy()
    g["game_date"] = pd.to_datetime(g["game_date"])
    return g.sort_values(["game_date", "game_id"], kind="stable")


def margin_rating_diffs(games: pd.DataFrame) -> pd.Series:
    """Diferencia de rating local - visitante ANTES de cada partido (índice game_id)."""
    r, out = MarginRating(), {}
    for g in _played(games).itertuples(index=False):
        r.start_season(g.season)
        out[g.game_id] = r.diff(g.home_team_id, g.away_team_id)
        r.update(g.home_team_id, g.away_team_id, g.home_pts - g.away_pts, bool(g.neutral_site))
    return pd.Series(out, name="margin_rating_diff", dtype=float)


def margin_rating_live(games: pd.DataFrame, home_id: int, away_id: int, game_date: object,
                       season: str) -> float:
    """La misma diferencia para un partido futuro: solo partidos anteriores a su fecha."""
    g = _played(games)
    r = MarginRating()
    for x in g[g["game_date"] < pd.Timestamp(game_date)].itertuples(index=False):
        r.start_season(x.season)
        r.update(x.home_team_id, x.away_team_id, x.home_pts - x.away_pts, bool(x.neutral_site))
    r.start_season(season)
    return r.diff(home_id, away_id)


# ---------------------------------------------------------------------------
# Talento
# ---------------------------------------------------------------------------

def player_values(stats: pd.DataFrame) -> pd.DataFrame:
    """Añade 'value': media de los últimos 20 jugados (el propio incluido) del Game Score
    sobre reemplazo, mínimo 0. Las filas sin minutos heredan el último valor.

    INCLUYE el partido de la fila: quien la use para predecir debe tomar filas de
    partidos ANTERIORES, que es lo que hace rotation_values.
    """
    s = stats.copy()
    s["game_date"] = pd.to_datetime(s["game_date"])
    s = s.sort_values(["player_id", "game_date", "game_id"], kind="stable")
    pts = 2 * s["fgm"] + s["fg3m"] + s["ftm"]
    gmsc = (pts + 0.4 * s["fgm"] - 0.7 * s["fga"] - 0.4 * (s["fta"] - s["ftm"]) + 0.7 * s["oreb"]
            + 0.3 * s["dreb"] + s["stl"] + 0.7 * s["ast"] + 0.7 * s["blk"] - 0.4 * s["pf"] - s["tov"])
    raw = (gmsc - REPLACEMENT_PER_MIN * s["minutes"]).where(s["minutes"] > 0)
    jug = raw.notna()
    v = raw[jug].groupby(s.loc[jug, "player_id"]).transform(
        lambda x: x.rolling(TALENT_WINDOW, min_periods=TALENT_MIN_GAMES).mean())
    s["value"] = v.clip(lower=0)
    s["value"] = s.groupby("player_id")["value"].ffill()
    return s


def team_games_long(games: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo y partido: game_id, team_id, game_date."""
    lados = [games[["game_id", "game_date", f"{x}_team_id"]].rename(
        columns={f"{x}_team_id": "team_id"}) for x in ("home", "away")]
    t = pd.concat(lados, ignore_index=True)
    t["game_date"] = pd.to_datetime(t["game_date"])
    return t


def rotation_values(rows: pd.DataFrame, team_games: pd.DataFrame, value_col: str,
                    window: int = 10, current_team_only: bool = False) -> pd.DataFrame:
    """Rotación de cada equipo antes de cada partido: (game_id, team_id, player_id, value).

    Entra quien tenga fila en alguno de los `window` partidos anteriores del equipo, con
    su valor más reciente en ellos. `current_team_only` quita a quien ya tiene una fila
    posterior con otro equipo: sin eso, un traspasado contaría como presente 10 partidos.
    """
    tg = team_games.sort_values(["team_id", "game_date", "game_id"], kind="stable").copy()
    tg["rank"] = tg.groupby("team_id").cumcount()
    r = rows[["game_id", "team_id", "player_id", value_col]].merge(
        tg[["game_id", "team_id", "rank"]], on=["game_id", "team_id"], validate="many_to_one")
    r = r.dropna(subset=[value_col])
    # Cada aparición sirve a los `window` partidos siguientes; gana la más cercana.
    n = len(r)
    k = np.repeat(np.arange(1, window + 1), n)
    e = pd.DataFrame({
        "team_id": np.tile(r["team_id"].to_numpy(), window),
        "player_id": np.tile(r["player_id"].to_numpy(), window),
        "value": np.tile(r[value_col].to_numpy(float), window),
        "rank": np.tile(r["rank"].to_numpy(), window) + k, "k": k})
    e = e.drop_duplicates(["team_id", "player_id", "rank"], keep="first")
    e = e.merge(tg[["team_id", "rank", "game_id", "game_date"]], on=["team_id", "rank"],
                validate="many_to_one")
    if current_team_only and len(e):
        ult = rows[["player_id", "team_id", "game_date"]].rename(columns={"team_id": "last_team"})
        ult = ult.assign(game_date=pd.to_datetime(ult["game_date"])).sort_values("game_date")
        e = pd.merge_asof(e.sort_values("game_date"), ult, on="game_date", by="player_id",
                          allow_exact_matches=False)
        e = e[e["last_team"] == e["team_id"]]
    return e[["game_id", "team_id", "player_id", "value"]].reset_index(drop=True)


def talent_sum(rotation: pd.DataFrame, absent: Iterable[tuple[str, int]]) -> pd.Series:
    """Suma de valor por (game_id, team_id) sin los ausentes, dados como (game_id, player_id)."""
    fuera: Collection[tuple[str, int]] = {(g, int(p)) for g, p in absent}
    esta = [(g, int(p)) not in fuera for g, p in zip(rotation["game_id"], rotation["player_id"])]
    return rotation["value"].where(esta, 0.0).groupby(
        [rotation["game_id"], rotation["team_id"]]).sum()


def home_minus_away(per_team: pd.Series, games: pd.DataFrame) -> pd.Series:
    """Diferencia local - visitante por partido (NaN si falta un lado)."""
    d = per_team.to_dict()
    return pd.Series([d.get((g, h), np.nan) - d.get((g, a), np.nan) for g, h, a in
                      zip(games["game_id"], games["home_team_id"], games["away_team_id"])],
                     index=games["game_id"].to_numpy(), dtype=float)
