"""D-EXP-16 — modelo de partidos v2 (memoria larga). OFFLINE: no toca producción.

    python scripts/experiment_partidos_v2_d16.py control   # instrumento, sin candidatos
    python scripts/experiment_partidos_v2_d16.py medir     # UNA corrida, tras el sello
    python scripts/experiment_partidos_v2_d16.py ensayo    # prueba `confirmar` con 2025-26
    python scripts/experiment_partidos_v2_d16.py confirmar # UNA lectura, en el All-Star

Se entrena con las alineaciones del boxscore y se evalúa con las bajas del reporte de
las 13:00 (CONDICIÓN SERVIDA), que es lo que ve producción. Solo temporadas hasta
2025-26, de la base local (LocalDataStore explícito). Salida: data/experiment_partidos_v2/.
Excepción: `confirmar` lee 2026-27 de la nube (CloudDataStore explícito, SOLO LECTURA).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from nba_predictor.config import FIRST_VAL_IDX, TRAINING_SEASONS, settings  # noqa: E402
from nba_predictor.features import availability as av  # noqa: E402
from nba_predictor.features import team_strength as ts  # noqa: E402
from nba_predictor.models import logistic_v2 as v2  # noqa: E402
from nba_predictor.models.logistic import OFFICIAL_LOGISTIC_COLS, _fit_fold  # noqa: E402

# Sello del pre-registro en CLAUDE.md. Sin sello no se mide.
SELLO: str | None = "2026-12-29T20:31:05Z"
OUT_DIR = RAIZ / "data/experiment_partidos_v2"
FEATURES = RAIZ / "data/_features_cloud_check.parquet"
VALID = tuple(TRAINING_SEASONS[FIRST_VAL_IDX:])
ULTIMA = "2025-26"
CONTROL_LL, CONTROL_N = 0.63138, 5823
MEJORA_MIN, FOLDS_MIN, SESGO_MAX, Z_MAX = 0.010, 5, 0.015, 1.96
TALENTO_FOLDS_MIN = 4

# Confirmación: último día antes de la pausa del All-Star (calendario del 2026-12-30:
# 2027-02-18 -> 2027-02-25). Cerrojo: no se lee NADA de 2026-27 hasta anotar aquí la
# fecha en que se adjudicó el criterio de comercialización (si salió gris, la segunda).
TEMPORADA_CONF, CONF_HASTA = "2026-27", "2027-02-18"
CRITERIO_ADJUDICADO: str | None = None


# --- Funciones puras -------------------------------------------------------

def log_loss(y: Any, p: Any) -> np.ndarray:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def spiegelhalter(y: Any, p: Any) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(((y - p) * (1 - 2 * p)).sum() / np.sqrt(((1 - 2 * p) ** 2 * p * (1 - p)).sum()))


def comparar(ref: Any, cand: Any, folds: Any) -> dict[str, Any]:
    """Pérdida ref - cand: positivo = el candidato es mejor."""
    d, folds = np.asarray(ref) - np.asarray(cand), np.asarray(folds)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    por = {str(f): float(d[folds == f].mean()) for f in sorted(set(folds))}
    return {"n": len(d), "media": m, "se": se, "ic95": [m - 1.96 * se, m + 1.96 * se],
            "por_fold": por, "folds_mejores": sum(x > 0 for x in por.values())}


def puerta_modelo(c: dict[str, Any], sesgo: float, z: float) -> dict[str, bool]:
    p = {"a_ic": c["ic95"][0] > 0, "b_magnitud": c["media"] >= MEJORA_MIN,
         "c_folds": c["folds_mejores"] >= FOLDS_MIN, "d_sesgo": abs(sesgo) <= SESGO_MAX,
         "e_calibracion": abs(z) < Z_MAX}
    return {**p, "cruza": all(p.values())}


def puerta_talento(c: dict[str, Any]) -> dict[str, bool]:
    p = {"a_ic": c["ic95"][0] > 0, "b_folds": c["folds_mejores"] >= TALENTO_FOLDS_MIN}
    return {**p, "cruza": all(p.values())}


def servir_ausencias(rot: pd.DataFrame, bajas: set[tuple[str, int]]) -> pd.Series:
    """Fracción disponible por equipo: rotación menos bajas, como _team_availability."""
    return ts.talent_sum(rot, bajas) / ts.talent_sum(rot, ())


# --- Datos -----------------------------------------------------------------

def preparar() -> tuple[pd.DataFrame, dict[str, Any]]:
    from nba_predictor.storage.local import LocalDataStore

    ds = LocalDataStore(db_path=settings.db_path, raw_dir=settings.raw_dir)
    games = ds.load_games()
    games = games[games["season"] <= ULTIMA].copy()
    games["game_date"] = pd.to_datetime(games["game_date"])
    pgs = ds.load_player_game_stats().merge(games[["game_id", "game_date"]], on="game_id",
                                            validate="many_to_one")
    df = pd.read_parquet(FEATURES).merge(
        games[["game_id", "home_team_id", "away_team_id"]], on="game_id", validate="one_to_one")

    spec = importlib.util.spec_from_file_location(
        "_d12_para_d16", RAIZ / "scripts/experiment_destacados_d12.py")
    d12 = importlib.util.module_from_spec(spec)
    sys.modules["_d12_para_d16"] = d12
    spec.loader.exec_module(d12)
    ok, nys, fechas_pdf, _ = d12.cargar_estatus_ampliado()
    out = ok[ok["status"] == "Out"]
    bajas = {(g, int(p)) for g, p in zip(out["game_id"], out["player_id"])}

    tg = ts.team_games_long(games)
    df["margin_rating_diff"] = df["game_id"].map(ts.margin_rating_diffs(games))
    rot_t = ts.rotation_values(ts.player_values(pgs), tg, "value", current_team_only=True)
    minutos = av._add_player_minutes_rolling(pgs, 10)
    rot_m = ts.rotation_values(minutos, tg, "minutes_rolling")
    con_fila = set(zip(pgs["game_id"], pgs["player_id"].astype(int)))
    sin_fila = {(g, int(p)) for g, p in zip(rot_t["game_id"], rot_t["player_id"])
                if (g, int(p)) not in con_fila}

    def dif(s: pd.Series) -> np.ndarray:
        return ts.home_minus_away(s, df).to_numpy()

    df["talent_diff"] = dif(ts.talent_sum(rot_t, sin_fila))
    df["talent_diff_srv"] = dif(ts.talent_sum(rot_t, bajas))
    df["availability_diff_srv"] = dif(servir_ausencias(rot_m, bajas))
    f = df["game_date"].astype(str).str[:10]
    df["con_pdf"] = f.isin(fechas_pdf)
    df["n_bajas"] = df["game_id"].map(out.groupby("game_id").size()).fillna(0).astype(int)
    df["nys"] = [(d, int(h)) in nys or (d, int(a)) in nys for d, h, a in
                 zip(f, df["home_team_id"], df["away_team_id"])]

    # La rotación reutilizada debe dar el MISMO denominador que availability.py.
    den = av._compute_denominator(minutos, 10).set_index(["game_id", "team_id"])["denominator"]
    propio = ts.talent_sum(rot_m, ())
    comun = propio.index[propio.index.get_level_values(0).isin(set(df["game_id"]))]
    info = {"dif_max_denominador": float((propio[comun] - den.reindex(comun)).abs().max()),
            "n": len(df), "nan": df.isna().sum()[lambda s: s > 0].to_dict()}
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True), info


def _servida(df: pd.DataFrame) -> pd.DataFrame:
    """Las columnas que dependen de bajas, sustituidas por lo que se sabía a las 13:00."""
    return df.assign(availability_diff=df["availability_diff_srv"],
                     talent_diff=df["talent_diff_srv"])


def predecir_control(df: pd.DataFrame, servida: bool) -> np.ndarray:
    p, c = np.full(len(df), np.nan), list(OFFICIAL_LOGISTIC_COLS)
    ev = _servida(df) if servida else df
    for s in VALID:
        tr, te = (df["season"] < s).to_numpy(), (df["season"] == s).to_numpy()
        sc, lr = _fit_fold(df.loc[tr, c].to_numpy(float), df.loc[tr, "home_won"].to_numpy(int))
        p[te] = lr.predict_proba(sc.transform(ev.loc[te, c].to_numpy(float)))[:, 1]
    return p


def predecir_v2(df: pd.DataFrame, cols: tuple[str, ...], servida: bool) -> np.ndarray:
    p, ev = np.full(len(df), np.nan), _servida(df) if servida else df
    for s in VALID:
        te = (df["season"] == s).to_numpy()
        p[te] = v2.fit_v2(df[df["season"] < s], cols).predict(ev[te])
    return p


def control(df: pd.DataFrame, info: dict[str, Any]) -> None:
    v = df["season"].isin(VALID).to_numpy()
    ll = log_loss(df["home_won"], predecir_control(df, False))[v].mean()
    print(f"n validación {v.sum()} | B-limpia {ll:.5f} (registro {CONTROL_LL})")
    print(f"denominador: diferencia máxima {info['dif_max_denominador']:.2e} | NaN {info['nan']}")
    print(f"validación con PDF {df.loc[v, 'con_pdf'].mean():.1%} | con equipo pendiente "
          f"{df.loc[v, 'nys'].mean():.1%}")
    assert v.sum() == CONTROL_N and round(ll, 5) == CONTROL_LL, "control de instrumento FALLA"
    assert info["dif_max_denominador"] < 1e-6 and not info["nan"], "control de datos FALLA"
    print("Control de instrumento: PASA")


def congelar(df: pd.DataFrame) -> list[int]:
    """30 partidos de validación: 10 con equipo pendiente, 10 donde más difiere el talento
    de las 13:00 del real y 10 al azar. Se escribe ANTES de ajustar nada."""
    v = df["season"].isin(VALID).to_numpy()
    rng = np.random.default_rng(42)
    sel = [int(i) for i in rng.choice(np.flatnonzero(v & df["nys"].to_numpy()), 10, replace=False)]
    dif = (df["talent_diff_srv"] - df["talent_diff"]).abs().where(v, -1.0).to_numpy(copy=True)
    dif[sel] = -1.0
    sel += [int(i) for i in np.argsort(-dif, kind="stable")[:10]]
    sel += [int(i) for i in rng.choice(np.setdiff1d(np.flatnonzero(v), sel), 10, replace=False)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit_sample.json").write_text(json.dumps(
        {"congelado_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
         "game_ids": df.loc[sel, "game_id"].tolist()}, indent=1), encoding="utf-8")
    return sel


def medir(df: pd.DataFrame, info: dict[str, Any]) -> None:
    sel = congelar(df)
    v = df["season"].isin(VALID).to_numpy()
    y, fold = df.loc[v, "home_won"].to_numpy(int), df.loc[v, "season"].to_numpy()
    res: dict[str, Any] = {"sello": SELLO, "generado_utc": datetime.now(timezone.utc).isoformat()}
    probs = {}
    for cond in ("servida", "boxscore"):
        srv = cond == "servida"
        P = {"CTL": predecir_control(df, srv)[v], "A": predecir_v2(df, v2.V2_BASE_COLS, srv)[v],
             "B": predecir_v2(df, v2.V2_TALENT_COLS, srv)[v]}
        L = {k: log_loss(y, p) for k, p in P.items()}
        res[cond] = {
            "brazos": {k: {"log_loss": float(L[k].mean()), "brier": float(((p - y) ** 2).mean()),
                           "acierto": float(((p >= 0.5) == y).mean()),
                           "sesgo": float(p.mean() - y.mean()), "spiegelhalter": spiegelhalter(y, p)}
                       for k, p in P.items()},
            "A_vs_CTL": comparar(L["CTL"], L["A"], fold), "B_vs_CTL": comparar(L["CTL"], L["B"], fold),
            "B_vs_A": comparar(L["A"], L["B"], fold)}
        probs.update({f"{k}_{cond}": p for k, p in P.items()})
    s = res["servida"]
    res["puerta_talento"] = puerta_talento(s["B_vs_A"])
    fin = "B" if res["puerta_talento"]["cruza"] else "A"
    b = s["brazos"][fin]
    res["finalista"] = fin
    res["puerta_modelo"] = puerta_modelo(s[f"{fin}_vs_CTL"], b["sesgo"], b["spiegelhalter"])
    cols = ["game_id", "season", "game_date", "home_won", "con_pdf", "nys", *v2.V2_TALENT_COLS,
            "talent_diff_srv", "availability_diff_srv"]
    df.loc[v, cols].assign(**probs).to_parquet(OUT_DIR / "predicciones.parquet")
    (OUT_DIR / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    t = df.loc[v].assign(**probs).loc[sel]
    lin = [f"{r.game_date:%Y-%m-%d} {r.game_id} {r.away_team_id} en {r.home_team_id} | margen "
           f"{r.margin_rating_diff:+.2f} | talento real {r.talent_diff:+.1f} / 13:00 "
           f"{r.talent_diff_srv:+.1f} | dispon. real {r.availability_diff:+.3f} / 13:00 "
           f"{r.availability_diff_srv:+.3f} | bajas {r.n_bajas} pendiente={int(r.nys)} | CTL "
           f"{r.CTL_servida:.3f} A {r.A_servida:.3f} B {r.B_servida:.3f} | ganó local {r.home_won}"
           for r in t.itertuples()]
    (OUT_DIR / "auditoria_muestra.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


# --- Confirmación con 2026-27 ----------------------------------------------

def motivo_bloqueo(hoy: date) -> str | None:
    """Por qué NO se puede confirmar todavía (None = se puede)."""
    if CRITERIO_ADJUDICADO is None:
        return "el criterio de comercialización no consta como adjudicado"
    if hoy <= date.fromisoformat(CONF_HASTA):
        return f"faltan partidos: la lectura es posterior al {CONF_HASTA}"
    if (OUT_DIR / "confirmacion.json").exists():
        return "confirmacion.json ya existe: el pre-registro permite UNA lectura"
    res = OUT_DIR / "results.json"
    if not res.exists() or not json.loads(res.read_text(encoding="utf-8"))["puerta_modelo"]["cruza"]:
        return "el finalista no cruzó la puerta: no hay nada que confirmar"
    return None


def variables_a(games: pd.DataFrame, pgs: pd.DataFrame, bajas: set[tuple[str, int]]
                ) -> pd.DataFrame:
    """Las 6 variables de A en condición servida, desde las tablas (sin features_v1, que
    excluye el inicio de temporada). Solo usan partidos anteriores al de cada fila."""
    from nba_predictor.features.context import compute_context

    ids = ["game_id", "home_team_id", "away_team_id"]
    df = compute_context(games)[["game_id", "rest_diff", "home_b2b", "away_b2b", "neutral_site"]]
    df = df.merge(games[ids], on="game_id", validate="one_to_one")
    df["margin_rating_diff"] = df["game_id"].map(ts.margin_rating_diffs(games))
    rot = ts.rotation_values(av._add_player_minutes_rolling(pgs, 10), ts.team_games_long(games),
                             "minutes_rolling")
    df["availability_diff"] = ts.home_minus_away(servir_ausencias(rot, bajas), df).to_numpy()
    return df


def candidato(train: pd.DataFrame, games: pd.DataFrame, pgs: pd.DataFrame,
              bajas: set[tuple[str, int]], ids: list[str]) -> pd.Series:
    """Probabilidad de A para `ids`. Se ajusta con `train` y no se reentrena."""
    x = variables_a(games, pgs, bajas).set_index("game_id").loc[ids]
    malas = x.index[x[list(v2.V2_BASE_COLS)].isna().any(axis=1)].tolist()
    if malas:
        raise RuntimeError(f"variables NaN en {len(malas)} partidos: {malas[:5]}")
    return pd.Series(v2.fit_v2(train, v2.V2_BASE_COLS).predict(x), index=ids)


def del_dia_jugado(filas: list[dict[str, Any]], jugado: dict[str, str]) -> list[dict[str, Any]]:
    """Un partido aplazado se predice dos veces: solo vale la del día en que se jugó."""
    return [f for f in filas
            if str(f["game_date"])[:10] == jugado.get(f["game_id"], str(f["game_date"])[:10])]


def servidas_de_record(filas: list[dict[str, Any]], tipoff: dict[str, datetime]
                       ) -> tuple[pd.DataFrame, set[tuple[str, int]], list[str]]:
    """(game_id, p_ref), bajas aplicadas y partidos excluidos por haber empezado ya al
    predecir (regla de D-PRE-2). La regla de record es la de producción."""
    from nba_predictor.api.daily_update import _applied, _as_cdmx, select_record_rows

    por_dia: dict[date, list[dict[str, Any]]] = {}
    for f in filas:
        por_dia.setdefault(date.fromisoformat(str(f["game_date"])[:10]), []).append(f)
    ref, bajas, fuera = [], set(), []
    for dia in sorted(por_dia):
        for g, r in sorted(select_record_rows(por_dia[dia], dia).items()):
            if g in tipoff and tipoff[g] <= _as_cdmx(r["predicted_at_utc"]):
                fuera.append(g)
                continue
            ref.append({"game_id": g, "p_ref": float(r["p_home_win"])})
            bajas |= {(g, p) for lado in _applied(r) for p in lado}
    return pd.DataFrame(ref, columns=["game_id", "p_ref"]), bajas, fuera


def evaluar_confirmacion(y: Any, p_ref: Any, p_cand: Any, meses: Any) -> dict[str, Any]:
    """Pasa SOLO si el IC95 de la mejora de log loss excluye cero. El resto, descriptivo."""
    y = np.asarray(y, int)
    c = comparar(log_loss(y, p_ref), log_loss(y, p_cand), meses)
    brazos = {k: {"log_loss": float(log_loss(y, p).mean()), "brier": float(((p - y) ** 2).mean()),
                  "acierto": float(((p >= 0.5) == y).mean()), "sesgo": float(p.mean() - y.mean()),
                  "spiegelhalter": spiegelhalter(y, p)}
              for k, p in (("publicado", np.asarray(p_ref, float)), ("A", np.asarray(p_cand, float)))}
    return {"brazos": brazos, "A_vs_publicado": c, "pasa": c["ic95"][0] > 0}


def ensayo(df: pd.DataFrame) -> None:
    """La maquinaria de `confirmar` sobre 2025-26 debe repetir las probabilidades selladas."""
    from nba_predictor.storage.local import LocalDataStore

    ds = LocalDataStore(db_path=settings.db_path, raw_dir=settings.raw_dir)
    games = ds.load_games()
    games = games[games["season"] <= ULTIMA].copy()
    games["game_date"] = pd.to_datetime(games["game_date"])
    pgs = ds.load_player_game_stats().merge(games[["game_id", "game_date"]], on="game_id",
                                            validate="many_to_one")
    ok = sys.modules["_d12_para_d16"].cargar_estatus_ampliado()[0]
    out = ok[ok["status"] == "Out"]
    bajas = {(g, int(p)) for g, p in zip(out["game_id"], out["player_id"])}
    sel = pd.read_parquet(OUT_DIR / "predicciones.parquet")
    sel = sel[sel["season"] == ULTIMA].set_index("game_id")["A_servida"]
    p = candidato(df[df["season"] < ULTIMA], games, pgs, bajas, sel.index.tolist())
    dif = float((p - sel).abs().max())
    print(f"ENSAYO {ULTIMA}: n {len(sel)} | diferencia máxima con lo sellado {dif:.2e}")
    assert dif < 1e-9, "el ensayo NO reproduce el resultado sellado"
    print("ENSAYO: PASA")


def _tipoffs(store: Any) -> dict[str, datetime]:
    """Hora programada (UTC) del último calendario archivado por el ingest job."""
    bucket = store._gcs.bucket(settings.gcs_bucket)
    ultimo = max(b.name for b in bucket.list_blobs(prefix="raw/schedules/"))
    cal = json.loads(bucket.blob(ultimo).download_as_bytes())["leagueSchedule"]
    return {g["gameId"]: datetime.fromisoformat(g["gameDateTimeUTC"].replace("Z", "+00:00"))
            for d in cal["gameDates"] for g in d["games"] if g.get("gameDateTimeUTC")}


def confirmar(df: pd.DataFrame) -> None:
    from google.cloud import bigquery

    from nba_predictor.storage.cloud import CloudDataStore

    store = CloudDataStore(settings.gcp_project_id, settings.bq_dataset, settings.gcs_bucket)
    games = store.load_games()
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["game_date"] <= CONF_HASTA].copy()
    if games["game_date"].max() < pd.Timestamp(CONF_HASTA):
        sys.exit(f"games llega solo al {games['game_date'].max():%Y-%m-%d}: falta ingesta.")
    pgs = store.load_player_game_stats().merge(games[["game_id", "game_date"]], on="game_id",
                                               validate="many_to_one")
    viva = games[games["season"] == TEMPORADA_CONF].set_index("game_id")
    sql = ("SELECT game_id, game_date, p_home_win, predicted_at_utc, absences_applied FROM "
           f"`{settings.gcp_project_id}.{settings.bq_dataset}.predictions_log` "
           "WHERE game_date BETWEEN @desde AND @hasta")
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("desde", "DATE", viva["game_date"].min().date()),
        bigquery.ScalarQueryParameter("hasta", "DATE", CONF_HASTA)])
    filas = [dict(r.items()) for r in store._bq.query(sql, job_config=cfg).result()]
    filas = del_dia_jugado(filas, viva["game_date"].dt.strftime("%Y-%m-%d").to_dict())
    ref, bajas, fuera = servidas_de_record(filas, _tipoffs(store))
    sin_resultado = sorted(set(ref["game_id"]) - set(viva.index))
    ref = ref[ref["game_id"].isin(viva.index)].reset_index(drop=True)
    ids = ref["game_id"].tolist()
    p = candidato(df[df["season"] <= ULTIMA], games, pgs, bajas, ids)
    j = viva.loc[ids]
    y = (j["home_pts"] > j["away_pts"]).to_numpy(int)
    meses = j["game_date"].dt.strftime("%Y-%m").to_numpy()
    r = {"generado_utc": datetime.now(timezone.utc).isoformat(),
         "criterio_adjudicado": CRITERIO_ADJUDICADO, "hasta": CONF_HASTA, "n": len(ids),
         "sin_servida_de_record": sorted(set(viva.index) - set(ids) - set(fuera)),
         "excluidos_ya_iniciados": sorted(fuera), "servidos_sin_resultado": sin_resultado,
         **evaluar_confirmacion(y, ref["p_ref"], p.to_numpy(), meses)}
    ref.assign(p_a=p.to_numpy(), home_won=y).to_parquet(OUT_DIR / "confirmacion.parquet")
    (OUT_DIR / "confirmacion.json").write_text(json.dumps(r, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))


def main() -> None:
    etapa = sys.argv[1] if len(sys.argv) > 1 else ""
    if etapa not in ("control", "medir", "ensayo", "confirmar"):
        sys.exit(__doc__)
    if etapa == "medir":
        if SELLO is None:
            sys.exit("D-EXP-16 no está sellado: no se mide.")
        if (OUT_DIR / "results.json").exists():
            sys.exit("results.json ya existe: el pre-registro permite UNA corrida.")
    if etapa == "confirmar" and (motivo := motivo_bloqueo(date.today())):
        sys.exit(f"D-EXP-16, confirmación BLOQUEADA: {motivo}.")
    df, info = preparar()
    control(df, info)
    if etapa == "medir":
        medir(df, info)
    elif etapa in ("ensayo", "confirmar"):
        ensayo(df)
        if etapa == "confirmar":
            confirmar(df)


if __name__ == "__main__":
    main()
