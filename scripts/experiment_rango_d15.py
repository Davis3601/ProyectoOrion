"""D-EXP-15 — rango de puntos más estrecho a igual cobertura (pre-registro sellado
2026-12-28 en CLAUDE.md). OFFLINE: no toca producción.

Brazos: R0 [mín, máx] de 10 (lo publicado); K centro ± constante (la vara, vista en
el diseño); M regresión cuantílica lineal + CQR (único candidato); T árboles,
descriptivo y no elegible.

Dos etapas, UNA corrida cada una (su JSON de salida es la marca):
    python scripts/experiment_rango_d15.py medir
    python scripts/experiment_rango_d15.py confirmar

*** SOLO LECTURA DE LA NUBE *** con CloudDataStore explícito (el cargador de
D-EXP-3 en `medir`, el cliente de BigQuery en `confirmar`). d7, d9 y d12 solo se
importan. Salida: data/experiment_rango_d15/.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
_spec = importlib.util.spec_from_file_location("_d12_para_d15",
                                               _SCRIPTS / "experiment_destacados_d12.py")
d12 = importlib.util.module_from_spec(_spec)
sys.modules["_d12_para_d15"] = d12
_spec.loader.exec_module(d12)
d7, d9 = d12.d7, d12.d9

OUT_DIR = Path("data/experiment_rango_d15")
SELLO = "2026-12-28"
VALID: tuple[str, ...] = tuple(d12.VALID)
PRIMERA_PDF = "2018-19"
NIVEL = 0.80
FEATURES: tuple[str, ...] = (
    "B0_pts", "C1_pts", "C2_pts", "C5_pts", "disp_pts", "roll_min", "sd_min",
    "opp_def_rating", "opp_pace", "is_home", "b2b", "min_perdidos", "marca_q")
COB_AGG, COB_FOLD = (0.78, 0.82), (0.75, 0.85)
COB_CONF = (0.76, 0.84)
MEJORA_MIN = 0.02
FOLDS_MIN = 5
ANCHO_MAX_VS_R0 = 0.90
CONF_DESDE, CONF_HASTA = "2026-11-10", "2026-12-27"
# Medición de diseño: el instrumento debe reproducirla (cobertura, ancho, Winkler).
CONTROL = {"R0": (0.8276, 22.05, 29.788), "K": (0.7941, 18.45, 28.160)}
CONTROL_N = {"2020-21": 2921, "2021-22": 3483, "2022-23": 3552,
             "2023-24": 3564, "2024-25": 3448, "2025-26": 3537}


# ---------------------------------------------------------------------------
# Funciones PURAS
# ---------------------------------------------------------------------------

def enteros(lo: Any, hi: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extremos publicados: [ceil(lo), floor(hi)], acotados en 0."""
    return (np.maximum(0.0, np.ceil(np.asarray(lo, float))),
            np.maximum(0.0, np.floor(np.asarray(hi, float))))


def incluir_linea(lo: Any, hi: Any, b0: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Extiende el rango entero hasta contener la línea .5 = ceil(B0) - 0.5."""
    lo, hi, c = np.asarray(lo, float), np.asarray(hi, float), np.ceil(np.asarray(b0, float))
    fuera = (lo > c - 0.5) | (hi < c - 0.5)
    return np.maximum(0.0, np.minimum(lo, c - 1)), np.maximum(hi, c), int(fuera.sum())


def cqr_q(y: Any, ql: Any, qh: Any, nivel: float = NIVEL) -> float:
    """Corrección conformal: cuantil `nivel`·(n+1)/n de max(ql - y, y - qh)."""
    y = np.asarray(y, float)
    e = np.maximum(np.asarray(ql, float) - y, y - np.asarray(qh, float))
    return float(np.quantile(e, min(1.0, nivel * (len(e) + 1) / len(e)), method="higher"))


def se_agrupado(x: Any, grupo: Any) -> float:
    """Error estándar de la media con filas agrupadas por jugador."""
    x = np.asarray(x, float)
    s = pd.Series(x - x.mean()).groupby(np.asarray(grupo)).sum()
    return float(np.sqrt((s ** 2).sum()) / len(x))


def comparar(w_ref: Any, w_cand: Any, grupo: Any, folds: Any) -> dict[str, Any]:
    """Winkler ref - cand (positivo = el candidato es mejor), IC95 agrupado."""
    w_ref, w_cand, folds = np.asarray(w_ref), np.asarray(w_cand), np.asarray(folds)
    dif = w_ref - w_cand
    se = se_agrupado(dif, grupo)
    por = {str(f): float(dif[folds == f].mean()) for f in sorted(set(folds))}
    return {"media": float(dif.mean()), "se": se,
            "ic95": [float(dif.mean() - 1.96 * se), float(dif.mean() + 1.96 * se)],
            "mejora_rel": float(dif.mean() / w_ref.mean()), "por_fold": por,
            "folds_mejores": int(sum(v > 0 for v in por.values()))}


def resumen(y: Any, lo: Any, hi: Any, folds: Any) -> dict[str, Any]:
    y, lo, hi, folds = (np.asarray(v) for v in (y, lo, hi, folds))
    ok = (y >= lo) & (y <= hi)
    return {"n": int(len(y)), "cobertura": float(ok.mean()), "ancho": float((hi - lo).mean()),
            "winkler": float(d7.winkler(y, lo, hi).mean()),
            "cobertura_por_fold": {str(f): float(ok[folds == f].mean())
                                   for f in sorted(set(folds))}}


def en(x: float, banda: tuple[float, float]) -> bool:
    return banda[0] <= x <= banda[1]


def cobertura_ok(r: dict[str, Any]) -> bool:
    return en(r["cobertura"], COB_AGG) and all(
        en(c, COB_FOLD) for c in r["cobertura_por_fold"].values())


def puerta_1(m: dict[str, Any], k: dict[str, Any], c: dict[str, Any]) -> dict[str, bool]:
    p = {"a_cobertura": cobertura_ok(m),
         "b_winkler": c["mejora_rel"] >= MEJORA_MIN and c["ic95"][0] > 0,
         "c_folds": c["folds_mejores"] >= FOLDS_MIN,
         "d_ancho": m["ancho"] < k["ancho"]}
    return {**p, "cruza": all(p.values())}


def puerta_2(x: dict[str, Any], r0: dict[str, Any], c: dict[str, Any]) -> dict[str, bool]:
    p = {"a_cobertura": cobertura_ok(x), "b_winkler": c["ic95"][0] > 0,
         "c_ancho": x["ancho"] <= ANCHO_MAX_VS_R0 * r0["ancho"]}
    return {**p, "cruza": all(p.values())}


def puerta_confirmacion(x: dict[str, Any], r0: dict[str, Any],
                        c: dict[str, Any]) -> dict[str, bool]:
    p = {"a_cobertura": en(x["cobertura"], COB_CONF), "b_winkler": c["ic95"][0] > 0,
         "c_ancho": x["ancho"] < r0["ancho"]}
    return {**p, "cruza": all(p.values())}


def particion(tr_seasons: list[str]) -> tuple[list[str], str]:
    """Temporadas de ajuste y la de calibración (la última del train)."""
    t = sorted(set(tr_seasons))
    if len(t) < 2:
        raise ValueError(f"hacen falta dos temporadas de train: {t}")
    return t[:-1], t[-1]


def _lineal(q: float) -> Any:
    from sklearn.linear_model import QuantileRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(),
                         QuantileRegressor(quantile=q, alpha=0.0, solver="highs"))


def _arboles(q: float) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(loss="quantile", alpha=q, max_depth=3, learning_rate=0.05,
                                     n_estimators=200, random_state=42)


def ajustar(tr: pd.DataFrame, te: pd.DataFrame, fabrica: Any) -> tuple[Any, Any, dict[str, Any]]:
    """Cuantiles 10/90 en las temporadas de ajuste, CQR en la última; aplica a te."""
    fit_s, cal_s = particion(tr["season"].tolist())
    f, c = tr[tr["season"].isin(fit_s)], tr[tr["season"] == cal_s]
    cols = list(FEATURES)
    ms = [fabrica(q).fit(f[cols].to_numpy(float), f["pts"].to_numpy(float)) for q in (0.1, 0.9)]

    def pred(d: pd.DataFrame) -> np.ndarray:
        return np.sort([m.predict(d[cols].to_numpy(float)) for m in ms], axis=0)

    ql, qh = pred(c)
    q = cqr_q(c["pts"], ql, qh)
    lo, hi = pred(te)
    info: dict[str, Any] = {"n_ajuste": len(f), "n_calibracion": len(c), "calibra": cal_s,
                            "correccion": q}
    if hasattr(ms[0], "named_steps"):
        info["coef_estandarizados"] = {
            n: dict(zip(cols, np.round(m[-1].coef_, 3).tolist())) for n, m in zip(("q10", "q90"), ms)}
    return lo - q, hi + q, info


def bajas_por_fila(filas: pd.DataFrame, outs: pd.DataFrame, played: pd.DataFrame
                   ) -> np.ndarray:
    """min_perdidos de D-EXP-9 para cada fila (game_id, player_id, team_id).
    outs: bajas Out del corte publish (game_id, team_id, player_id, game_date)."""
    o = d9.rolling_asof(played, outs, "minutes")
    o = o[o["minutes_r"] >= d9.FUERTE_MIN]
    por: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    for g, t, p, r in zip(o["game_id"], o["team_id"], o["player_id"], o["minutes_r"]):
        por[(g, int(t))].append((int(p), float(r)))
    jugaron: dict[tuple[str, int], set[int]] = defaultdict(set)
    for g, t, p in zip(played["game_id"], played["team_id"], played["player_id"]):
        jugaron[(g, int(t))].add(int(p))
    vent = d9.ventanas_destacado(played)
    return np.array([d9.min_perdidos([
        (r, d9.fraccion_jugada(vent.get((g, int(p)), []), b, jugaron))
        for b, r in por.get((g, int(t)), ()) if b != int(p)])
        for g, p, t in zip(filas["game_id"], filas["player_id"], filas["team_id"])])


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guardar(nombre: str, obj: Any) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / nombre).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str),
                                  encoding="utf-8")


def preparar() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(universo con covariables salvo bajas/Q de 2026-27, primaria limpia, jugados)."""
    df, games, _, names = d7.load_frame()
    u, _ = d12.construir(df, games)
    u = u.reset_index(drop=True)
    played = df[df["minutes"] > 0].copy()
    p = played.sort_values(["player_id", "game_date"], kind="stable")
    p["sd_min"] = p.groupby("player_id", sort=False)["minutes"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=10).std())
    u = u.merge(p[["game_id", "player_id", "sd_min"]], on=["game_id", "player_id"],
                validate="one_to_one")
    u["nombre"] = u["player_id"].map(lambda x: names.get(int(x), f"#{x}"))
    ok, _, _, _ = d12.cargar_estatus_ampliado()
    est = {(g, int(q)): s for g, q, s in zip(ok["game_id"], ok["player_id"], ok["status"])}
    u["marca_q"] = [float(est.get((g, int(q))) == "Questionable")
                    for g, q in zip(u["game_id"], u["player_id"])]
    base = u[u["primaria"] & ~u["arranque"] & ~u["nys"]].copy()
    outs = ok[ok["status"] == "Out"][["game_id", "team_id", "player_id", "date"]].copy()
    outs["game_date"] = pd.to_datetime(outs["date"])
    base["min_perdidos"] = bajas_por_fila(base, outs, played)
    return u, base, played


def rango_k(base: pd.DataFrame, tr: pd.Series, centro: Any) -> tuple[Any, Any, float]:
    k = d7.conformal_q(base.loc[tr, "pts"], base.loc[tr, "B0_pts"], None)
    c = np.asarray(centro, float)
    return (*enteros(c - k, c + k), k)


def train_m(base: pd.DataFrame, antes_de: str) -> pd.DataFrame:
    return base[base["con_pdf"] & (base["season"] >= PRIMERA_PDF) & (base["season"] < antes_de)]


# ---------------------------------------------------------------------------
# Etapa MEDIR
# ---------------------------------------------------------------------------

def congelar(v: pd.DataFrame, played: pd.DataFrame) -> list[int]:
    vent = d9.ventanas_destacado(played)
    cambio = np.array([len({t for _, t in vent.get((g, int(p)), [])} | {int(t0)}) > 1
                       for g, p, t0 in zip(v["game_id"], v["player_id"], v["team_id"])])
    rng = np.random.default_rng(42)
    d = v["disp_pts"].to_numpy()
    estratos = [np.argsort(d, kind="stable")[:4], np.argsort(-d, kind="stable")[:4]]
    elegidos: list[int] = [int(i) for e in estratos for i in e]
    for m in (v["min_perdidos"].to_numpy() > 0, v["marca_q"].to_numpy() > 0, cambio):
        idx = np.setdiff1d(np.flatnonzero(m), elegidos)
        elegidos += [int(i) for i in rng.choice(idx, min(4, len(idx)), replace=False)]
    resto = np.setdiff1d(np.arange(len(v)), elegidos)
    return elegidos + [int(i) for i in rng.choice(resto, 10, replace=False)]


def medir() -> None:
    if (OUT_DIR / "results.json").exists():
        sys.exit("results.json ya existe: el pre-registro permite UNA corrida.")
    _, base, played = preparar()
    v = base[base["season"].isin(VALID)].reset_index(drop=True)
    assert v["con_pdf"].all(), "fila de validación sin PDF"
    assert not base.loc[base["season"] >= PRIMERA_PDF, list(FEATURES)].isna().any().any(), "NaN"
    n = v.groupby("season").size().to_dict()
    assert n == CONTROL_N, f"población distinta: {n}"

    y, pid, fold = v["pts"].to_numpy(float), v["player_id"].to_numpy(), v["season"].to_numpy()
    R: dict[str, list[np.ndarray]] = {b: [np.full(len(v), np.nan), np.full(len(v), np.nan)]
                                      for b in ("K", "M", "T")}
    R["R0"] = [v["min_pts"].to_numpy(float), v["max_pts"].to_numpy(float)]
    ks = {}
    for s in VALID:
        m = fold == s
        lo, hi, ks[s] = rango_k(base, base["season"] < s, v.loc[m, "B0_pts"])
        R["K"][0][m], R["K"][1][m] = lo, hi
    res = {b: resumen(y, *R[b], fold) for b in ("R0", "K")}
    for b, (c, a, w) in CONTROL.items():
        r = res[b]
        assert (round(r["cobertura"], 4), round(r["ancho"], 2), round(r["winkler"], 3)) == (c, a, w), \
            f"control de instrumento FALLA en {b}: {r}"
    print("Control de instrumento: PASA", flush=True)

    sel = congelar(v, played)
    _guardar("audit_sample.json", {"congelado_utc": _ts(), "seed": 42, "claves": [
        [v.at[i, "game_id"], int(v.at[i, "player_id"])] for i in sel]})

    from joblib import Parallel, delayed
    tareas = [(b, s, f) for b, f in (("M", _lineal), ("T", _arboles)) for s in VALID]
    sal = Parallel(n_jobs=4)(delayed(ajustar)(train_m(base, s), v[v["season"] == s], f)
                             for _, s, f in tareas)
    info: dict[str, Any] = {"M": {}, "T": {}}
    for (b, s, _), (lo, hi, inf) in zip(tareas, sal):
        m = fold == s
        lo, hi = enteros(lo, hi)
        lo, hi, fuera = incluir_linea(lo, hi, v.loc[m, "B0_pts"])
        R[b][0][m], R[b][1][m] = lo, hi
        info[b][s] = {**inf, "extendidos_por_linea": fuera}
    W = {b: d7.winkler(y, *R[b]) for b in R}

    # ── FASE 0 (antes de cualquier métrica de M) ──
    f2 = np.isin(fold, VALID[:2])
    se2 = se_agrupado((W["K"] - W["M"])[f2], pid[f2])
    mde = 2.8 * se2 * np.sqrt(f2.sum() / len(v))
    fase0 = {"generado_utc": _ts(), "n": len(v), "n_dos_folds": int(f2.sum()),
             "se_dos_folds": se2, "mde_abs": float(mde),
             "mde_rel": float(mde / W["K"].mean()), "umbral": MEJORA_MIN}
    fase0["resolucion"] = fase0["mde_rel"] <= MEJORA_MIN
    _guardar("fase0.json", fase0)
    print("FASE 0:", fase0, flush=True)

    res.update({b: resumen(y, *R[b], fold) for b in ("M", "T")})
    comp = {f"{a}_vs_{b}": comparar(W[a], W[b], pid, fold)
            for a, b in (("K", "M"), ("R0", "M"), ("R0", "K"), ("K", "T"))}
    p1 = puerta_1(res["M"], res["K"], comp["K_vs_M"])
    if not fase0["resolucion"]:
        p1["cruza"] = False
    fin = "M" if p1["cruza"] else "K"
    p2 = puerta_2(res[fin], res["R0"], comp[f"R0_vs_{fin}"])
    q4 = pd.qcut(v["disp_pts"], 4, labels=False).to_numpy()
    grupos = {**{f"disp_q{i + 1}": q4 == i for i in range(4)},
              "local": v["is_home"].to_numpy(bool), "visitante": ~v["is_home"].to_numpy(bool),
              "con_bajas": v["min_perdidos"].to_numpy() > 0, "marca_q": v["marca_q"].to_numpy() > 0}
    sub = {g: {"n": int(m.sum()), **{b: {
        "cobertura": float(((y >= R[b][0]) & (y <= R[b][1]))[m].mean()),
        "ancho": float((R[b][1] - R[b][0])[m].mean())} for b in R}} for g, m in grupos.items()}
    out = {"generado_utc": _ts(), "brazos": res, "k_por_fold": ks, "ajustes": info,
           "comparaciones": comp, "puerta_1": p1, "puerta_2": {"finalista": fin, **p2},
           "subgrupos": sub}
    _guardar("results.json", out)

    lin = ["AUDITORÍA D-EXP-15 (30 filas; 4 disp mínima, 4 máxima, 4 bajas, 4 Q, 4 cambio de "
           "equipo, 10 al azar)", ""]
    for i in sel:
        r = v.loc[i]
        lin.append(f"{r['fecha']} {r['game_id']} {r['nombre']}: mediana {r['B0_pts']:g} disp "
                   f"{r['disp_pts']:.2f} min {r['roll_min']:.1f} bajas {r['min_perdidos']:.1f} "
                   f"Q={int(r['marca_q'])} | " + " | ".join(
                       f"{b} {R[b][0][i]:.0f}-{R[b][1][i]:.0f}" for b in ("R0", "K", "M"))
                   + f" | real {r['pts']:.0f}")
    (OUT_DIR / "auditoria_muestra.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
    for b in ("R0", "K", "M", "T"):
        r = res[b]
        print(f"{b:<3} cob {r['cobertura']:.4f} ancho {r['ancho']:.2f} winkler {r['winkler']:.3f} "
              f"folds {[round(c, 3) for c in r['cobertura_por_fold'].values()]}")
    for c, d in comp.items():
        print(f"{c}: {d['media']:+.3f} ({d['mejora_rel']:+.2%}) IC95 "
              f"[{d['ic95'][0]:+.3f}, {d['ic95'][1]:+.3f}] folds {d['folds_mejores']}/6 "
              f"{[round(x, 2) for x in d['por_fold'].values()]}")
    print("PUERTA 1:", p1, "\nPUERTA 2:", fin, p2)
    for g, d in sub.items():
        print(f"  {g:<10} n={d['n']:<6}" + "  ".join(
            f"{b} {d[b]['cobertura']:.3f}/{d[b]['ancho']:.1f}" for b in ("R0", "K", "M")))


# ---------------------------------------------------------------------------
# Etapa CONFIRMAR
# ---------------------------------------------------------------------------

def _publicados() -> pd.DataFrame:
    """Servida de record evaluada (SQL y clasificación del script de seguimiento)."""
    from google.cloud import bigquery

    from nba_predictor.config import settings
    from nba_predictor.storage.cloud import CloudDataStore

    sp = importlib.util.spec_from_file_location("_seg_d15", _SCRIPTS / "seguimiento_destacados.py")
    seg = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(seg)
    store = CloudDataStore(settings.gcp_project_id, settings.bq_dataset, settings.gcs_bucket)
    t = f"{settings.gcp_project_id}.{settings.bq_dataset}"
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("desde", "DATE", CONF_DESDE),
        bigquery.ScalarQueryParameter("hasta", "DATE", CONF_HASTA)])
    filas = [dict(r.items()) for r in store._bq.query(seg._SQL.format(t=t), job_config=cfg).result()]
    keep = [{"game_id": f["game_id"], "player_id": int(f["player_id"]),
             "centro_log": float(f["pts_median"]), "status_flag": f["status_flag"]}
            for f in filas if seg.classify_row(f)["veredicto"] == "evaluado"
            and f["games_in_window"] == 10 and int(f["rank"] or 1) <= 2]
    sql = (f"SELECT game_id, absences_applied, predicted_at_utc FROM `{t}.predictions_log` "
           "WHERE game_date BETWEEN @desde AND @hasta "
           "AND DATE(predicted_at_utc, 'America/Mexico_City') = game_date "
           "AND TIME(predicted_at_utc, 'America/Mexico_City') BETWEEN '12:50:00' AND '13:30:00' "
           "ORDER BY ABS(TIME_DIFF(TIME(predicted_at_utc, 'America/Mexico_City'), "
           "TIME '13:00:00', SECOND)) DESC")
    aus = {r["game_id"]: r["absences_applied"] for r in store._bq.query(sql, job_config=cfg).result()}
    d = pd.DataFrame(keep)
    d.attrs["ausencias"] = aus
    return d


def confirmar() -> None:
    if (OUT_DIR / "confirmacion.json").exists():
        sys.exit("confirmacion.json ya existe: el pre-registro permite UNA corrida.")
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    fin = res["puerta_2"]["finalista"]
    if not res["puerta_2"]["cruza"]:
        sys.exit(f"{fin} no cruzó la puerta 2: no hay nada que confirmar.")
    pub = _publicados()
    u, base, played = preparar()
    c = pub.merge(u, on=["game_id", "player_id"], how="left", validate="one_to_one")
    sin = int(c["B0_pts"].isna().sum())
    c = c[c["B0_pts"].notna()].reset_index(drop=True)
    distinto = int((np.abs(c["B0_pts"] - c["centro_log"]) > 1e-9).sum())
    tr = base["season"] < "2026-27"
    lo, hi, k = rango_k(base, tr, c["centro_log"])
    info: dict[str, Any] = {"k": k}
    if fin == "M":
        gm = u.drop_duplicates("game_id").set_index("game_id")
        outs = []
        for g, a in pub.attrs["ausencias"].items():
            a = json.loads(a) if isinstance(a, str) else a
            if g not in gm.index:
                continue
            for lado in ("home", "away"):
                outs += [{"game_id": g, "team_id": int(gm.at[g, f"{lado}_team_id"]),
                          "player_id": int(p), "game_date": gm.at[g, "game_date"]}
                         for p in a.get(lado, [])]
        c["min_perdidos"] = bajas_por_fila(c, pd.DataFrame(outs), played)
        c["marca_q"] = (c["status_flag"] == "Q").astype(float)
        lo, hi, info = ajustar(train_m(base, "2026-27"), c, _lineal)
        lo, hi = enteros(lo, hi)
        lo, hi, _ = incluir_linea(lo, hi, c["centro_log"])
    y, pid = c["pts"].to_numpy(float), c["player_id"].to_numpy()
    mes = c["fecha"].str[:7].to_numpy()
    r0 = (c["min_pts"].to_numpy(float), c["max_pts"].to_numpy(float))
    rx, rr = resumen(y, lo, hi, mes), resumen(y, *r0, mes)
    cmp_ = comparar(d7.winkler(y, *r0), d7.winkler(y, lo, hi), pid, mes)
    p = puerta_confirmacion(rx, rr, cmp_)
    out = {"generado_utc": _ts(), "finalista": fin, "publicados_evaluados": len(pub),
           "sin_universo": sin, "centro_log_distinto_del_recalculado": distinto,
           "calibracion": info, "finalista_res": rx, "R0": rr, "R0_vs_finalista": cmp_,
           "cobertura_se_agrupado": se_agrupado((y >= lo) & (y <= hi), pid), "puerta": p}
    _guardar("confirmacion.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    etapas = {"medir": medir, "confirmar": confirmar}
    if len(sys.argv) != 2 or sys.argv[1] not in etapas:
        sys.exit("uso: experiment_rango_d15.py medir|confirmar")
    etapas[sys.argv[1]]()
