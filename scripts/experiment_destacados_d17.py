"""D-EXP-17 — valor central lineal de los destacados y rangos de rebotes y asistencias.

    python scripts/experiment_destacados_d17.py control   # instrumento, sin candidatos
    python scripts/experiment_destacados_d17.py medir     # UNA corrida, tras el sello

OFFLINE: no toca producción. Población, covariables y método del rango: D-EXP-15, que solo
se importa. *** SOLO LECTURA DE LA NUBE *** (CloudDataStore explícito, vía D-EXP-15). Las
filas de 2026-27 se descartan al cargar. Salida: data/experiment_destacados_d17/.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
_sp = importlib.util.spec_from_file_location("_d15_para_d17",
                                             RAIZ / "scripts/experiment_rango_d15.py")
d15 = importlib.util.module_from_spec(_sp)
sys.modules["_d15_para_d17"] = d15
_sp.loader.exec_module(d15)

SELLO: str | None = "2026-12-29T20:31:05Z"
OUT_DIR = RAIZ / "data/experiment_destacados_d17"
ULTIMA = "2025-26"
STATS = ("pts", "reb", "ast", "fg3m")
RANGO_STATS = ("reb", "ast")
MEJORA_MIN = 0.03
LINEA_AGG, LINEA_FOLD = (0.48, 0.52), (0.45, 0.55)
# MAE de la mediana publicada, visto en la medición exploratoria.
CONTROL_MAE = {"pts": 6.221, "reb": 2.190, "ast": 1.922, "fg3m": 1.200}


# --- Funciones puras -------------------------------------------------------

def columnas(stat: str) -> list[str]:
    """Las 13 covariables de D-EXP-15 con las del stat pedido."""
    return [f"{c[:-4]}_{stat}" if c.endswith("_pts") else c for c in d15.FEATURES]


def linea(centro: Any) -> np.ndarray:
    """Línea .5 más cercana al centro: 12.1 y 12.9 -> 12.5. Nunca hay empate."""
    return np.floor(np.maximum(0.0, np.asarray(centro, float))) + 0.5


def puerta_centro(c: dict[str, Any]) -> dict[str, bool]:
    p = {"a_ic": c["ic95"][0] > 0, "b_magnitud": c["mejora_rel"] >= MEJORA_MIN,
         "c_folds": c["folds_mejores"] == 6}
    return {**p, "cruza": all(p.values())}


def puerta_linea(acierto: float, por_fold: list[float]) -> dict[str, bool]:
    p = {"a_agregado": d15.en(acierto, LINEA_AGG),
         "b_folds": all(d15.en(x, LINEA_FOLD) for x in por_fold)}
    return {**p, "cruza": all(p.values())}


def ajustar_centro(tr: pd.DataFrame, te: pd.DataFrame, stat: str) -> np.ndarray:
    c = columnas(stat)
    m = d15._lineal(0.5).fit(tr[c].to_numpy(float), tr[stat].to_numpy(float))
    return np.maximum(0.0, m.predict(te[c].to_numpy(float)))


def ajustar_rango(tr: pd.DataFrame, te: pd.DataFrame, stat: str) -> tuple[Any, Any]:
    """D-EXP-15 sin cambios: el stat entra con los nombres de puntos."""
    ren = {o: n for o, n in zip(columnas(stat), d15.FEATURES) if o != n} | {stat: "pts"}

    def como_pts(d: pd.DataFrame) -> pd.DataFrame:
        return d[["season", *ren, *[c for c in d15.FEATURES if not c.endswith("_pts")]]].rename(
            columns=ren)

    lo, hi, _ = d15.ajustar(como_pts(tr), como_pts(te), d15._lineal)
    return d15.enteros(lo, hi)


def incluir(lo: Any, hi: Any, ln: Any) -> tuple[np.ndarray, np.ndarray]:
    """El rango siempre contiene los dos enteros vecinos de la línea."""
    ln = np.asarray(ln, float)
    return np.maximum(0.0, np.minimum(lo, ln - 0.5)), np.maximum(hi, ln + 0.5)


# --- Datos y etapas --------------------------------------------------------

def preparar() -> pd.DataFrame:
    original = d15.d7.load_frame

    def solo_historico() -> Any:
        df, games, rated, names = original()
        games = games[games["season"] <= ULTIMA].copy()
        return (df[df["season"] <= ULTIMA].copy(), games,
                rated[rated["game_id"].isin(games["game_id"])].copy(), names)

    d15.d7.load_frame = solo_historico
    try:
        _, base, _ = d15.preparar()
    finally:
        d15.d7.load_frame = original
    assert base["season"].max() == ULTIMA, "hay filas de 2026-27"
    return base


def control(base: pd.DataFrame) -> pd.DataFrame:
    v = base[base["season"].isin(d15.VALID)].reset_index(drop=True)
    n = v.groupby("season").size().to_dict()
    mae = {s: round(float((v[s] - v[f"B0_{s}"]).abs().mean()), 3) for s in STATS}
    faltan = sorted({c for s in STATS for c in columnas(s)} - set(base.columns))
    print(f"n por temporada {n} | MAE de la mediana {mae} | columnas ausentes {faltan}")
    assert n == d15.CONTROL_N and mae == CONTROL_MAE and not faltan, "control FALLA"
    print("Control de instrumento: PASA")
    return v


def congelar(v: pd.DataFrame) -> list[int]:
    """30 filas: 10 con bajas fuertes, 10 con marca Q y 10 al azar, ANTES de ajustar nada."""
    rng, sel = np.random.default_rng(42), []
    for m in (v["min_perdidos"] > 0, v["marca_q"] > 0, v["pts"] >= 0):
        idx = np.setdiff1d(np.flatnonzero(m.to_numpy()), sel)
        sel += [int(i) for i in rng.choice(idx, 10, replace=False)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit_sample.json").write_text(json.dumps(
        {"congelado_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
         "claves": [[v.at[i, "game_id"], int(v.at[i, "player_id"])] for i in sel]}, indent=1),
        encoding="utf-8")
    return sel


def medir(base: pd.DataFrame, v: pd.DataFrame) -> None:
    from joblib import Parallel, delayed

    sel = congelar(v)
    fold, pid = v["season"].to_numpy(), v["player_id"].to_numpy()
    tareas = [(s, f) for s in STATS for f in d15.VALID]
    cen = Parallel(n_jobs=6, prefer="threads")(delayed(ajustar_centro)(
        d15.train_m(base, f), v[v["season"] == f], s) for s, f in tareas)
    tr_r = [(s, f) for s in RANGO_STATS for f in d15.VALID]
    ran = Parallel(n_jobs=6, prefer="threads")(delayed(ajustar_rango)(
        d15.train_m(base, f), v[v["season"] == f], s) for s, f in tr_r)
    res: dict[str, Any] = {"sello": SELLO, "generado_utc": datetime.now(timezone.utc).isoformat(),
                           "centro": {}, "rango": {}}
    L = {s: np.full(len(v), np.nan) for s in STATS}
    for (s, f), x in zip(tareas, cen):
        L[s][fold == f] = x
    for s in STATS:
        y = v[s].to_numpy(float)
        c = d15.comparar(np.abs(y - v[f"B0_{s}"]), np.abs(y - L[s]), pid, fold)
        res["centro"][s] = {**c, "mae_mediana": CONTROL_MAE[s],
                            "mae_lineal": float(np.abs(y - L[s]).mean()), "puerta": puerta_centro(c)}
    ok = v["pts"].to_numpy(float) > linea(L["pts"])
    por = [float(ok[fold == f].mean()) for f in d15.VALID]
    res["linea_pts"] = {"acierto": float(ok.mean()), "por_fold": por,
                        "puerta": puerta_linea(float(ok.mean()), por)}
    rangos: dict[str, Any] = {}
    for s in RANGO_STATS:
        y, lo, hi = v[s].to_numpy(float), np.full(len(v), np.nan), np.full(len(v), np.nan)
        klo, khi = lo.copy(), hi.copy()
        for (s2, f), (a, b) in zip(tr_r, ran):
            if s2 == s:
                m = fold == f
                lo[m], hi[m] = a, b
                tr = base["season"] < f
                k = d15.d7.conformal_q(base.loc[tr, s], base.loc[tr, f"B0_{s}"], None)
                klo[m], khi[m] = d15.enteros(v.loc[m, f"B0_{s}"] - k, v.loc[m, f"B0_{s}"] + k)
        R = {"R0": (v[f"min_{s}"].to_numpy(float), v[f"max_{s}"].to_numpy(float)),
             "K": (klo, khi), "M": incluir(lo, hi, linea(L[s]))}
        rangos[s] = R["M"]
        r = {b: d15.resumen(y, *x, fold) for b, x in R.items()}
        w = {b: d15.d7.winkler(y, *x) for b, x in R.items()}
        p1 = d15.puerta_1(r["M"], r["K"], d15.comparar(w["K"], w["M"], pid, fold))
        p2 = d15.puerta_2(r["M"], r["R0"], d15.comparar(w["R0"], w["M"], pid, fold))
        res["rango"][s] = {"brazos": r, "puerta_vs_fijo": p1, "puerta_vs_minmax": p2,
                           "cruza": p1["cruza"] and p2["cruza"]}
    v[["game_id", "player_id", "season", *STATS]].assign(
        **{f"L_{s}": x for s, x in L.items()}).to_parquet(OUT_DIR / "centros.parquet")
    (OUT_DIR / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    lin = []
    for i in sel:
        r = v.loc[i]
        partes = [f"{s} mediana {r[f'B0_{s}']:g} nuevo {L[s][i]:.1f}" + (
            f" rango {rangos[s][0][i]:.0f}-{rangos[s][1][i]:.0f}" if s in rangos else "")
            + f" real {r[s]:.0f}" for s in STATS]
        lin.append(f"{r['fecha']} {r['game_id']} {r['nombre']}: min {r['roll_min']:.1f} bajas "
                   f"{r['min_perdidos']:.1f} Q={int(r['marca_q'])} | " + " | ".join(partes))
    (OUT_DIR / "auditoria_muestra.txt").write_text("\n".join(lin) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:
    etapa = sys.argv[1] if len(sys.argv) > 1 else ""
    if etapa not in ("control", "medir"):
        sys.exit(__doc__)
    if etapa == "medir":
        if SELLO is None:
            sys.exit("D-EXP-17 no está sellado: no se mide.")
        if (OUT_DIR / "results.json").exists():
            sys.exit("results.json ya existe: el pre-registro permite UNA corrida.")
    base = preparar()
    v = control(base)
    if etapa == "medir":
        medir(base, v)


if __name__ == "__main__":
    main()
