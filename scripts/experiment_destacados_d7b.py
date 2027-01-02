"""D-EXP-7b, FASE 0: potencia de C2 (vida media 8) contra B0 en puntos.

Solo temporadas hasta 2025-26: el pre-registro prohíbe calcular C2 para ningún
partido de 2026-27 antes del 2026-12-31, y un assert lo impide en la fase 0.

    python scripts/experiment_destacados_d7b.py            # fase 0 (ya corrida)
    python scripts/experiment_destacados_d7b.py intermedia # lectura del 2026-12-31: NO adjudica

Lo SELLADO: sd pareada en la población primaria de D-EXP-7, extrapolada a
n = 3 800. Lo DESCRIPTIVO (no cambia la puerta): la misma cuenta sin arranque y
con error agrupado por jugador, porque las filas de un mismo jugador no son
independientes y la cota sellada es optimista.

Solo lectura (BigQuery). Las funciones de D-EXP-7 se importan sin tocarlas.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "_d7", Path(__file__).resolve().parent / "experiment_destacados_d7.py")
d7 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(d7)

OUT = Path("data/experiment_destacados_d7b/fase0.json")
HALFLIFE = 8
N_ESPERADO = 3800
UMBRAL = 0.03
Z = 2.8                       # 80% de potencia, dos colas al 5% (la de D-EXP-3)
PROHIBIDA_DESDE = "2026-27"
# Lectura intermedia: destacados publicados fuera del arranque y posteriores al sello.
INTERMEDIA = Path("data/experiment_destacados_d7b/intermedia.json")
CONF_DESDE, CONF_HASTA = "2026-11-10", "2026-12-31"
MAX_NO_EVALUABLES = 0.15


def assert_sin_temporada_viva(seasons: pd.Series) -> None:
    """Falla si hay una sola fila de 2026-27 o posterior."""
    malas = sorted(s for s in seasons.unique() if s >= PROHIBIDA_DESDE)
    if malas:
        raise RuntimeError(f"D-EXP-7b: prohibido usar {malas} antes del 2026-12-31")


def design_effect(d: np.ndarray, grupo: np.ndarray) -> float:
    """Varianza de la media agrupada por jugador / varianza suponiendo independencia."""
    n = len(d)
    r = d - d.mean()
    sumas = pd.Series(r).groupby(np.asarray(grupo)).sum().to_numpy()
    k = len(sumas)
    return float((k / (k - 1)) * (sumas**2).sum() / n**2 / (d.var(ddof=1) / n))


def prob_cruzar(efecto: float, se_rel: float, umbral: float) -> float:
    """P(mejora medida >= umbral Y IC95 > 0) si la mejora real es `efecto`."""
    corte = max(umbral, 1.96 * se_rel)
    return 1 - NormalDist(efecto, se_rel).cdf(corte)


def resumen(df: pd.DataFrame, n: int = N_ESPERADO) -> dict:
    d = (np.abs(df["pts"] - df["B0_pts"]) - np.abs(df["pts"] - df["C2_pts"])).to_numpy(float)
    mae = float(np.abs(df["pts"] - df["B0_pts"]).mean())
    sd = float(d.std(ddof=1))
    # Por temporada: la evaluación viva será UNA temporada, no seis apiladas.
    deffs = {s: round(design_effect(d[(df["season"] == s).to_numpy()],
                                    g["player_id"].to_numpy()), 3)
             for s, g in df.groupby("season")}
    deff = float(np.mean(list(deffs.values())))
    simple, agrup = Z * sd / np.sqrt(n), Z * sd * np.sqrt(deff) / np.sqrt(n)
    se_rel = agrup / Z / mae
    return {"n_filas": len(df), "mae_b0": mae, "sd_pareada": sd,
            "mejora_rel_historica": float(d.mean() / mae),
            "mejora_por_temporada": {
                s: round(float(d[(df["season"] == s).to_numpy()].mean()
                               / np.abs(g["pts"] - g["B0_pts"]).mean()), 4)
                for s, g in df.groupby("season")},
            "mde_abs": simple, "mde_rel": simple / mae,
            "deff_por_temporada": deffs, "deff_medio": deff,
            "mde_rel_agrupado": agrup / mae, "se_rel_agrupado": se_rel,
            "prob_cruzar_si_mejora_real": {
                f"{e:.1%}": round(prob_cruzar(e, se_rel, max(UMBRAL, simple / mae)), 3)
                for e in (0.0, 0.02, 0.025, 0.03, 0.035, 0.04)}}


def separar(filas: list[dict], clasificar) -> tuple[pd.DataFrame, dict]:
    """Enmienda del 2026-10-27: rank 1-2; ventana corta fuera; solo 'evaluado' entra."""
    top = [f for f in filas if int(f["rank"] or 1) <= 2]
    largas = [f for f in top if f["games_in_window"] == 10]
    vers = [clasificar(f)["veredicto"] for f in largas]
    cuenta = {v: vers.count(v) for v in ("evaluado", "no_jugo", "equipo_distinto")}
    frac = 1 - cuenta["evaluado"] / len(largas)
    ok = pd.DataFrame([{"game_id": f["game_id"], "player_id": int(f["player_id"]),
                        "centro_log": float(f["pts_median"])}
                       for f, v in zip(largas, vers) if v == "evaluado"])
    return ok, {"publicados_rank_1_2": len(top), "ventana_corta": len(top) - len(largas), **cuenta,
                "no_evaluables": frac, "hallazgo_selector": frac > MAX_NO_EVALUABLES}


def contraste(d: pd.DataFrame, stat: str) -> dict:
    """C2 (vida media 8) contra B0: MAE pareado, positivo = C2 acierta más."""
    e0, e2 = np.abs(d[stat] - d[f"B0_{stat}"]), np.abs(d[stat] - d[f"C2_{stat}"])
    x = (e0 - e2).to_numpy(float)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    mes = pd.to_datetime(d["game_date"]).dt.strftime("%Y-%m")
    return {"n": len(x), "mae_b0": float(e0.mean()), "mae_c2": float(e2.mean()),
            "mejora_rel": m / float(e0.mean()), "ic95": [m - 1.96 * se, m + 1.96 * se],
            "se_agrupado": se * design_effect(x, d["player_id"].to_numpy()) ** 0.5,
            "mde_rel": Z * se / float(e0.mean()),
            "mejora_rel_por_mes": {k: float((e0 - e2)[mes == k].mean() / e0[mes == k].mean())
                                   for k in sorted(mes.unique())}}


def intermedia() -> None:
    """NO ADJUDICA: la puerta se aplica al final de la temporada regular."""
    from google.cloud import bigquery

    from nba_predictor.config import settings
    from nba_predictor.storage.cloud import CloudDataStore

    if date.today() <= date.fromisoformat(CONF_HASTA):
        raise SystemExit(f"la lectura intermedia es posterior al {CONF_HASTA}")
    if INTERMEDIA.exists():
        raise SystemExit(f"{INTERMEDIA} ya existe: se lee una vez")
    sp = importlib.util.spec_from_file_location(
        "_seg_d7b", Path(__file__).resolve().parent / "seguimiento_destacados.py")
    seg = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(seg)
    store = CloudDataStore(settings.gcp_project_id, settings.bq_dataset, settings.gcs_bucket)
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("desde", "DATE", CONF_DESDE),
        bigquery.ScalarQueryParameter("hasta", "DATE", CONF_HASTA)])
    t = f"{settings.gcp_project_id}.{settings.bq_dataset}"
    filas = [dict(r.items()) for r in store._bq.query(seg._SQL.format(t=t), job_config=cfg).result()]
    ok, cuenta = separar(filas, seg.classify_row)
    df, games, _, _ = d7.load_frame()
    if pd.to_datetime(games["game_date"]).max() < pd.Timestamp(CONF_HASTA):
        raise SystemExit("falta ingesta del último día")
    u = d7.add_center_arms(df[df["minutes"] > 0].copy(), halflife=HALFLIFE)
    d = ok.merge(u, on=["game_id", "player_id"], how="left", validate="one_to_one")
    cols = [f"{b}_{s}" for b in ("B0", "C2") for s in d7.STATS]
    if d[cols].isna().any().any() or (d["B0_pts"] - d["centro_log"]).abs().max() > 1e-6:
        raise RuntimeError("CONTROL FALLIDO: el centro recalculado no es el publicado")
    if d7.season_start_flags(d, games).any():
        raise RuntimeError("CONTROL FALLIDO: hay filas del régimen de arranque")
    res = {"generado_utc": datetime.now(timezone.utc).isoformat(), "adjudica": False,
           "desde": CONF_DESDE, "hasta": CONF_HASTA, "poblacion": cuenta,
           "pts": contraste(d, "pts"),
           "descriptivo": {s: contraste(d, s) for s in d7.STATS if s != "pts"}}
    INTERMEDIA.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


def main() -> None:
    if sys.argv[1:] == ["intermedia"]:
        return intermedia()
    if OUT.exists():
        raise SystemExit(f"{OUT} ya existe: la fase 0 se corre una vez")
    df, games, _, _ = d7.load_frame()
    # La carga trae 2026-27 desde la nube: se descarta ANTES de calcular nada.
    df = df[df["season"] < PROHIBIDA_DESDE].copy()
    games = games[games["season"] < PROHIBIDA_DESDE].copy()
    assert_sin_temporada_viva(df["season"])
    sel = d7.reconstruct_selector(df, games)
    u = d7.add_center_arms(df[df["minutes"] > 0].copy(), halflife=HALFLIFE)
    u = u.dropna(subset=[f"{b}_{s}" for b in ("B0", "C1") for s in d7.STATS])
    u = u[u["season"].isin(d7.VALID_SEASONS)]
    k = ["game_id", "player_id"]
    prim = u[pd.MultiIndex.from_frame(u[k]).isin(pd.MultiIndex.from_frame(sel[k]))].copy()
    # Control: mismas filas y misma mejora que el barrido de D-EXP-7.
    ref = json.loads((d7.OUT_DIR / "barrido.json").read_text(encoding="utf-8"))
    sellado = resumen(prim)
    esperado = ref["centro"]["pts"]["C2_hl8"]["mejora_rel"]
    if len(prim) != ref["n_primaria"] or abs(sellado["mejora_rel_historica"] - esperado) > 1e-4:
        raise RuntimeError(f"CONTROL FALLIDO: n={len(prim)}, "
                           f"{sellado['mejora_rel_historica']} vs {esperado}")
    fuera = prim[~d7.season_start_flags(prim, games).to_numpy()]
    res = {"generado_utc": datetime.now(timezone.utc).isoformat(),
           "control": "PASA: n y mejora idénticos al barrido de D-EXP-7",
           "n_esperado": N_ESPERADO, "sellado_primaria": sellado,
           "umbral_puerta": max(UMBRAL, sellado["mde_rel"]),
           "descriptivo_sin_arranque": resumen(fuera)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
