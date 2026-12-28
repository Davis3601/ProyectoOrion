"""D-EXP-7b, FASE 0: potencia de C2 (vida media 8) contra B0 en puntos.

Solo temporadas hasta 2025-26: el pre-registro prohíbe calcular C2 para ningún
partido de 2026-27 antes del 2026-12-31, y un assert lo impide. Este script NO
contiene la lectura intermedia ni la final.

Lo SELLADO: sd pareada en la población primaria de D-EXP-7, extrapolada a
n = 3 800. Lo DESCRIPTIVO (no cambia la puerta): la misma cuenta sin arranque y
con error agrupado por jugador, porque las filas de un mismo jugador no son
independientes y la cota sellada es optimista.

Solo lectura (BigQuery). Las funciones de D-EXP-7 se importan sin tocarlas.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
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


def main() -> None:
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
