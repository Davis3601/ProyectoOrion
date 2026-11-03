"""D-EXP-13 — ¿valen la línea .5 y el rango R1 al 80% para los destacados 3 a 5?

PREGUNTA (pre-registro sellado en CLAUDE.md, 2026-11-02T23:29:05Z, con su anexo):
la línea 50/50 (D-PROD-2a) y el rango R1 de puntos (D-EXP-7) se midieron sobre
el top 2 por equipo. Antes de publicar 5 por equipo (D-PROD-3) se mide, POR RANK
SEPARADO, si las mismas piezas cumplen sus bandas en los puestos 3, 4 y 5.

  LÍNEA .5: evento real >= ceil(B0), B0 = mediana de los últimos 10.
  R1:       B0 ± q * dispersión_10 (dispersión 0 -> B0 ± q_abs), extremos
            publicados como enteros [ceil(lo), floor(hi)] acotados en 0; q
            calibrado en el UNIVERSO del train de cada fold, el método de
            D-EXP-7 (NO se recalibra por rank).

POBLACIÓN: la puerta de D-EXP-12 / D-PROD-2a con TOP 5. construir() de d12 se
IMPORTA sin tocarla; lo único que cambia es el `top` del filtro de producción
(d9.filtrar_selector), que se le pasa por un envoltorio. El envoltorio guarda
también el ranking completo para la frontera "el filtro movió el puesto".

DOS ETAPAS, en este orden y una sola vez cada una:
  congelar  fase 0 (n y error estándar por rank) + muestra de auditoría de 30
            filas (10 por rank 3-5, fronteras incluidas), escrita ANTES del
            control y de cualquier métrica; imprime el SHA-256 de la muestra.
  medir     verifica que la muestra congelada no cambió (hash y filas), corre el
            control de instrumento (rank 1-2 = D-PROD-2a exacto, q de R1 = los de
            D-EXP-7) y, solo si pasa, mide una vez. Control fallido = se detiene
            sin medir los ranks 3-5.

Solo lectura: BigQuery con CloudDataStore EXPLÍCITO (vía d7.load_frame) y los
artefactos locales que ya usan d12 y D-PROD-2a. Escribe únicamente en
data/experiment_top5/. results.json es la marca de corrida única.

Uso:
  python scripts/experiment_destacados_top5.py congelar
  python scripts/experiment_destacados_top5.py medir
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SCRIPTS = Path(__file__).resolve().parent


def _cargar(nombre: str, archivo: str) -> Any:
    spec = importlib.util.spec_from_file_location(nombre, _SCRIPTS / archivo)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


d12 = _cargar("_d12_para_top5", "experiment_destacados_d12.py")
d7, d9 = d12.d7, d12.d9

OUT_DIR = Path("data/experiment_top5")
DPROD2A_RESULTS = Path("data/experiment_dprod2a/results.json")
D7_RANGO_RESULTS = Path("data/experiment_destacados_d7/results_rango.json")
VALID: tuple[str, ...] = d12.VALID

TOP = 5
RANKS_NUEVOS: tuple[int, ...] = (3, 4, 5)
PIEZAS: tuple[str, ...] = ("linea", "r1")
# Bandas pre-registradas (agregada, por fold), inclusivas.
BANDAS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "linea": ((0.48, 0.52), (0.45, 0.55)),   # D-PROD-2a
    "r1": ((0.78, 0.82), (0.75, 0.85)),      # D-EXP-7, cobertura
}
NIVEL_R1 = 0.80
N_MIN_RANK = 3000                            # menos = SIN RESOLUCIÓN, no cruza

# Control de instrumento: la puerta de D-PROD-2a, exacta.
N_TOP2_ESPERADO = 20505
N_TOP2_POR_FOLD = {"2020-21": 2921, "2021-22": 3483, "2022-23": 3552,
                   "2023-24": 3564, "2024-25": 3448, "2025-26": 3537}

AUDIT_SEED = 42
AUDIT_POR_RANK = 10
FRONTERAS: tuple[str, ...] = ("filtro_movio_puesto", "previos_10_justos", "dispersion_0")


# ---------------------------------------------------------------------------
# Funciones PURAS — sin red, unit-testeables
# ---------------------------------------------------------------------------

def linea_acierta(real: Any, b0: Any) -> np.ndarray:
    """Evento de la línea .5: real >= ceil(B0), es decir real > ceil(B0) - 0.5."""
    return np.asarray(real, float) >= np.ceil(np.asarray(b0, float))


def r1_extremos(b0: Any, disp: Any, q: float, q_abs: float) -> tuple[np.ndarray, np.ndarray]:
    """Extremos PUBLICADOS de R1: [ceil(lo), floor(hi)] acotados en 0, con la
    variante absoluta cuando la dispersión es 0 (D-PRE-11, decisión a)."""
    c, d = np.asarray(b0, float), np.asarray(disp, float)
    lo = np.where(d > 0, c - q * d, c - q_abs)
    hi = np.where(d > 0, c + q * d, c + q_abs)
    return np.maximum(np.ceil(lo), 0.0), np.maximum(np.floor(hi), 0.0)


def r1_cubre(real: Any, lo: Any, hi: Any) -> np.ndarray:
    y = np.asarray(real, float)
    return (y >= np.asarray(lo, float)) & (y <= np.asarray(hi, float))


def en_banda(x: float, banda: tuple[float, float]) -> bool:
    return bool(banda[0] <= x <= banda[1])


def puerta(pieza: str, agg: float, folds: list[float], n: int) -> dict[str, Any]:
    """Puerta de un (rank, pieza), sin lectura alternativa: agregado en su banda
    Y todos los folds en la suya; un rank con n < N_MIN_RANK no cruza."""
    b_agg, b_fold = BANDAS[pieza]
    resolucion = n >= N_MIN_RANK
    agg_ok = en_banda(agg, b_agg)
    folds_ok = all(en_banda(f, b_fold) for f in folds)
    return {"resolucion": bool(resolucion), "agregada_en_banda": agg_ok,
            "folds_en_banda": bool(folds_ok),
            "cruza": bool(resolucion and agg_ok and folds_ok)}


def contiguidad(cruza_por_rank: dict[int, bool]) -> int:
    """k = el mayor rank tal que la pieza cruza en TODOS los ranks de 3 a k; si el
    rank 3 no cruza, k = 2 (la pieza se queda en el top 2)."""
    k = 2
    for r in sorted(cruza_por_rank):
        if not cruza_por_rank[r]:
            break
        k = r
    return k


def elegir_auditoria(cands: pd.DataFrame, por_rank: int = AUDIT_POR_RANK,
                     seed: int = AUDIT_SEED) -> tuple[list[int], dict[str, Any]]:
    """Muestra congelada: por cada rank 3-5, una fila de cada frontera (si la
    frontera tiene filas) y el resto al azar, sin repetir. Una frontera vacía NO
    se rellena con otra: se declara (precedente de D-EXP-9).

    `cands`: índice = fila, columnas rank y las de FRONTERAS (bool)."""
    rng = random.Random(seed)
    elegidas: list[int] = []
    info: dict[str, Any] = {}
    for r in RANKS_NUEVOS:
        sub = cands[cands["rank"] == r]
        tomadas: list[int] = []
        vacias = []
        for f in FRONTERAS:
            pool = sorted(i for i in sub.index[sub[f]] if i not in tomadas)
            if pool:
                tomadas.append(rng.choice(pool))
            else:
                vacias.append(f)
        resto = sorted(i for i in sub.index if i not in tomadas)
        tomadas += rng.sample(resto, max(0, por_rank - len(tomadas)))
        elegidas += tomadas
        info[str(r)] = {"filas": len(tomadas), "fronteras_vacias": vacias,
                        "n_frontera": {f: int(sub[f].sum()) for f in FRONTERAS}}
    return elegidas, info


def sha256_archivo(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Construcción de la población (solo lectura)
# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def construir_top5() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], dict[str, Any]]:
    """construir() de d12 con el filtro de producción a TOP 5, más las columnas
    de frontera y la marca de la población de la puerta."""
    original = d9.filtrar_selector
    capturado: dict[str, pd.DataFrame] = {}

    def filtrar_top5(sel_all: pd.DataFrame, estatus: dict, **kw: Any) -> pd.DataFrame:
        out = original(sel_all, estatus, top=TOP)
        capturado["sel"] = out
        return out

    d9.filtrar_selector = filtrar_top5
    try:
        df, games, _, names = d7.load_frame()
        u, info = d12.construir(df, games)
    finally:
        d9.filtrar_selector = original

    sel = capturado["sel"]
    movido = {(g, int(p)) for g, p, a, b in
              zip(sel["game_id"], sel["player_id"], sel["sel_rank"], sel["rank_prod"]) if a != b}
    u["filtro_movio_puesto"] = [(g, int(p)) in movido for g, p in zip(u["game_id"], u["player_id"])]

    jug = df[df["minutes"] > 0][["game_id", "player_id", "game_date"]].copy()
    jug = jug.sort_values(["player_id", "game_date"], kind="stable")
    jug["previos"] = jug.groupby("player_id").cumcount()
    u = u.merge(jug[["game_id", "player_id", "previos"]], on=["game_id", "player_id"],
                how="left", validate="one_to_one")
    u["previos_10_justos"] = u["previos"] == d7.MIN_PREV
    u["dispersion_0"] = u["disp_pts"] == 0
    u["puerta"] = (u["season"].isin(VALID) & u["primaria"] & ~u["arranque"] & ~u["nys"])
    u["rank"] = u["rank_prod"].astype("Int64")
    return u, games, names, info


def calibrar_r1(u: pd.DataFrame) -> dict[str, dict[str, float]]:
    """q por fold sobre el UNIVERSO del train (temporadas anteriores), como D-EXP-7."""
    q = {}
    for season in VALID:
        tr = u[u["season"] < season]
        q[season] = {"q": d7.conformal_q(tr["pts"], tr["B0_pts"], tr["disp_pts"], NIVEL_R1),
                     "q_abs": d7.conformal_q(tr["pts"], tr["B0_pts"], None, NIVEL_R1),
                     "n_train": int(len(tr))}
    return q


def piezas_por_fila(p: pd.DataFrame, q: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Línea, R1 publicado y R0 de cada fila de la puerta, con su fold."""
    out = p.copy()
    out["linea"] = np.ceil(out["B0_pts"].astype(float)) - 0.5
    out["linea_ok"] = linea_acierta(out["pts"], out["B0_pts"])
    lo = pd.Series(np.nan, index=out.index)
    hi = pd.Series(np.nan, index=out.index)
    for season in VALID:
        m = out["season"] == season
        a, b = r1_extremos(out.loc[m, "B0_pts"], out.loc[m, "disp_pts"],
                           q[season]["q"], q[season]["q_abs"])
        lo[m], hi[m] = a, b
    out["r1_lo"], out["r1_hi"] = lo, hi
    out["r1_ok"] = r1_cubre(out["pts"], lo, hi)
    out["r0_ok"] = r1_cubre(out["pts"], out["min_pts"], out["max_pts"])
    return out


# ---------------------------------------------------------------------------
# Etapa 1: congelar
# ---------------------------------------------------------------------------

def congelar() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUT_DIR / "audit_sample.json"
    if audit_path.exists():
        sys.exit("audit_sample.json ya existe: la muestra se congela UNA vez.")
    u, games, names, info = construir_top5()
    p = u[u["puerta"]]

    n_rank = {int(r): int((p["rank"] == r).sum()) for r in range(1, TOP + 1)}
    n_rank_fold = {int(r): {s: int(((p["rank"] == r) & (p["season"] == s)).sum()) for s in VALID}
                   for r in range(1, TOP + 1)}
    fase0: dict[str, Any] = {
        "sellado_utc": _ts(), "pre_registro": "2026-11-02T23:29:05Z",
        "n_puerta_top5": int(len(p)), "n_por_rank": n_rank, "n_por_rank_y_fold": n_rank_fold,
        "n_min_rank": N_MIN_RANK,
        "se_pp": {pieza: {int(r): {
            "agregada": round(100 * float(np.sqrt(nv * (1 - nv) / max(n_rank[r], 1))), 3),
            "por_fold_max": round(100 * max(float(np.sqrt(nv * (1 - nv) / max(n, 1)))
                                            for n in n_rank_fold[r].values()), 3)}
            for r in range(1, TOP + 1)} for pieza, nv in (("linea", 0.5), ("r1", NIVEL_R1))},
        "nota": "error estándar binomial = COTA OPTIMISTA: las filas de un mismo jugador "
                "no son independientes",
        "info_estatus": info}
    (OUT_DIR / "fase0.json").write_text(json.dumps(fase0, ensure_ascii=False, indent=1,
                                                   default=str), encoding="utf-8")

    cands = p[p["rank"].isin(RANKS_NUEVOS)][["rank", *FRONTERAS]].copy()
    cands["rank"] = cands["rank"].astype(int)
    elegidas, info_aud = elegir_auditoria(cands)
    q = calibrar_r1(u)
    pz = piezas_por_fila(p.loc[elegidas], q)
    filas = []
    for i in elegidas:
        r = pz.loc[i]
        filas.append({
            "fila": int(i), "fecha": r["fecha"], "game_id": r["game_id"],
            "player_id": int(r["player_id"]),
            "jugador": names.get(int(r["player_id"]), f"#{int(r['player_id'])}"),
            "team_id": int(r["team_id"]), "rank": int(r["rank"]), "season": r["season"],
            "fronteras": [f for f in FRONTERAS if bool(r[f])], "previos": int(r["previos"]),
            "B0_pts": float(r["B0_pts"]), "disp_pts": float(r["disp_pts"]),
            "linea": float(r["linea"]), "r1": [float(r["r1_lo"]), float(r["r1_hi"])],
            "r0": [float(r["min_pts"]), float(r["max_pts"])], "real_pts": float(r["pts"])})
    audit_path.write_text(json.dumps({"sellado_utc": _ts(), "seed": AUDIT_SEED,
                                      "estratos": info_aud, "filas": filas},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "auditoria_muestra.txt").write_text(render_auditoria(filas), encoding="utf-8")
    print(json.dumps({"n_puerta_top5": fase0["n_puerta_top5"], "n_por_rank": n_rank,
                      "n_por_rank_y_fold": n_rank_fold, "auditoria": info_aud}, indent=1))
    print(f"SHA-256 audit_sample.json: {sha256_archivo(audit_path)}")


# ---------------------------------------------------------------------------
# Etapa 2: medir
# ---------------------------------------------------------------------------

def medir(hash_esperado: str) -> None:
    marca = OUT_DIR / "results.json"
    audit_path = OUT_DIR / "audit_sample.json"
    if marca.exists():
        sys.exit("results.json ya existe: el pre-registro permite UNA corrida.")
    if not audit_path.exists():
        sys.exit("Falta audit_sample.json: primero `congelar`.")
    if sha256_archivo(audit_path) != hash_esperado:
        sys.exit("El hash de audit_sample.json no coincide con el registrado. Se detiene.")
    t0 = _ts()
    u, games, names, _ = construir_top5()
    p = u[u["puerta"]]

    # ── Control de instrumento, ANTES de medir ──
    aud = json.loads(audit_path.read_text(encoding="utf-8"))
    for f in aud["filas"]:
        assert f["fila"] in p.index and int(p.loc[f["fila"], "player_id"]) == f["player_id"] \
            and int(p.loc[f["fila"], "rank"]) == f["rank"], f"muestra no reproducible: {f}"
    top2 = p[p["rank"] <= 2]
    n_fold = {s: int((top2["season"] == s).sum()) for s in VALID}
    ref = json.loads(DPROD2A_RESULTS.read_text(encoding="utf-8"))["por_stat"]["pts"]
    hit2 = linea_acierta(top2["pts"], top2["B0_pts"])
    agg2 = float(hit2.mean())
    fold2 = {s: float(hit2[(top2["season"] == s).to_numpy()].mean()) for s in VALID}
    q = calibrar_r1(u)
    q_d7 = json.loads(D7_RANGO_RESULTS.read_text(encoding="utf-8"))["por_stat"]["pts"]["R1"]["q_por_fold"]
    control = {
        "n_top2": len(top2), "n_top2_por_fold": n_fold,
        "linea_top2": agg2, "linea_top2_por_fold": fold2,
        "linea_dprod2a": ref["acierto"], "linea_dprod2a_por_fold": ref["acierto_por_fold"],
        "q_r1": {s: q[s]["q"] for s in VALID}, "q_r1_d7": q_d7}
    fallos = []
    if len(top2) != N_TOP2_ESPERADO or n_fold != N_TOP2_POR_FOLD:
        fallos.append("n del top 2 distinto de D-PROD-2a")
    if agg2 != ref["acierto"] or any(fold2[s] != ref["acierto_por_fold"][s] for s in VALID):
        fallos.append("acierto de la línea del top 2 distinto de D-PROD-2a")
    if any(q[s]["q"] != q_d7[s] for s in VALID):
        fallos.append("q de R1 distinto de D-EXP-7")
    print(json.dumps(control, indent=1), flush=True)
    if fallos:
        (OUT_DIR / "control_fallido.json").write_text(
            json.dumps({"fallos": fallos, **control}, indent=1), encoding="utf-8")
        sys.exit(f"CONTROL FALLIDO: {fallos}. Se detiene sin medir los ranks 3-5.")
    print("Control de instrumento: PASA", flush=True)

    # ── Métricas, una sola vez ──
    pz = piezas_por_fila(p, q)
    res: dict[str, Any] = {"inicio_utc": t0, "pre_registro": "2026-11-02T23:29:05Z",
                           "hash_auditoria": hash_esperado, "control": control,
                           "q_r1": q, "por_rank": {}}
    for r in range(1, TOP + 1):
        m = pz["rank"] == r
        rec: dict[str, Any] = {"n": int(m.sum()),
                               "n_por_fold": {s: int((m & (pz["season"] == s)).sum()) for s in VALID}}
        for pieza, col in (("linea", "linea_ok"), ("r1", "r1_ok")):
            agg = float(pz.loc[m, col].mean())
            folds = {s: float(pz.loc[m & (pz["season"] == s), col].mean()) for s in VALID}
            rec[pieza] = {"agregada": agg, "por_fold": folds}
            if r in RANKS_NUEVOS:
                rec[pieza]["puerta"] = puerta(pieza, agg, list(folds.values()), rec["n"])
        mm = pz.loc[m]
        w1 = d7.winkler(mm["pts"], mm["r1_lo"], mm["r1_hi"])
        w0 = d7.winkler(mm["pts"], mm["min_pts"], mm["max_pts"])
        dw = w0 - w1
        se = float(dw.std(ddof=1) / np.sqrt(len(dw)))
        rec["descriptivo"] = {
            "r0_cobertura": float(mm["r0_ok"].mean()),
            "r1_ancho": float((mm["r1_hi"] - mm["r1_lo"]).mean()),
            "r0_ancho": float((mm["max_pts"] - mm["min_pts"]).mean()),
            "winkler_r0_menos_r1": {"media": float(dw.mean()),
                                    "ic95": [float(dw.mean() - 1.96 * se),
                                             float(dw.mean() + 1.96 * se)]},
            "b0_medio": float(mm["B0_pts"].mean()),
            "mediana_entera": float((mm["B0_pts"] % 1 == 0).mean())}
        res["por_rank"][str(r)] = rec
    res["contiguidad"] = {
        pieza: contiguidad({r: res["por_rank"][str(r)][pieza]["puerta"]["cruza"]
                            for r in RANKS_NUEVOS}) for pieza in PIEZAS}

    # Verificación de la auditoría con las piezas recalculadas en esta corrida.
    verif = []
    for f in aud["filas"]:
        x = pz.loc[f["fila"]]
        verif.append({"fila": f["fila"],
                      "linea_igual": float(x["linea"]) == f["linea"],
                      "r1_igual": [float(x["r1_lo"]), float(x["r1_hi"])] == f["r1"],
                      "real_igual": float(x["pts"]) == f["real_pts"]})
    res["verificacion_auditoria"] = {
        "filas": len(verif), "todas_iguales": all(all(v[k] for k in v if k != "fila")
                                                  for v in verif)}
    res["fin_utc"] = _ts()
    marca.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    texto = render(res)
    (OUT_DIR / "tabla.txt").write_text(texto, encoding="utf-8")
    print(texto)


def render_auditoria(filas: list[dict]) -> str:
    lin = ["D-EXP-13 — muestra de auditoría (10 filas por rank 3-5, seed 42, fronteras "
           "incluidas), congelada ANTES del control y de cualquier métrica.",
           "Línea = ceil(B0) - 0.5, acierta si real >= ceil(B0). R1 publicado = "
           "[ceil(lo), floor(hi)] acotado en 0; cubre si lo <= real <= hi.", ""]
    for n, f in enumerate(filas, start=1):
        fr = ",".join(f["fronteras"]) or "-"
        lin.append(f"{n:>2}. rank {f['rank']}  {f['fecha']} {f['game_id']}  {f['jugador']} "
                   f"(team {f['team_id']})  {f['season']}  previos {f['previos']}  "
                   f"fronteras: {fr}")
        lin.append(f"      B0 {f['B0_pts']:5.1f}  disp {f['disp_pts']:5.2f}  línea "
                   f"{f['linea']:5.1f}  R1 {f['r1'][0]:.0f}-{f['r1'][1]:.0f}  R0 "
                   f"{f['r0'][0]:.0f}-{f['r0'][1]:.0f}  real {f['real_pts']:.0f}  "
                   f"línea {'sí' if f['real_pts'] >= f['linea'] else 'no'}  R1 "
                   f"{'sí' if f['r1'][0] <= f['real_pts'] <= f['r1'][1] else 'no'}")
    return "\n".join(lin) + "\n"


def render(res: dict[str, Any]) -> str:
    L = ["D-EXP-13 — línea .5 y R1 de puntos por rank (puerta de D-EXP-12 con top 5)", "",
         "rank      n   línea agg  folds (" + " ".join(VALID) + ")",
         "               R1 cob     folds"]
    for r in range(1, TOP + 1):
        x = res["por_rank"][str(r)]
        for pieza in PIEZAS:
            fol = " ".join(f"{100 * v:.1f}" for v in x[pieza]["por_fold"].values())
            pu = x[pieza].get("puerta")
            est = "control" if pu is None else ("CRUZA" if pu["cruza"] else "no cruza")
            cab = f"{r:>4} {x['n']:>6}" if pieza == "linea" else " " * 11
            L.append(f"{cab}   {pieza:<5} {100 * x[pieza]['agregada']:6.2f}%  {fol}  | {est}")
        dsc = x["descriptivo"]
        L.append(f"{'':11}   R0 cob {100 * dsc['r0_cobertura']:.1f}%  ancho R1 "
                 f"{dsc['r1_ancho']:.2f} R0 {dsc['r0_ancho']:.2f}  Winkler R0-R1 "
                 f"{dsc['winkler_r0_menos_r1']['media']:+.3f} "
                 f"[{dsc['winkler_r0_menos_r1']['ic95'][0]:+.3f}, "
                 f"{dsc['winkler_r0_menos_r1']['ic95'][1]:+.3f}]  B0 medio "
                 f"{dsc['b0_medio']:.1f}  mediana entera {100 * dsc['mediana_entera']:.1f}%")
    L.append("")
    L.append("CONTIGÜIDAD: " + ", ".join(f"{p} hasta el rank {k}"
                                         for p, k in res["contiguidad"].items()))
    L.append(f"verificación de la auditoría: {res['verificacion_auditoria']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "congelar":
        congelar()
    elif len(sys.argv) >= 3 and sys.argv[1] == "medir":
        medir(sys.argv[2])
    else:
        sys.exit("uso: congelar | medir <sha256 de audit_sample.json>")
