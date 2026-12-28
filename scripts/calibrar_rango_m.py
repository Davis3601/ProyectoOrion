"""Genera nba_predictor/api/range_m_v1.json y verifica producción contra D-EXP-15.

    python scripts/calibrar_rango_m.py

El ajuste es EXACTAMENTE el de la etapa `confirmar` (temporadas 2018-19 a 2024-25,
calibración 2025-26), pasado a unidades originales para no llevar sklearn a
producción. Después recalcula los destacados publicados del 10-nov al 27-dic con las
funciones de producción (historial de tres temporadas, solo partidos anteriores) y
exige los mismos enteros que el experimento.

*** SOLO LECTURA DE LA NUBE *** (CloudDataStore explícito, vía el experimento).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
_sp = importlib.util.spec_from_file_location("_d15", RAIZ / "scripts/experiment_rango_d15.py")
x = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(x)


def main() -> None:
    from nba_predictor.api import range_model as rm
    from nba_predictor.api.player_highlights import recent_seasons

    capturados = []

    def fabrica(q: float):
        m = x._lineal(q)
        capturados.append(m)
        return m

    pub = x._publicados()
    u, base, played = x.preparar()
    c = pub.merge(u, on=["game_id", "player_id"], how="left", validate="one_to_one")
    gm = u.drop_duplicates("game_id").set_index("game_id")
    aus = {g: (json.loads(a) if isinstance(a, str) else a)
           for g, a in pub.attrs["ausencias"].items() if g in gm.index}
    outs = [{"game_id": g, "team_id": int(gm.at[g, f"{la}_team_id"]), "player_id": int(p),
             "game_date": gm.at[g, "game_date"]}
            for g, a in aus.items() for la in ("home", "away") for p in a.get(la, [])]
    c["min_perdidos"] = x.bajas_por_fila(c, pd.DataFrame(outs), played)
    c["marca_q"] = (c["status_flag"] == "Q").astype(float)
    lo, hi, info = x.ajustar(x.train_m(base, "2026-27"), c, fabrica)
    lo, hi = x.enteros(lo, hi)
    lo, hi, _ = x.incluir_linea(lo, hi, c["centro_log"])

    conf = json.loads((x.OUT_DIR / "confirmacion.json").read_text(encoding="utf-8"))
    assert info["correccion"] == conf["calibracion"]["correccion"], "ajuste distinto al confirmado"
    assert float((hi - lo).mean()) == conf["finalista_res"]["ancho"], "rangos distintos"

    modelo = {"version": "range_m_v1", "generado_utc": datetime.now(timezone.utc).isoformat(),
              "origen": "D-EXP-15 confirmar", "n_ajuste": info["n_ajuste"],
              "n_calibracion": info["n_calibracion"], "calibra": info["calibra"],
              "nivel": x.NIVEL, "correccion": info["correccion"]}
    for n, m in zip(("q10", "q90"), capturados):
        sc, qr = m[0], m[-1]
        b = qr.coef_ / sc.scale_
        modelo[n] = {"intercepto": float(qr.intercept_ - (b * sc.mean_).sum()),
                     "coef": dict(zip(x.FEATURES, map(float, b)))}
    rm._MODEL_PATH.write_text(json.dumps(modelo, indent=1) + "\n", encoding="utf-8")
    rm.load_model.cache_clear()

    # Equivalencia producción <-> experimento, fila a fila.
    from nba_predictor.config import settings
    from nba_predictor.storage.cloud import CloudDataStore

    st = CloudDataStore(settings.gcp_project_id, settings.bq_dataset, settings.gcs_bucket)
    fechas = st.load_games()[["game_id", "game_date"]]
    fechas["game_date"] = pd.to_datetime(fechas["game_date"])
    tgs = pd.concat([st.load_team_game_stats(season=s) for s in ("2025-26", "2026-27")]).merge(
        fechas, on="game_id")
    q = {(g, int(p)) for g, p, s in zip(c["game_id"], c["player_id"], c["status_flag"]) if s == "Q"}
    peor, distintos = 0.0, []
    for dia, d in c.groupby("game_date"):
        fecha = dia.date()
        h = played[(played["game_date"] < dia) & played["season"].isin(recent_seasons(fecha))]
        ctx = rm.team_context(tgs[tgs["game_date"] < dia], fecha)
        for i, r in d.iterrows():
            local = int(r["team_id"]) == int(gm.at[r["game_id"], "home_team_id"])
            est = {int(p): "Out" for p in aus[r["game_id"]].get("home" if local else "away", [])}
            if (r["game_id"], int(r["player_id"])) in q:
                est[int(r["player_id"])] = "Questionable"
            f = rm.player_features(h, int(r["player_id"]), int(r["team_id"]), target_date=fecha,
                                   is_home=local, own=ctx[int(r["team_id"])],
                                   opponent=ctx[int(r["opp_team_id"])], statuses=est)
            peor = max(peor, *(abs(f[k] - float(r[k])) for k in x.FEATURES))
            if rm.pts_range(f) != (lo[i], hi[i]):
                distintos.append((r["game_id"], int(r["player_id"]), rm.pts_range(f),
                                  (lo[i], hi[i]), {k: (f[k], float(r[k])) for k in x.FEATURES
                                                   if not np.isclose(f[k], float(r[k]))}))
    print(f"filas {len(c)} | con bajas {(c['min_perdidos'] > 0).sum()} | con Q "
          f"{int(c['marca_q'].sum())} | mayor diferencia de covariable {peor:.2e} | "
          f"rangos distintos {len(distintos)}")
    for e in distintos[:10]:
        print(" ", e)
    if distintos:
        sys.exit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
