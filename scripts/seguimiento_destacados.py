"""Seguimiento diario de los destacados publicados contra el resultado real.

Instrumento (no experimento) del pre-registro D-EXP-7: automatiza la medición
manual de Antonio (2026-10-25). Para cada destacado de la SERVIDA DE RECORD
(regla congelada en D-PRE-1 addendum: la más cercana a las 13:00 CDMX dentro
de [12:50, 13:30] del día del partido; si no hay, la más temprana de ese día)
cruza player_predictions_log contra player_game_stats y reporta:
  - puntos dentro del RANGO publicado [pts_min, pts_max] (cobertura);
  - error absoluto de la MEDIANA publicada en pts, reb, ast y 3P;
  - casos no evaluables: no jugó (sin fila o 0 minutos) y equipo distinto
    (el jugador jugó con otro equipo que el publicado).

Solo se evalúan partidos cuyo game_date es posterior a predicted_at_utc (la
predicción se publicó antes del partido), misma regla que el grading del
criterio. Los destacados no tienen no-peeking: no hay criterio pre-registrado
sobre ellos.

*** SOLO LECTURA DE LA NUBE. *** CloudDataStore construido EXPLÍCITAMENTE
(convención de scripts); no escribe en BigQuery ni en GCS. Única salida:
data/seguimiento_destacados/{desde}_{hasta}.json y la tabla por consola.

Uso:
    python scripts/seguimiento_destacados.py                  # desde el 2026-10-21
    python scripts/seguimiento_destacados.py --desde 2026-10-20 --hasta 2026-10-24
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUT_DIR = Path("data/seguimiento_destacados")
STATS = ("pts", "reb", "ast", "fg3m")

# SQL de la servida de record + cruce con el resultado real. Una sola consulta:
# los números los da BigQuery, la clasificación la hace classify_row (pura).
_SQL = """
WITH rec AS (
  SELECT l.*,
    ROW_NUMBER() OVER (
      PARTITION BY l.game_id, l.player_id
      ORDER BY
        IF(TIME(l.predicted_at_utc, 'America/Mexico_City')
           BETWEEN TIME '12:50:00' AND TIME '13:30:00', 0, 1),
        IF(TIME(l.predicted_at_utc, 'America/Mexico_City')
           BETWEEN TIME '12:50:00' AND TIME '13:30:00',
           ABS(TIME_DIFF(TIME(l.predicted_at_utc, 'America/Mexico_City'),
                         TIME '13:00:00', SECOND)),
           UNIX_SECONDS(l.predicted_at_utc))
    ) AS rn
  FROM `{t}.player_predictions_log` l
  WHERE l.game_date BETWEEN @desde AND @hasta
    AND DATE(l.predicted_at_utc, 'America/Mexico_City') = l.game_date
)
SELECT r.game_date, r.game_id, r.player_id, r.player_name, r.team_tricode,
       r.status_flag, r.rank, r.pts_median, r.pts_min, r.pts_max, r.games_in_window,
       r.reb_median, r.ast_median, r.fg3m_median, r.served_by, r.pts_line,
       s.minutes, s.fgm, s.fg3m, s.ftm, s.oreb, s.dreb, s.ast,
       tm.abbreviation AS real_tricode,
       otro.abbreviation AS tricode_ese_dia
FROM rec r
LEFT JOIN `{t}.player_game_stats` s
  ON s.game_id = r.game_id AND s.player_id = r.player_id
LEFT JOIN `{t}.teams` tm ON tm.team_id = s.team_id
LEFT JOIN (
  SELECT ps.player_id, g.game_date, ANY_VALUE(t2.abbreviation) AS abbreviation
  FROM `{t}.player_game_stats` ps
  JOIN `{t}.games` g USING (game_id)
  JOIN `{t}.teams` t2 ON t2.team_id = ps.team_id
  WHERE g.game_date BETWEEN @desde AND @hasta
  GROUP BY 1, 2
) otro ON otro.player_id = r.player_id AND otro.game_date = r.game_date
WHERE r.rn = 1
ORDER BY r.game_date, r.game_id, r.team_tricode, r.rank
"""


def classify_row(row: dict[str, Any]) -> dict[str, Any]:
    """Una fila de record + su resultado real -> veredicto. Función PURA.

    Sin fila en player_game_stats o con 0 minutos = no jugó. El partido aún
    sin ingestar también cae aquí: el llamador filtra por fecha.
    """
    out: dict[str, Any] = {
        "game_date": str(row["game_date"]), "game_id": row["game_id"],
        "player": row["player_name"], "team": row["team_tricode"],
        "rank": row.get("rank"), "status": row.get("status_flag"),
        "games_in_window": row.get("games_in_window"),
        "pts_line": row.get("pts_line"),
    }
    minutos = row.get("minutes")
    if row.get("real_tricode") is None:
        # No está en el partido publicado. Si ese día jugó con OTRO equipo, el
        # destacado estaba mal atribuido (traspaso no visto), no "no jugó".
        otro = row.get("tricode_ese_dia")
        if otro and otro != row["team_tricode"]:
            out["veredicto"] = "equipo_distinto"
            out["real_team"] = otro
        else:
            out["veredicto"] = "no_jugo"
        return out
    if not minutos:
        out["veredicto"] = "no_jugo"
        return out
    if row["real_tricode"] != row["team_tricode"]:
        out["veredicto"] = "equipo_distinto"
        out["real_team"] = row["real_tricode"]
        return out
    real = {
        "pts": 2 * row["fgm"] + row["fg3m"] + row["ftm"],
        "reb": row["oreb"] + row["dreb"],
        "ast": row["ast"],
        "fg3m": row["fg3m"],
    }
    out["veredicto"] = "evaluado"
    out["real"] = real
    # Línea 50/50 (D-PROD-2): acierta si real > línea (= real >= ceil(B0)).
    out["linea_ok"] = (None if row.get("pts_line") is None
                       else bool(real["pts"] > float(row["pts_line"])))
    if row.get("pts_min") is None or row.get("pts_max") is None:
        # Sin rango publicado (ventana corta en modo R1): solo se evalúa el centro.
        out["pts_en_rango"] = None
        out["ancho_rango"] = None
    else:
        out["pts_en_rango"] = bool(row["pts_min"] <= real["pts"] <= row["pts_max"])
        out["ancho_rango"] = float(row["pts_max"] - row["pts_min"])
    for st in STATS:
        med = row.get(f"{st}_median")
        out[f"err_{st}"] = None if med is None else abs(real[st] - float(med))
    return out


MONITOR_N = 100
MONITOR_UMBRAL = 0.72
REGIMEN_DIAS = 21
# Monitor de la línea 50/50 (D-PROD-2): últimos 100 fuera de [40%, 60%] durante
# 14 evaluaciones diarias seguidas = reversión declarada a la mediana.
LINEA_BANDA = (0.40, 0.60)
LINEA_DIAS_SEGUIDOS = 14
# Enmienda de D-PROD-3 (sellada 2026-11-02T23:29:05Z): los monitores ya
# pre-registrados se evalúan sobre rank <= 2; cada pieza adoptada para los ranks
# 3..k (D-EXP-13: línea hasta el 3, R1 hasta el 5) gana un monitor PROPIO sobre
# esos ranks agrupados, con los mismos umbrales, que solo revierte esos ranks.
RANKS_TOP2 = (1, 2)
RANKS_R1_NUEVOS = (3, 4, 5)
RANKS_LINEA_NUEVOS = (3,)


def _rank(e: dict[str, Any]) -> int:
    """Rank de una fila; None (log anterior a D-PRE-9) es rank 1."""
    return int(e.get("rank") or 1)


def monitor_r1(evals: list[dict[str, Any]], inicio_temporada: date,
               ranks: tuple[int, ...] = RANKS_TOP2) -> dict[str, Any]:
    """MONITOR VIVO de R1 (adjudicación de D-EXP-7, 2026-10-25). Función PURA.

    Filas con rango R1 publicado: fuera del régimen de 21 días y con ventana
    completa de 10 (con menos, el rango publicado es [mín, máx]). Sobre las
    ÚLTIMAS 100 evaluadas: cobertura < 72% => ALERTA, y la regla adjudicada es
    revertir el texto a "rango de sus últimos 10" sin número, con deploy
    declarado. Con menos de 100 filas no hay veredicto. `ranks`: la población
    del monitor (enmienda de D-PROD-3). Desde R1_RANGE_END_DATE el rango
    publicado ya no es R1: esas filas no entran y el monitor queda cerrado.
    """
    from nba_predictor.config import R1_RANGE_END_DATE

    r1 = [e for e in evals if e["veredicto"] == "evaluado"
          and _rank(e) in ranks
          and (date.fromisoformat(e["game_date"]) - inicio_temporada).days >= REGIMEN_DIAS
          and date.fromisoformat(e["game_date"]) < R1_RANGE_END_DATE
          and e.get("games_in_window") == 10]
    r1.sort(key=lambda e: (e["game_date"], e["game_id"]))
    ult = r1[-MONITOR_N:]
    res: dict[str, Any] = {"filas_r1": len(r1), "ventana": len(ult)}
    if len(ult) < MONITOR_N:
        res["veredicto"] = "insuficiente"
        return res
    cob = sum(e["pts_en_rango"] for e in ult) / len(ult)
    res["cobertura_ultimos_100"] = round(cob, 4)
    res["veredicto"] = "ALERTA" if cob < MONITOR_UMBRAL else "ok"
    return res


MONITOR_M_N = 300


def monitor_rango_m(evals: list[dict[str, Any]],
                    ranks: tuple[int, ...] = RANKS_TOP2) -> dict[str, Any]:
    """MONITOR VIVO del rango M (D-EXP-15). Función PURA.

    Últimos 300 rangos M evaluados: cobertura < 72% = REVERSIÓN declarada a
    [mín, máx]. Ventana de 300 y no de 100: con 100, mirada a diario, un rango bien
    calibrado daba falsa alarma en el 85% de las temporadas (2.4% con 300).
    """
    from nba_predictor.config import RANGE_M_START_DATE

    m = sorted((e for e in evals if e["veredicto"] == "evaluado" and _rank(e) in ranks
                and date.fromisoformat(e["game_date"]) >= RANGE_M_START_DATE
                and e.get("pts_en_rango") is not None),
               key=lambda e: (e["game_date"], e["game_id"]))
    ult = m[-MONITOR_M_N:]
    if len(ult) < MONITOR_M_N:
        return {"filas_m": len(m), "veredicto": "insuficiente",
                "ventana": f"ventana incompleta, {len(ult)}/{MONITOR_M_N}"}
    cob = sum(e["pts_en_rango"] for e in ult) / MONITOR_M_N
    return {"filas_m": len(m), "cobertura_ultimos_300": round(cob, 4),
            "veredicto": "REVERSIÓN" if cob < MONITOR_UMBRAL else "ok"}


def monitor_linea(evals: list[dict[str, Any]],
                  ranks: tuple[int, ...] = RANKS_TOP2) -> dict[str, Any]:
    """MONITOR VIVO de la línea 50/50 (D-PROD-2). Función PURA.

    Filas evaluadas con línea publicada, de los `ranks` dados. Para cada día con
    evaluaciones se calcula el acierto de las ÚLTIMAS 100 hasta ese día; un día
    fuera de [40%, 60%] es "fuera". 14 días fuera SEGUIDOS (hasta el último) =
    REVERSIÓN declarada a la mediana; el último fuera sin llegar a 14 = ALERTA.
    Con menos de 100 filas no hay veredicto y se reporta "ventana incompleta,
    N/100" hasta que se llene.

    "Evaluación" (definición confirmada por Antonio el 2026-11-03): un día con
    partidos en que la ventana de las últimas 100 está completa. Un día sin
    partidos no es evaluación ni rompe la racha: la serie solo tiene días con
    filas, así que un día vacío no entra en ella.
    """
    filas = sorted((e for e in evals if e["veredicto"] == "evaluado"
                    and _rank(e) in ranks and e.get("linea_ok") is not None),
                   key=lambda e: (e["game_date"], e["game_id"]))
    res: dict[str, Any] = {"filas_linea": len(filas)}
    dias = sorted({e["game_date"] for e in filas})
    serie = []
    for d in dias:
        ult = [e for e in filas if e["game_date"] <= d][-MONITOR_N:]
        if len(ult) == MONITOR_N:
            ac = sum(e["linea_ok"] for e in ult) / MONITOR_N
            serie.append((d, ac, not (LINEA_BANDA[0] <= ac <= LINEA_BANDA[1])))
    if not serie:
        res["veredicto"] = "insuficiente"
        res["ventana"] = f"ventana incompleta, {len(filas)}/{MONITOR_N}"
        return res
    seguidos = 0
    for _, _, fuera in reversed(serie):
        if not fuera:
            break
        seguidos += 1
    res["acierto_ultimos_100"] = round(serie[-1][1], 4)
    res["dias_fuera_seguidos"] = seguidos
    res["veredicto"] = ("REVERSIÓN" if seguidos >= LINEA_DIAS_SEGUIDOS
                        else "ALERTA" if seguidos else "ok")
    return res


def monitores(evals: list[dict[str, Any]], inicio_temporada: date) -> dict[str, Any]:
    """Los monitores vivos por población (enmienda de D-PROD-3 + rango M)."""
    return {
        "rango_m_rank_1_2": monitor_rango_m(evals),
        "r1_rank_1_2": monitor_r1(evals, inicio_temporada, RANKS_TOP2),
        "r1_ranks_3_5": monitor_r1(evals, inicio_temporada, RANKS_R1_NUEVOS),
        "linea_rank_1_2": monitor_linea(evals, RANKS_TOP2),
        "linea_rank_3": monitor_linea(evals, RANKS_LINEA_NUEVOS),
    }


def summarize(evals: list[dict[str, Any]]) -> dict[str, Any]:
    """Agregados sobre los veredictos. Función PURA."""
    ev = [e for e in evals if e["veredicto"] == "evaluado"]
    res: dict[str, Any] = {
        "destacados": len(evals),
        "evaluados": len(ev),
        "no_jugo": sum(e["veredicto"] == "no_jugo" for e in evals),
        "equipo_distinto": sum(e["veredicto"] == "equipo_distinto" for e in evals),
    }
    con_rango = [e for e in ev if e["pts_en_rango"] is not None]
    res["sin_rango"] = len(ev) - len(con_rango)
    if con_rango:
        dentro = sum(e["pts_en_rango"] for e in con_rango)
        res["pts_en_rango"] = dentro
        res["cobertura_pts"] = round(dentro / len(con_rango), 4)
        res["ancho_medio_pts"] = round(
            sum(e["ancho_rango"] for e in con_rango) / len(con_rango), 2)
    if ev:
        for st in STATS:
            errs = [e[f"err_{st}"] for e in ev if e[f"err_{st}"] is not None]
            res[f"mae_mediana_{st}"] = round(sum(errs) / len(errs), 3) if errs else None
    return res


def render(evals: list[dict[str, Any]]) -> str:
    """Tabla por día + total, legible por humanos (nombres, no ids)."""
    lines = ["día         dest  eval  noj  eq≠  pts∈rango  cobertura  MAEpts MAEreb MAEast"]
    dias = sorted({e["game_date"] for e in evals})
    for d in dias + ["TOTAL"]:
        sub = evals if d == "TOTAL" else [e for e in evals if e["game_date"] == d]
        s = summarize(sub)
        if s.get("cobertura_pts") is not None:
            lines.append(
                f"{d:<11} {s['destacados']:>4}  {s['evaluados']:>4}  {s['no_jugo']:>3}  "
                f"{s['equipo_distinto']:>3}  {s['pts_en_rango']:>9}  {s['cobertura_pts']:>9.1%}  "
                f"{s['mae_mediana_pts']:>6} {s['mae_mediana_reb']:>6} {s['mae_mediana_ast']:>6}"
            )
        else:
            lines.append(f"{d:<11} {s['destacados']:>4}     0  (sin resultados aún)")
    otros = [e for e in evals if e["veredicto"] != "evaluado"]
    if otros:
        lines.append("")
        lines.append("no evaluables:")
        for e in otros:
            extra = f" -> jugó con {e['real_team']}" if e["veredicto"] == "equipo_distinto" else ""
            lines.append(f"  {e['game_date']}  {e['team']:<4} {e['player']:<28} "
                         f"{e['veredicto']}{extra}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", default="2026-10-21")
    ap.add_argument("--hasta", default=None, help="por defecto, ayer")
    args = ap.parse_args()

    from datetime import timedelta

    from google.cloud import bigquery

    from nba_predictor.config import settings
    from nba_predictor.storage.cloud import CloudDataStore

    desde = date.fromisoformat(args.desde)
    hasta = date.fromisoformat(args.hasta) if args.hasta else date.today() - timedelta(days=1)
    # Lectura con CloudDataStore EXPLÍCITO (convención): solo se usa su cliente.
    store = CloudDataStore(settings.gcp_project_id, settings.bq_dataset, settings.gcs_bucket)
    sql = _SQL.format(t=f"{settings.gcp_project_id}.{settings.bq_dataset}")
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("desde", "DATE", desde),
        bigquery.ScalarQueryParameter("hasta", "DATE", hasta),
    ])
    filas = [dict(r.items()) for r in store._bq.query(sql, job_config=cfg).result()]
    evals = [classify_row(f) for f in filas]
    q_ini = (f"SELECT MIN(game_date) AS d FROM `{settings.gcp_project_id}.{settings.bq_dataset}"
             f".games` WHERE season = '{desde.year}-{(desde.year + 1) % 100:02d}' "
             f"AND STARTS_WITH(game_id, '002')")
    inicio = next(iter(store._bq.query(q_ini).result())).d or desde
    monitor = monitores(evals, inicio)

    sys.stdout.reconfigure(encoding="utf-8")
    print(render(evals))
    print()
    print(f"MONITORES (inicio de temporada {inicio}; régimen {REGIMEN_DIAS} días):")
    for k, v in monitor.items():
        print(f"  {k}: {v}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{desde}_{hasta}.json"
    out.write_text(json.dumps({"desde": str(desde), "hasta": str(hasta),
                               "resumen": summarize(evals), "monitores": monitor,
                               "detalle": evals},
                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n[detalle en {out}]")


if __name__ == "__main__":
    main()
