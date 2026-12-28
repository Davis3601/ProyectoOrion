"""
Actualización de las 15:20 CDMX (D-PUB-2, sellado 2026-12-28T23:29:19Z).

A las 13:00 hay equipos que aún no han entregado su reporte de lesiones; a las
15:15 ya no queda ninguno (46 pendientes contra 0 en 53 días medidos). Este
módulo compara lo publicado a las 13:00 con el reporte vigente y construye UN
mensaje con los partidos sin empezar que cambiaron. Sin cambios, cadena vacía.

Entra un partido si cumple al menos una:
  (a) un equipo estaba pendiente a las 13:00 (cierra el "sin confirmar");
  (b) sus bajas cambian y la probabilidad se mueve >= UPDATE_MIN_DELTA;
  (c) un destacado publicado pasó a Out.

RESCATE: si ese día no hay ninguna fila en predictions_log, se devuelve el
mensaje completo de las 13:00 marcado como publicación tardía. Si el log no se
puede LEER la excepción sube (500): confundir "no pude leer" con "no se publicó"
duplicaría la publicación.

No promete acertar más: con ~690 partidos esa mejora no es detectable. Es
información completa. La servida de record sigue siendo la de las 13:00.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from nba_predictor.api import daily_predictions as dp

if TYPE_CHECKING:
    from nba_predictor.storage.base import DataStore

_log = logging.getLogger(__name__)

_CDMX = ZoneInfo("America/Mexico_City")
_UTC = ZoneInfo("UTC")

# Regla "de record" (D-PRE-1 addendum): la más cercana a las 13:00 en la ventana;
# si no hay ninguna, la más temprana del día.
_RECORD_TARGET = time(13, 0)
_RECORD_WINDOW = (time(12, 50), time(13, 30))

_LATE_LINE = "Publicación tardía: hoy no salió a su hora."
_NO_LISTS_LINE = "(bajas no listadas hoy por longitud)"


@dataclass
class GameUpdate:
    """Un partido que entra en la actualización, con lo que cambió."""

    game_id: str
    home_tricode: str
    away_tricode: str
    tip_off_cdmx: str | None
    p_before: float
    p_after: float
    pending_before: list[str] = field(default_factory=list)      # tricodes
    new_out: dict[str, list[str]] = field(default_factory=dict)  # tricode -> nombres
    back: dict[str, list[str]] = field(default_factory=dict)     # dejan de ser baja
    unmatched_out: dict[str, list[str]] = field(default_factory=dict)
    highlights_out: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)             # pendiente|bajas|destacado


@dataclass
class UpdateResult:
    """Resultado de la actualización. `rescue` = no había publicación previa."""

    target_date: str
    rescue: bool = False
    record_time_cdmx: str | None = None
    games: list[GameUpdate] = field(default_factory=list)
    evaluated: int = 0                 # partidos sin empezar comparados
    skipped: int = 0                   # empezados, TBD o sin fila de record
    still_pending: list[str] = field(default_factory=list)  # monitor: esperado, vacío
    feed_down: bool = False
    feed_down_reason: str | None = None
    pending_known: bool = True         # False: no se pudo releer el corte de las 13:00
    # Lo que hay que registrar en el log: solo lo publicado. No va en `data`.
    published: "dp.DailyResult | None" = None


# ---------------------------------------------------------------------------
# Piezas puras
# ---------------------------------------------------------------------------


def _as_cdmx(value: Any) -> datetime:
    """predicted_at_utc (datetime de BigQuery o texto ISO de SQLite) en hora CDMX."""
    ts = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=_UTC)
    return ts.astimezone(_CDMX)


def select_record_rows(
    rows: Iterable[dict], target_date: date, key: tuple[str, ...] = ("game_id",)
) -> dict[Any, dict]:
    """Fila de record por clave. Las filas servidas otro día (dry-runs) no cuentan."""
    def orden(ts: datetime) -> tuple:
        en_ventana = _RECORD_WINDOW[0] <= ts.time() <= _RECORD_WINDOW[1]
        objetivo = datetime.combine(ts.date(), _RECORD_TARGET, tzinfo=_CDMX)
        return (0, abs(ts - objetivo), ts) if en_ventana else (1, ts - ts, ts)

    out: dict[Any, tuple[tuple, dict]] = {}
    for r in rows:
        ts = _as_cdmx(r["predicted_at_utc"])
        if ts.date() != target_date:
            continue
        k = r[key[0]] if len(key) == 1 else tuple(r[c] for c in key)
        o = orden(ts)
        if k not in out or o < out[k][0]:
            out[k] = (o, r)
    return {k: r for k, (_, r) in out.items()}


def _applied(row: dict) -> tuple[set[int], set[int]]:
    """player_ids Out aplicados en la fila de record: (local, visitante)."""
    raw = row.get("absences_applied") or "{}"
    d = json.loads(raw) if isinstance(raw, str) else raw
    return {int(x) for x in d.get("home", [])}, {int(x) for x in d.get("away", [])}


def compare_game(
    gp: "dp.GamePrediction",
    row: dict,
    *,
    pending: set[str],
    highlight_ids: set[int],
    player_map: dict[int, str],
    min_delta: float,
) -> GameUpdate | None:
    """Regla sellada de D-PUB-2 para UN partido. None = no entra."""
    before_h, before_a = _applied(row)
    now_h, now_a = set(gp.home_absence_ids), set(gp.away_absence_ids)
    p0, p1 = float(row["p_home_win"]), float(gp.probability_home)
    nombre = lambda i: player_map.get(i, f"#{i}")  # noqa: E731

    lados = ((gp.home_tricode, before_h, gp.home_absence_ids, now_h, gp.home_unmatched_out),
             (gp.away_tricode, before_a, gp.away_absence_ids, now_a, gp.away_unmatched_out))
    new_out = {t: [nombre(i) for i in ids if i not in b] for t, b, ids, _, _ in lados}
    back = {t: [nombre(i) for i in sorted(b - n)] for t, b, _, n, _ in lados}

    reasons = []
    pend = [t for t in (gp.home_tricode, gp.away_tricode) if t in pending]
    if pend:
        reasons.append("pendiente")
    # Ambas probabilidades llevan 4 decimales; round() evita que 0.02 exacto
    # quede fuera por coma flotante.
    if (before_h != now_h or before_a != now_a) and round(abs(p1 - p0), 4) >= min_delta:
        reasons.append("bajas")
    out_dest = sorted(highlight_ids & (now_h | now_a))
    if out_dest:
        reasons.append("destacado")
    if not reasons:
        return None
    return GameUpdate(
        game_id=gp.game_id or "", home_tricode=gp.home_tricode, away_tricode=gp.away_tricode,
        tip_off_cdmx=gp.tip_off_cdmx, p_before=p0, p_after=p1, pending_before=pend,
        new_out={t: v for t, v in new_out.items() if v},
        back={t: v for t, v in back.items() if v},
        unmatched_out={t: list(u) for t, _, _, _, u in lados if u},
        highlights_out=[nombre(i) for i in out_dest], reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Mensaje
# ---------------------------------------------------------------------------


def _game_block(g: GameUpdate, hora: str, with_lists: bool) -> list[str]:
    cab = f"{g.away_tricode} @ {g.home_tricode}"
    if g.tip_off_cdmx:
        cab += f" · {g.tip_off_cdmx}"
    antes, ahora = round(g.p_before * 100), round(g.p_after * 100)
    lines = [cab, f"{g.home_tricode} {ahora}% — {g.away_tricode} {100 - ahora}% "
                  f"(a las {hora}: {g.home_tricode} {antes}%)"]
    if with_lists:
        for tri in (g.home_tricode, g.away_tricode):
            if g.new_out.get(tri):
                lines.append(f"Bajas nuevas {tri}: {', '.join(g.new_out[tri])}")
            elif tri in g.pending_before and not g.unmatched_out.get(tri):
                lines.append(f"Reporte {tri} recibido: sin bajas nuevas")
            if g.back.get(tri):
                lines.append(f"Ya no son baja {tri}: {', '.join(g.back[tri])}")
            if g.unmatched_out.get(tri):
                lines.append(dp._UNMATCHED_OUT_MSG.format(
                    tri=tri, names=", ".join(g.unmatched_out[tri])))
    if g.highlights_out:
        lines.append(f"Destacado que ya no juega: {', '.join(g.highlights_out)}")
    return lines


def format_update_message(result: UpdateResult) -> str:
    """Texto final de la actualización. "" = no se envía nada."""
    if result.rescue:
        if result.published is None or not result.published.games:
            return ""
        cab, _, resto = dp.format_daily_message(result.published).partition("\n")
        return f"{cab}\n{_LATE_LINE}\n{resto}"
    if not result.games:
        return ""
    d = date.fromisoformat(result.target_date)
    hora = result.record_time_cdmx or "13:00"

    def render(with_lists: bool) -> str:
        lines = [f"🔄 Actualización de bajas · {d.day} {dp._MESES_ES[d.month]} {d.year}"]
        if not with_lists:
            lines.append(_NO_LISTS_LINE)
        for g in result.games:
            lines += ["", *_game_block(g, hora, with_lists)]
        return "\n".join([*lines, "", dp._DISCLAIMER])

    msg = render(True)
    return msg if len(msg) <= dp.PLAYERS_MESSAGE_BUDGET else render(False)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def _pending_tricodes(
    store: "DataStore", target_date: date, record_at: datetime, games: list,
    player_map: dict[int, str], max_requests: int,
) -> set[str] | None:
    """Equipos sin reporte en el corte que vio la servida de record, o None.

    predictions_log no guarda el NYS y su esquema no se toca: se vuelve a leer el
    MISMO corte, buscándolo desde la hora de aquella servida. Best-effort: si
    falla, quedan las condiciones (b) y (c).
    """
    from nba_predictor.ingestion.injury_report import INJURY_REPORT_TZ

    try:
        _, nys, _, _ = dp._fetch_absences(
            target_date=target_date, store=store,
            norm_team_map=dp._build_norm_team_map(store.load_teams()),
            player_map=player_map, max_requests=max_requests, save_raw=False,
            now_et=record_at.astimezone(INJURY_REPORT_TZ),
        )
    except Exception as exc:
        _log.warning("Actualización: no se pudo releer el corte de la servida de record: %s", exc)
        return None
    return {t for sg in games
            for t, tid in ((sg.home_tricode, sg.home_team_id), (sg.away_tricode, sg.away_team_id))
            if tid in nys}


def _published_highlights(store: "DataStore", target_date: date) -> dict[str, set[int]]:
    """game_id -> player_ids de los destacados de la servida de record. Best-effort."""
    try:
        rec = select_record_rows(store.load_player_predictions_log(target_date, target_date),
                                 target_date, key=("game_id", "player_id"))
    except Exception as exc:
        _log.warning("Actualización: destacados publicados no disponibles: %s", exc)
        return {}
    out: dict[str, set[int]] = {}
    for gid, pid in rec:
        out.setdefault(gid, set()).add(int(pid))
    return out


def build_daily_update(
    target_date: date,
    store: "DataStore",
    *,
    season: str,
    version_name: str,
    player_map: dict[int, str],
    now_utc: datetime,
    scheduled_games: list | None = None,
    force_feed_down: bool = False,
    max_injury_requests: int = 20,
) -> UpdateResult:
    """Compara la servida de record con el reporte vigente. El reloj entra por now_utc.

    Levanta si predictions_log no se puede leer o si falla el calendario o el
    modelo: el endpoint responde 500 y no se publica nada.
    """
    from nba_predictor.config import UPDATE_MIN_DELTA
    from nba_predictor.ingestion.injury_report import INJURY_REPORT_TZ

    now_cdmx, now_et = now_utc.astimezone(_CDMX), now_utc.astimezone(INJURY_REPORT_TZ)
    record = select_record_rows(store.load_predictions_log(target_date), target_date)
    comun = dict(season=season, version_name=version_name, player_map=player_map,
                 max_injury_requests=max_injury_requests, now_et=now_et, now_cdmx=now_cdmx,
                 force_feed_down=force_feed_down)
    out = UpdateResult(target_date=target_date.isoformat())

    if not record:
        completo = dp.build_daily_predictions(
            target_date, store, scheduled_games=scheduled_games, **comun)
        out.published = completo
        out.rescue = bool(completo.games)
        if out.rescue:
            _log.error("RESCATE: sin filas de %s en predictions_log; se publica completo.",
                       target_date)
        return out

    record_at = min(_as_cdmx(r["predicted_at_utc"]) for r in record.values())
    en_ventana = _RECORD_WINDOW[0] <= record_at.time() <= _RECORD_WINDOW[1]
    out.record_time_cdmx = "13:00" if en_ventana else f"{record_at.hour}:{record_at:%M}"

    games = dp._resolve_schedule(target_date, season, scheduled_games)
    # `is False` y no truthiness: hora TBD o desconocida (None) no entra.
    vivos = [sg for sg in games
             if dp.started_at_publish(sg, now_cdmx) is False and sg.game_id in record]
    out.evaluated, out.skipped = len(vivos), len(games) - len(vivos)
    if not vivos:
        return out

    nuevo = dp.build_daily_predictions(
        target_date, store, scheduled_games=vivos, with_highlights=False, **comun)
    if nuevo.feed_down:
        out.feed_down, out.feed_down_reason = True, nuevo.feed_down_reason
        return out

    pendientes = _pending_tricodes(store, target_date, record_at, vivos, player_map,
                                   max_injury_requests)
    out.pending_known = pendientes is not None
    destacados = _published_highlights(store, target_date)

    publicados = []
    for gp in sorted(nuevo.games, key=dp._tip_sort_key):
        if gp.nys_tricodes:            # sigue sin confirmar: aún no hay nada que cerrar
            out.still_pending += gp.nys_tricodes
            continue
        g = compare_game(gp, record[gp.game_id], pending=pendientes or set(),
                         highlight_ids=destacados.get(gp.game_id, set()),
                         player_map=player_map, min_delta=UPDATE_MIN_DELTA)
        if g is not None:
            out.games.append(g)
            publicados.append(gp)
    out.published = replace(nuevo, games=publicados)
    return out
