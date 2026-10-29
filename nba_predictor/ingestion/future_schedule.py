"""
Calendário de partidos futuros — Fase 5a (Decisión 1 CERRADA).

Consulta el calendario de la temporada corriente vía CDNClient (dual-URL CDN/S3)
y devuelve partidos NO jugados aún (gameStatus != 3). NUNCA escribe en la tabla
games: esa tabla es la capa STRUCTURED de partidos JUGADOS y mezclar programados
contaminaría su semántica y rompería sanity checks.

Migración de nba_api → CDN (Decisión 9 de Fase 5b):
    stats.nba.com está bloqueado desde IPs de datacenter (Akamai WAF). El pipeline
    de predicción en vivo usaba ScheduleLeagueV2 → bloqueado en Cloud Run.
    CDNClient provee el mismo schedule vía cdn.nba.com / S3 (dual-URL con fallback).

Restricción de offseason:
    La NBA está en offseason hasta octubre 2026. Durante ese período este módulo
    devuelve lista vacía — no hay nada que predecir aún. El pipeline en vivo se
    valida contra partidos históricos (tests/test_live_equivalence).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime

_log = logging.getLogger(__name__)

# gameStatus códigos del CDN:
#   1 = programado (no empezado)
#   2 = en curso
#   3 = finalizado
_STATUS_FINISHED = 3


@dataclass(frozen=True)
class ScheduledGame:
    """Partido programado; devuelto en memoria, nunca persistido en games."""

    game_id: str
    game_date: date
    home_team_id: int
    away_team_id: int
    home_tricode: str
    away_tricode: str
    season: str
    tip_off_et: datetime | None = None  # tip-off en ET; None si el schedule no lo provee
    # Tip-off REAL en UTC (aware), de gameDateTimeUTC. Es el instante que decide
    # si un partido ya empezó al publicar (D-PRE-2). gameDateTimeEst NO sirve
    # para eso: su Z es decorativo y la hora es ET (capa 4). None si el
    # schedule no lo trae o si la hora está por definir (tip_off_tbd).
    tip_off_utc: datetime | None = None
    # Hora "TBD" (NBA Cup antes de definirse): el payload trae gameStatusText
    # "TBD" y una hora de relleno 00:00 ET = 05:00Z. Leída como real, esa hora
    # haría parecer "ya empezado" un partido de esa noche.
    tip_off_tbd: bool = False


def fetch_future_schedule(
    season: str,
    from_date: date | None = None,
    *,
    cdn_client=None,
    include_finished: bool = False,
) -> list[ScheduledGame]:
    """
    Devuelve los partidos programados (no finalizados) de una temporada.

    include_finished=True incluye también los finalizados (gameStatus 3): es el
    CALENDARIO de temporada regular, no la lista de lo que falta por jugar. Lo
    usa el marcador semanal (D-PROD-2) para saber qué días de la semana tenían
    partidos programados, jugados o no, sin depender de lo ya ingestado.

    Consulta el schedule CDN (dual-URL con fallback S3). No persiste nada —
    trabaja totalmente en memoria (Decisión 1).

    Parameters
    ----------
    season      : formato '2026-27' (la temporada que arranca en 2026).
    from_date   : si se indica, filtra a game_date >= from_date. Por defecto
                  hoy, lo que equivale a "partidos futuros desde ahora".
    cdn_client  : instancia de CDNClient para tests (inyección de dependencia).
                  None → construye un CDNClient con las URLs base por defecto.

    Returns
    -------
    Lista de ScheduledGame con gameStatus != 3 (no finalizados), ordenada por
    game_date. Lista vacía durante el offseason o si no hay partidos futuros.

    Raises
    ------
    RuntimeError si la llamada al CDN falla después de los reintentos en ambas
    bases URL (fallo ruidoso — nunca silencioso).
    """
    from nba_predictor.ingestion.cdn_client import CDNClient

    cutoff = from_date or date.today()
    client = cdn_client or CDNClient()

    _log.info("Consultando schedule CDN para temporada %s...", season)
    _, raw = client.fetch_season_schedule(season)

    league = raw.get("leagueSchedule", {})
    # Patrón e-0: el payload CDN es la fuente canónica de la temporada activa.
    # Si leagueSchedule.seasonYear difiere del parámetro (e.g. en pre-temporada el
    # CDN ya publica la siguiente), el CDN gana — igual que _season_from_raw_schedule
    # en ingest_logic.py.
    cdn_season: str = league.get("seasonYear") or season
    if cdn_season != season:
        _log.warning(
            "Temporada CDN '%s' difiere del parámetro '%s' — usando CDN (fuente canónica).",
            cdn_season, season,
        )

    games: list[ScheduledGame] = []

    for game_date_block in league.get("gameDates", []):
        for g in game_date_block.get("games", []):
            # Gramática del gameId: 001=preseason, 002=regular season, 006=other.
            # El payload CDN NO expone campo gameType — el prefijo es la única señal.
            # Los 14 429 partidos históricos y el scheduleLeagueV2 real confirman la gramática.
            if not str(g.get("gameId", "")).startswith("002"):
                continue
            # Excluir partidos finalizados; 1=programado y 2=en curso se incluyen.
            if g.get("gameStatus") == _STATUS_FINISHED and not include_finished:
                continue

            raw_date = g.get("gameDateEst", "")
            if not raw_date:
                continue
            try:
                game_date = datetime.fromisoformat(str(raw_date).rstrip("Z")).date()
            except (ValueError, TypeError):
                continue

            if game_date < cutoff:
                continue

            tip_off_et: datetime | None = None
            raw_dt = g.get("gameDateTimeEst", "")
            if raw_dt:
                try:
                    tip_off_et = datetime.fromisoformat(str(raw_dt).rstrip("Z"))
                except (ValueError, TypeError):
                    pass

            # D-PRE-2: hora TBD = señal explícita del payload ("TBD") o la hora
            # de relleno 00:00 ET (ningún partido NBA empieza a medianoche ET).
            tip_off_tbd = str(g.get("gameStatusText", "")).strip().upper() == "TBD" or (
                tip_off_et is not None and (tip_off_et.hour, tip_off_et.minute) == (0, 0)
            )
            tip_off_utc: datetime | None = None
            raw_utc = g.get("gameDateTimeUTC", "")
            if raw_utc and not tip_off_tbd:
                try:
                    # Aquí el Z SÍ es UTC (difiere 4-5 h de gameDateTimeEst).
                    tip_off_utc = datetime.fromisoformat(str(raw_utc).replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass
                if tip_off_utc is not None and tip_off_utc.tzinfo is None:
                    tip_off_utc = None

            ht = g.get("homeTeam", {})
            at = g.get("awayTeam", {})

            try:
                games.append(
                    ScheduledGame(
                        game_id=str(g["gameId"]),
                        game_date=game_date,
                        home_team_id=int(ht["teamId"]),
                        away_team_id=int(at["teamId"]),
                        home_tricode=str(ht.get("teamTricode", "")),
                        away_tricode=str(at.get("teamTricode", "")),
                        season=cdn_season,  # CDN es autoritativo (patrón e-0)
                        tip_off_et=tip_off_et,
                        tip_off_utc=tip_off_utc,
                        tip_off_tbd=tip_off_tbd,
                    )
                )
            except (KeyError, ValueError, TypeError) as exc:
                _log.warning(
                    "Partido ignorado por datos incompletos: %s — %r",
                    g.get("gameId"), exc,
                )
                continue

    games.sort(key=lambda g: g.game_date)
    _log.info("  %d partidos futuros encontrados desde %s.", len(games), cutoff)
    return games


def fetch_todays_schedule(season: str, *, cdn_client=None) -> list[ScheduledGame]:
    """Atajo: partidos programados para HOY en la temporada dada."""
    return fetch_future_schedule(season, from_date=date.today(), cdn_client=cdn_client)
