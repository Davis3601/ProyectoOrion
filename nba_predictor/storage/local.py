"""Local implementation of DataStore: SQLite + filesystem."""
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .base import ROSTER_SIGNAL_COLUMNS, DataStore

# D-PROD-2: columnas añadidas a player_predictions_log (espejo del ALTER de
# BigQuery). NULL en las filas anteriores y cuando la pieza no se publicó.
_DPROD2_LOG_COLUMNS: tuple[tuple[str, str], ...] = (
    ("pts_line", "REAL"),
    ("split_mate_id", "INTEGER"),
    ("split_mate_name", "TEXT"),
    ("split_n_with", "INTEGER"),
    ("split_pts_with", "REAL"),
    ("split_n_without", "INTEGER"),
    ("split_pts_without", "REAL"),
)


def _serialize_log_row(row: dict) -> dict:
    """Adapta una fila de predictions_log al almacenamiento SQLite.

    predicted_at_utc viaja como datetime tz-aware entre capas (la frontera de
    tipos la resuelve cada adapter: BigQuery lo quiere TIMESTAMP nativo,
    SQLite no tiene tipo fecha y guarda texto ISO 8601).
    """
    out = dict(row)
    value = out.get("predicted_at_utc")
    if isinstance(value, datetime):
        out["predicted_at_utc"] = value.isoformat()
    return out


class LocalDataStore(DataStore):
    
    def __init__(self, db_path: Path, raw_dir: Path, processed_dir: Path | None = None):
        self.db_path = db_path
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir or db_path.parent / "processed"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()
    
    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS teams (
                    team_id      INTEGER PRIMARY KEY,
                    abbreviation TEXT NOT NULL,
                    name         TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS games (
                    game_id TEXT PRIMARY KEY,
                    season TEXT NOT NULL,
                    season_type TEXT NOT NULL,
                    game_date DATE NOT NULL,
                    home_team_id INTEGER NOT NULL,
                    away_team_id INTEGER NOT NULL,
                    home_pts INTEGER,
                    away_pts INTEGER,
                    home_won INTEGER,
                    neutral_site INTEGER DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_games_season ON games(season);
                CREATE INDEX IF NOT EXISTS idx_games_date ON games(game_date);

                CREATE TABLE IF NOT EXISTS team_game_stats (
                    game_id     TEXT    NOT NULL,
                    team_id     INTEGER NOT NULL,
                    is_home     INTEGER NOT NULL,
                    fgm         INTEGER,
                    fga         INTEGER,
                    fg3m        INTEGER,
                    fg3a        INTEGER,
                    ftm         INTEGER,
                    fta         INTEGER,
                    oreb        INTEGER,
                    dreb        INTEGER,
                    ast         INTEGER,
                    stl         INTEGER,
                    blk         INTEGER,
                    tov         INTEGER,
                    pf          INTEGER,
                    plus_minus  REAL,
                    PRIMARY KEY (game_id, team_id),
                    FOREIGN KEY (game_id) REFERENCES games(game_id)
                );
                CREATE INDEX IF NOT EXISTS idx_tgs_team ON team_game_stats(team_id);
                CREATE INDEX IF NOT EXISTS idx_tgs_game ON team_game_stats(game_id);

                CREATE TABLE IF NOT EXISTS player_game_stats (
                    game_id     TEXT    NOT NULL,
                    player_id   INTEGER NOT NULL,
                    team_id     INTEGER NOT NULL,
                    is_home     INTEGER NOT NULL,
                    minutes     REAL,
                    started     INTEGER NOT NULL DEFAULT 0,
                    fgm         INTEGER,
                    fga         INTEGER,
                    fg3m        INTEGER,
                    fg3a        INTEGER,
                    ftm         INTEGER,
                    fta         INTEGER,
                    oreb        INTEGER,
                    dreb        INTEGER,
                    ast         INTEGER,
                    stl         INTEGER,
                    blk         INTEGER,
                    tov         INTEGER,
                    pf          INTEGER,
                    plus_minus  REAL,
                    PRIMARY KEY (game_id, player_id),
                    FOREIGN KEY (game_id) REFERENCES games(game_id)
                );
                CREATE INDEX IF NOT EXISTS idx_pgs_player ON player_game_stats(player_id);
                CREATE INDEX IF NOT EXISTS idx_pgs_team   ON player_game_stats(team_id);
                CREATE INDEX IF NOT EXISTS idx_pgs_game   ON player_game_stats(game_id);

                -- predictions_log (13e-2.4): EVIDENCIA append-only.
                -- SIN PRIMARY KEY a propósito: cada servida se registra sin
                -- deduplicar; predicted_at_utc las distingue. Nada de UPSERT.
                CREATE TABLE IF NOT EXISTS predictions_log (
                    game_id          TEXT NOT NULL,
                    game_date        TEXT NOT NULL,
                    home_team        TEXT NOT NULL,
                    away_team        TEXT NOT NULL,
                    p_home_win       REAL NOT NULL,
                    model_version    TEXT,
                    predicted_at_utc TEXT NOT NULL,
                    served_by        TEXT NOT NULL,
                    absences_applied TEXT
                );

                CREATE TABLE IF NOT EXISTS player_predictions_log (
                    game_id          TEXT,
                    game_date        DATE,
                    player_id        INTEGER,
                    player_name      TEXT,
                    team_tricode     TEXT,
                    status_flag      TEXT,
                    pts_median       REAL,
                    pts_min          REAL,
                    pts_max          REAL,
                    reb_median       REAL,
                    ast_median       REAL,
                    fg3m_median      REAL,
                    games_in_window  INTEGER,
                    model_version    TEXT,
                    predicted_at_utc TEXT,
                    served_by        TEXT,
                    rank             INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_plog_date ON predictions_log(game_date);

                -- roster_signals (D-PRE-8): "visto con este equipo", sin números.
                -- Tabla aparte: nada de la pretemporada toca games ni *_game_stats.
                CREATE TABLE IF NOT EXISTS roster_signals (
                    player_id   INTEGER NOT NULL,
                    team_id     INTEGER NOT NULL,
                    source      TEXT    NOT NULL,
                    ref_id      TEXT    NOT NULL,
                    game_date   DATE    NOT NULL,
                    observed_at TEXT    NOT NULL,
                    PRIMARY KEY (player_id, source, ref_id)
                );
                CREATE INDEX IF NOT EXISTS idx_rs_date ON roster_signals(game_date);
            """)
            # D-PRE-9: rank (1|2) en player_predictions_log. CREATE TABLE IF NOT
            # EXISTS no altera una tabla ya creada, así que la columna se añade
            # a mano en los espejos existentes. Las filas anteriores quedan con
            # rank NULL = 1 implícito (solo había un destacado por equipo).
            cols = {r[1] for r in conn.execute("PRAGMA table_info(player_predictions_log)")}
            if "rank" not in cols:
                conn.execute("ALTER TABLE player_predictions_log ADD COLUMN rank INTEGER")
            # D-PROD-2: siete columnas nuevas, mismo tratamiento que rank.
            for col, tipo in _DPROD2_LOG_COLUMNS:
                if col not in cols:
                    conn.execute(f"ALTER TABLE player_predictions_log ADD COLUMN {col} {tipo}")
    
    def save_teams(self, teams: pd.DataFrame) -> None:
        if teams.empty:
            return
        with sqlite3.connect(self.db_path) as conn:
            teams.to_sql("_teams_staging", conn, if_exists="replace", index=False)
            conn.execute("""
                INSERT OR REPLACE INTO teams (team_id, abbreviation, name)
                SELECT team_id, abbreviation, name FROM _teams_staging
            """)
            conn.execute("DROP TABLE _teams_staging")

    def save_games(self, games: pd.DataFrame) -> None:
        if games.empty:
            return
        with sqlite3.connect(self.db_path) as conn:
            # Temporary staging + INSERT OR REPLACE for idempotency
            games.to_sql("_games_staging", conn, if_exists="replace", index=False)
            conn.execute("""
                INSERT OR REPLACE INTO games 
                (game_id, season, season_type, game_date, 
                 home_team_id, away_team_id,
                 home_pts, away_pts, home_won, neutral_site)
                SELECT game_id, season, season_type, game_date,
                       home_team_id, away_team_id,
                       home_pts, away_pts, home_won, neutral_site
                FROM _games_staging
            """)
            conn.execute("DROP TABLE _games_staging")
    
    def load_games(
        self,
        season: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        query = "SELECT * FROM games WHERE 1=1"
        params: list = []
        if season is not None:
            query += " AND season = ?"
            params.append(season)
        if start_date is not None:
            query += " AND game_date >= ?"
            params.append(start_date.isoformat())
        if end_date is not None:
            query += " AND game_date <= ?"
            params.append(end_date.isoformat())
        query += " ORDER BY game_date"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql(query, conn, params=params)
        
        # SQLite does not preserve date types
        if not df.empty:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        return df
    
    def existing_game_ids(self, season: str) -> set[str]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT game_id FROM games WHERE season = ?", (season,)
            ).fetchall()
        return {r[0] for r in rows}
    
    def save_team_game_stats(self, stats: pd.DataFrame) -> None:
        if stats.empty:
            return
        with sqlite3.connect(self.db_path) as conn:
            stats.to_sql("_tgs_staging", conn, if_exists="replace", index=False)
            conn.execute("""
                INSERT OR REPLACE INTO team_game_stats
                (game_id, team_id, is_home, fgm, fga, fg3m, fg3a, ftm, fta,
                 oreb, dreb, ast, stl, blk, tov, pf, plus_minus)
                SELECT game_id, team_id, is_home, fgm, fga, fg3m, fg3a, ftm, fta,
                       oreb, dreb, ast, stl, blk, tov, pf, plus_minus
                FROM _tgs_staging
            """)
            conn.execute("DROP TABLE _tgs_staging")

    def save_player_game_stats(self, stats: pd.DataFrame) -> None:
        if stats.empty:
            return
        with sqlite3.connect(self.db_path) as conn:
            stats.to_sql("_pgs_staging", conn, if_exists="replace", index=False)
            conn.execute("""
                INSERT OR REPLACE INTO player_game_stats
                (game_id, player_id, team_id, is_home, minutes, started,
                 fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb,
                 ast, stl, blk, tov, pf, plus_minus)
                SELECT game_id, player_id, team_id, is_home, minutes, started,
                       fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb,
                       ast, stl, blk, tov, pf, plus_minus
                FROM _pgs_staging
            """)
            conn.execute("DROP TABLE _pgs_staging")

    def save_features(self, features: pd.DataFrame, version: str = "v1") -> None:
        path = self.processed_dir / f"features_{version}.parquet"
        features.to_parquet(path, index=False)

    def load_features(self, version: str = "v1") -> pd.DataFrame:
        path = self.processed_dir / f"features_{version}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Features no encontradas en: {path}")
        return pd.read_parquet(path)

    def save_raw_boxscore(self, game_id: str, payload: dict) -> None:
        target = self.raw_dir / f"{game_id}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load_team_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
    ) -> pd.DataFrame:
        """
        Loads team stats per game.

        The JOIN to games to filter by season is necessary because team_game_stats
        does not store season directly (it is derivable and we avoid redundancy).
        ORDER BY game_date ensures chronological order for rolling windows.
        """
        query = """
            SELECT tgs.*
            FROM team_game_stats tgs
            JOIN games g ON g.game_id = tgs.game_id
            WHERE 1=1
        """
        params: list = []
        if season is not None:
            query += " AND g.season = ?"
            params.append(season)
        if team_id is not None:
            query += " AND tgs.team_id = ?"
            params.append(team_id)
        query += " ORDER BY g.game_date"

        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql(query, conn, params=params)

    def load_teams(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql(
                "SELECT * FROM teams ORDER BY abbreviation", conn
            )

    # ----- Modelos (Fase 4) -----

    @property
    def _models_dir(self) -> Path:
        """Raíz del registry de modelos: data/models/."""
        return self.processed_dir.parent / "models"

    def save_model(self, pipeline: Any, metadata: dict, version_name: str) -> Path:
        """
        Serializa pipeline + metadata en data/models/{version_name}/.

        Delega en registry.save_version para mantener la lógica de
        serialización en un solo lugar (registry.py).
        """
        from nba_predictor.models.registry import save_version
        return save_version(pipeline, metadata, self._models_dir, version_name)

    def load_model(self, version_name: str) -> tuple[Any, dict]:
        """
        Carga (pipeline, metadata) desde data/models/{version_name}/.

        Falla ruidosamente con FileNotFoundError si la versión no existe.
        """
        from nba_predictor.models.registry import load_version
        return load_version(self._models_dir, version_name)

    def get_latest_model_version(self) -> str:
        """Versión más reciente del registry local (data/models/).

        Falla ruidosamente si el directorio no existe o está vacío.
        """
        from nba_predictor.models.registry import VERSION_PREFIX

        if not self._models_dir.exists():
            raise FileNotFoundError(
                f"No hay versiones de modelo en el registry: {self._models_dir}"
            )
        versions = sorted(
            p.name for p in self._models_dir.glob(f"{VERSION_PREFIX}_*") if p.is_dir()
        )
        if not versions:
            raise FileNotFoundError(
                f"No hay versiones de modelo en el registry: {self._models_dir}"
            )
        return versions[-1]

    def load_player_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
        player_id: int | None = None,
    ) -> pd.DataFrame:
        """
        Loads player stats per game.

        Same pattern as load_team_game_stats: JOIN to games to filter by season
        without storing season in the table (derivable). ORDER BY game_date for
        rolling windows in Phase 2.
        """
        query = """
            SELECT pgs.*
            FROM player_game_stats pgs
            JOIN games g ON g.game_id = pgs.game_id
            WHERE 1=1
        """
        params: list = []
        if season is not None:
            query += " AND g.season = ?"
            params.append(season)
        if team_id is not None:
            query += " AND pgs.team_id = ?"
            params.append(team_id)
        if player_id is not None:
            query += " AND pgs.player_id = ?"
            params.append(player_id)
        query += " ORDER BY g.game_date"

        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql(query, conn, params=params)

    # ----- Injury Reports (Fase 5b / 13e-1) -----

    def save_raw_injury_report(self, date_str: str, suffix: str, pdf_bytes: bytes) -> None:
        target_dir = self.raw_dir / "injury_reports"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / f"{date_str}_{suffix}.pdf").write_bytes(pdf_bytes)

    # ----- predictions_log (Fase 5b / 13e-2.4) -----

    def save_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas al log. INSERT puro — jamás INSERT OR REPLACE.

        El resto del contrato es idempotente porque la tabla física ES el
        estado limpio; aquí la tabla es un EXPEDIENTE: dos servidas del mismo
        partido son dos hechos distintos, no una colisión que resolver.
        """
        if not rows:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO predictions_log
                (game_id, game_date, home_team, away_team, p_home_win,
                 model_version, predicted_at_utc, served_by, absences_applied)
                VALUES (:game_id, :game_date, :home_team, :away_team, :p_home_win,
                        :model_version, :predicted_at_utc, :served_by, :absences_applied)
                """,
                [_serialize_log_row(r) for r in rows],
            )

    def save_player_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas de destacados. INSERT puro — jamás INSERT OR REPLACE.

        Mismo razonamiento que predictions_log: la tabla es un EXPEDIENTE, y
        dos servidas del mismo jugador son dos hechos distintos, no una
        colisión que resolver.
        """
        if not rows:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO player_predictions_log
                (game_id, game_date, player_id, player_name, team_tricode,
                 status_flag, pts_median, pts_min, pts_max, reb_median,
                 ast_median, fg3m_median, games_in_window, model_version,
                 predicted_at_utc, served_by, rank, pts_line, split_mate_id,
                 split_mate_name, split_n_with, split_pts_with, split_n_without,
                 split_pts_without)
                VALUES (:game_id, :game_date, :player_id, :player_name, :team_tricode,
                        :status_flag, :pts_median, :pts_min, :pts_max, :reb_median,
                        :ast_median, :fg3m_median, :games_in_window, :model_version,
                        :predicted_at_utc, :served_by, :rank, :pts_line, :split_mate_id,
                        :split_mate_name, :split_n_with, :split_pts_with,
                        :split_n_without, :split_pts_without)
                """,
                [{"rank": None, **{c: None for c, _ in _DPROD2_LOG_COLUMNS},
                  **_serialize_log_row(r)} for r in rows],
            )

    def load_player_predictions_log(self, start_date, end_date) -> list[dict]:
        """Filas del log de destacados con game_date en [start_date, end_date]
        (marcador semanal de D-PROD-2)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            filas = conn.execute(
                "SELECT game_id, game_date, player_id, team_tricode, pts_median, pts_line, "
                "pts_min, pts_max, games_in_window, predicted_at_utc, rank "
                "FROM player_predictions_log WHERE game_date BETWEEN ? AND ?",
                (str(start_date), str(end_date)),
            ).fetchall()
        return [dict(f) for f in filas]

    def load_predictions_log(self, game_date: date) -> list[dict]:
        """Filas de predictions_log de una fecha (D-PUB-2)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            filas = conn.execute(
                "SELECT game_id, game_date, home_team, away_team, p_home_win, "
                "predicted_at_utc, absences_applied FROM predictions_log WHERE game_date = ?",
                (str(game_date),),
            ).fetchall()
        return [dict(f) for f in filas]

    # ----- Señales de plantilla (D-PRE-8) -----

    def save_roster_signals(self, signals: pd.DataFrame) -> None:
        """INSERT OR REPLACE por (player_id, source, ref_id): idempotente."""
        if signals.empty:
            return
        df = signals[list(ROSTER_SIGNAL_COLUMNS)].copy()
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
        df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True).map(
            lambda t: t.isoformat()
        )
        with sqlite3.connect(self.db_path) as conn:
            df.to_sql("_rs_staging", conn, if_exists="replace", index=False)
            conn.execute("""
                INSERT OR REPLACE INTO roster_signals
                (player_id, team_id, source, ref_id, game_date, observed_at)
                SELECT player_id, team_id, source, ref_id, game_date, observed_at
                FROM _rs_staging
            """)
            conn.execute("DROP TABLE _rs_staging")

    def load_roster_signals(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        query = "SELECT * FROM roster_signals WHERE 1=1"
        params: list = []
        if start_date is not None:
            query += " AND game_date >= ?"
            params.append(start_date.isoformat())
        if end_date is not None:
            query += " AND game_date <= ?"
            params.append(end_date.isoformat())
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql(query, conn, params=params)
        if not df.empty:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        return df[list(ROSTER_SIGNAL_COLUMNS)]

    def save_raw_preseason_boxscore(self, game_id: str, payload: dict) -> None:
        target_dir = self.raw_dir / "boxscores_preseason"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / f"{game_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def load_player_names(self) -> dict[int, str]:
        """Nombres desde los JSON crudos: en local, los archivos SON el catálogo.

        Une los dos formatos del corpus (legacy stats.nba.com en raw/ y CDN en
        raw/boxscores_live/), con el CDN aplicado al final para que el nombre
        más reciente gane en caso de discrepancia.
        """
        from nba_predictor.ingestion.injury_report import (
            load_player_names_from_cdn_json,
            load_player_names_from_raw_json,
        )

        nombres = load_player_names_from_raw_json(self.raw_dir)
        # Pretemporada primero y CDN de temporada regular al final: ambos son
        # formato CDN, y el nombre de un partido oficial gana sobre el de un
        # partido de exhibición. La pretemporada aporta los novatos que aún
        # no han jugado un partido oficial (D-PRE-8), espejo de lo que el job
        # persiste en la tabla players en la nube.
        for sub in ("boxscores_preseason", "boxscores_live"):
            d = self.raw_dir / sub
            if d.exists():
                nombres.update(load_player_names_from_cdn_json(d))
        return nombres

    def save_player_names(self, mapping: dict[int, str]) -> None:
        """NO-OP deliberado: en local la fuente de verdad son los JSON crudos.

        Persistir una copia en SQLite crearía un segundo catálogo que podría
        divergir del corpus sin que nada lo delate. El adapter cloud sí
        materializa la tabla porque allí el endpoint no tiene los archivos.
        """
        return None
