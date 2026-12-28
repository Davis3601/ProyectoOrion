"""CloudDataStore: BigQuery (tablas STRUCTURED) + GCS (RAW/FEATURES/MODELS)."""
from __future__ import annotations

import io
import json
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .base import ROSTER_SIGNAL_COLUMNS, DataStore

# ---------------------------------------------------------------------------
# Imports opcionales — el módulo se puede importar sin [cloud] instalado.
# Los clientes reales solo se crean si no se inyectan mocks en __init__.
# ---------------------------------------------------------------------------
try:
    from google.cloud import bigquery as _bigquery  # type: ignore[import]
    from google.cloud import storage as _storage    # type: ignore[import]

    _CLOUD_AVAILABLE = True
except ImportError:
    _bigquery = None  # type: ignore[assignment]
    _storage = None  # type: ignore[assignment]
    _CLOUD_AVAILABLE = False


# Expiración automática de las staging tables como red de seguridad ante crash.
# Si el proceso muere entre el MERGE y el delete explícito, BigQuery limpia
# la staging en _STAGING_EXPIRATION_HOURS horas sin intervención manual.
# El delete explícito sigue siendo el mecanismo primario (limpieza inmediata
# en el camino feliz). Los dos mecanismos juntos = sin basura silenciosa.
_STAGING_EXPIRATION_HOURS: int = 1


# ---------------------------------------------------------------------------
# Funciones puras — sin google-cloud, 100% testeables sin mocks
# ---------------------------------------------------------------------------


def _full_table_id(project_id: str, dataset: str, table: str) -> str:
    return f"{project_id}.{dataset}.{table}"


def _staging_table_id(
    project_id: str, dataset: str, table: str, suffix: str
) -> str:
    return f"{project_id}.{dataset}._{table}_staging_{suffix}"


def _gcs_boxscore_path(game_id: str) -> str:
    return f"raw/boxscores/{game_id}.json"


def _gcs_features_path(version: str) -> str:
    return f"features/features_{version}.parquet"


def _gcs_model_path(version_name: str, filename: str) -> str:
    return f"models/{version_name}/{filename}"


def _gcs_injury_report_path(date_str: str, suffix: str) -> str:
    return f"raw/injury_reports/{date_str}_{suffix}.pdf"


def _gcs_preseason_boxscore_path(game_id: str) -> str:
    return f"raw/boxscores_preseason/{game_id}.json"


def _build_merge_sql(
    target_id: str,
    staging_id: str,
    merge_keys: list[str],
    all_columns: list[str],
) -> str:
    """Genera el SQL MERGE BigQuery para idempotencia tabular.

    Los merge_keys van en ON y NO en UPDATE SET (ya están matcheados).
    Todos los columns aparecen en INSERT.
    Función pura: solo string processing, testeable con assertEqual exacto.
    """
    on_clause = " AND ".join(f"T.{k} = S.{k}" for k in merge_keys)

    update_cols = [c for c in all_columns if c not in merge_keys]
    update_clause = ",\n    ".join(f"T.{c} = S.{c}" for c in update_cols)

    insert_cols = ", ".join(all_columns)
    insert_values = ", ".join(f"S.{c}" for c in all_columns)

    return (
        f"MERGE `{target_id}` AS T\n"
        f"USING `{staging_id}` AS S\n"
        f"ON {on_clause}\n"
        f"WHEN MATCHED THEN\n"
        f"  UPDATE SET\n"
        f"    {update_clause}\n"
        f"WHEN NOT MATCHED THEN\n"
        f"  INSERT ({insert_cols})\n"
        f"  VALUES ({insert_values})"
    )


# predictions_log (13e-2.4): tabla de EVIDENCIA append-only. NO figura en
# _MERGE_KEYS a propósito — no tiene clave de idempotencia porque no debe
# tenerla: cada servida es una fila nueva (ver save_predictions_log).
_PREDICTIONS_LOG_TABLE: str = "predictions_log"

# Orden y tipos del schema cerrado (9 campos). Explícito en vez de autodetect:
# la tabla la provisiona el usuario y el log es evidencia — un tipo inferido
# distinto por lote (p.ej. absences_applied vacío) rompería el JOIN de grading.
_PREDICTIONS_LOG_SCHEMA: list[tuple[str, str]] = [
    ("game_id", "STRING"),
    ("game_date", "DATE"),
    ("home_team", "STRING"),
    ("away_team", "STRING"),
    ("p_home_win", "FLOAT"),
    ("model_version", "STRING"),
    ("predicted_at_utc", "TIMESTAMP"),
    ("served_by", "STRING"),
    ("absences_applied", "STRING"),
]


_PLAYERS_TABLE: str = "players"

_PLAYER_LOG_TABLE: str = "player_predictions_log"

# Schema de los 17 campos de la evidencia de destacados (D-PROD-1c + rank de
# D-PRE-9; las filas anteriores a rank lo tienen NULL = 1 implícito). Explícito
# por la misma razón que el de predictions_log: la tabla la provisiona el
# usuario y el log es evidencia — un tipo inferido distinto por lote (p.ej.
# fg3m_median todo nulo un día) rompería el JOIN de grading.
_PLAYER_LOG_SCHEMA: list[tuple[str, str]] = [
    ("game_id", "STRING"),
    ("game_date", "DATE"),
    ("player_id", "INTEGER"),
    ("player_name", "STRING"),
    ("team_tricode", "STRING"),
    ("status_flag", "STRING"),
    ("pts_median", "FLOAT"),
    ("pts_min", "FLOAT"),
    ("pts_max", "FLOAT"),
    ("reb_median", "FLOAT"),
    ("ast_median", "FLOAT"),
    ("fg3m_median", "FLOAT"),
    ("games_in_window", "INTEGER"),
    ("model_version", "STRING"),
    ("predicted_at_utc", "TIMESTAMP"),
    ("served_by", "STRING"),
    ("rank", "INTEGER"),
    # D-PROD-2 (ALTER del despliegue; NULL en filas anteriores y cuando la
    # pieza no se publicó).
    ("pts_line", "FLOAT"),
    ("split_mate_id", "INTEGER"),
    ("split_mate_name", "STRING"),
    ("split_n_with", "INTEGER"),
    ("split_pts_with", "FLOAT"),
    ("split_n_without", "INTEGER"),
    ("split_pts_without", "FLOAT"),
]


_ROSTER_SIGNALS_TABLE: str = "roster_signals"


# Claves de idempotencia por tabla (definición única, referenciada en _save_tabular)
_MERGE_KEYS: dict[str, list[str]] = {
    "teams": ["team_id"],
    "games": ["game_id"],
    "team_game_stats": ["game_id", "team_id"],
    "player_game_stats": ["game_id", "player_id"],
    # D-PRE-8: una señal por jugador por fuente por referencia (partido 001 o
    # snapshot del PDF). Re-ingestar el mismo partido o el mismo PDF actualiza.
    _ROSTER_SIGNALS_TABLE: ["player_id", "source", "ref_id"],
}


# ---------------------------------------------------------------------------
# CloudDataStore
# ---------------------------------------------------------------------------


class CloudDataStore(DataStore):
    """DataStore sobre BigQuery (tablas STRUCTURED) + GCS (RAW/FEATURES/MODELS).

    Idempotencia tabular: MERGE vía staging UUID con doble protección contra
    basura silenciosa (expiración automática + delete explícito).

    Rutas GCS canónicas (Decisión 4), con `gcs_prefix` para aislamiento de
    entornos (e.g. gcs_prefix="integration_test/" en tests de integración):
      {prefix}raw/boxscores/{game_id}.json
      {prefix}features/features_{version}.parquet
      {prefix}models/{version_name}/model.joblib + metadata.json

    Parámetros `_bq_client` y `_gcs_client`: puntos de inyección para
    tests unitarios. Permiten usar mocks sin tener google-cloud instalado.
    """

    def __init__(
        self,
        project_id: str,
        dataset: str,
        bucket_name: str,
        gcs_prefix: str = "",
        _bq_client: Any = None,
        _gcs_client: Any = None,
    ) -> None:
        if not project_id:
            raise ValueError(
                "gcp_project_id no puede estar vacío en modo cloud. "
                "Configura NBA_PREDICTOR_GCP_PROJECT_ID."
            )
        if not bucket_name:
            raise ValueError(
                "gcs_bucket no puede estar vacío en modo cloud. "
                "Configura NBA_PREDICTOR_GCS_BUCKET."
            )

        self.project_id = project_id
        self.dataset = dataset
        self.bucket_name = bucket_name
        self.gcs_prefix = gcs_prefix

        if _bq_client is not None or _gcs_client is not None:
            self._bq = _bq_client
            self._gcs = _gcs_client
        else:
            if not _CLOUD_AVAILABLE:
                raise ImportError(
                    "google-cloud-bigquery y google-cloud-storage son necesarios "
                    "para cloud mode. Instala con: pip install 'nba-predictor[cloud]'"
                )
            self._bq = _bigquery.Client(project=project_id)
            self._gcs = _storage.Client(project=project_id)

    def _gcs_path(self, path: str) -> str:
        """Aplica el prefijo de entorno a una ruta GCS canónica.

        En producción gcs_prefix="" → rutas sin cambio.
        En tests de integración gcs_prefix="integration_test/" → aislamiento
        completo del bucket real sin necesitar un segundo bucket.
        """
        return f"{self.gcs_prefix}{path}"

    # ------------------------------------------------------------------
    # Tablas BigQuery — MERGE + staging con doble protección anti-basura
    # ------------------------------------------------------------------

    def _save_tabular(self, df: pd.DataFrame, table_name: str) -> None:
        """Carga df a staging y ejecuta MERGE contra el destino. Idempotente.

        Paridad con LocalDataStore: save sobre almacén vacío funciona sin
        provisioning manual. SQLite crea las tablas en el primer INSERT OR
        REPLACE; BigQuery MERGE en cambio falla con 404 si el destino no
        existe. Por eso se ejecuta CREATE TABLE IF NOT EXISTS ... AS SELECT *
        FROM staging WHERE FALSE antes del MERGE: mismo esquema que la staging
        recién cargada, cero filas, idempotente.

        Doble protección contra staging huérfana:
        1. Expiración automática (_STAGING_EXPIRATION_HOURS) configurada
           ANTES del MERGE: red de seguridad si el proceso muere durante
           la operación larga.
        2. Delete explícito DESPUÉS del MERGE: limpieza inmediata en el
           camino feliz, sin esperar a la expiración.
        """
        if df.empty:
            return

        suffix = uuid.uuid4().hex[:12]
        staging_id = _staging_table_id(
            self.project_id, self.dataset, table_name, suffix
        )
        target_id = _full_table_id(self.project_id, self.dataset, table_name)

        # job_config real cuando google-cloud está disponible; None en tests
        # (MagicMock acepta cualquier argumento, incluido None)
        job_config = None
        if _bigquery is not None:
            job_config = _bigquery.LoadJobConfig(
                autodetect=True,
                write_disposition=_bigquery.WriteDisposition.WRITE_TRUNCATE,
                create_disposition=_bigquery.CreateDisposition.CREATE_IF_NEEDED,
            )

        load_job = self._bq.load_table_from_dataframe(
            df, staging_id, job_config=job_config
        )
        load_job.result()

        # Fijar expiración ANTES del MERGE para que la red de seguridad esté
        # activa durante la operación más larga (en producción puede tardar
        # varios segundos por millones de filas).
        expiration = datetime.now(timezone.utc) + timedelta(hours=_STAGING_EXPIRATION_HOURS)
        staging_table = self._bq.get_table(staging_id)
        staging_table.expires = expiration
        self._bq.update_table(staging_table, ["expires"])

        # Garantizar que el destino existe antes del MERGE.
        # AS SELECT * FROM staging WHERE FALSE hereda el esquema exacto de la
        # staging recién creada sin insertar ninguna fila.
        create_sql = (
            f"CREATE TABLE IF NOT EXISTS `{target_id}`"
            f" AS SELECT * FROM `{staging_id}` WHERE FALSE"
        )
        self._bq.query(create_sql).result()

        merge_sql = _build_merge_sql(
            target_id=target_id,
            staging_id=staging_id,
            merge_keys=_MERGE_KEYS[table_name],
            all_columns=list(df.columns),
        )
        self._bq.query(merge_sql).result()

        # Delete explícito: limpieza inmediata sin esperar al TTL
        self._bq.delete_table(staging_id, not_found_ok=True)

    def save_teams(self, teams: pd.DataFrame) -> None:
        self._save_tabular(teams, "teams")

    def save_games(self, games: pd.DataFrame) -> None:
        self._save_tabular(games, "games")

    def save_team_game_stats(self, stats: pd.DataFrame) -> None:
        self._save_tabular(stats, "team_game_stats")

    def save_player_game_stats(self, stats: pd.DataFrame) -> None:
        self._save_tabular(stats, "player_game_stats")

    # ------------------------------------------------------------------
    # RAW boxscores → GCS
    # ------------------------------------------------------------------

    def save_raw_boxscore(self, game_id: str, payload: dict) -> None:
        self._gcs.bucket(self.bucket_name).blob(
            self._gcs_path(_gcs_boxscore_path(game_id))
        ).upload_from_string(
            json.dumps(payload, ensure_ascii=False),
            content_type="application/json",
        )

    # ------------------------------------------------------------------
    # Lectura BigQuery
    # ------------------------------------------------------------------

    def _bq_query_df(self, sql: str) -> pd.DataFrame:
        return self._bq.query(sql).to_dataframe()

    def load_games(
        self,
        season: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        table = _full_table_id(self.project_id, self.dataset, "games")
        clauses: list[str] = []
        if season:
            clauses.append(f"season = '{season}'")
        if start_date:
            clauses.append(f"game_date >= '{start_date.isoformat()}'")
        if end_date:
            clauses.append(f"game_date <= '{end_date.isoformat()}'")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM `{table}` {where} ORDER BY game_date"
        df = self._bq_query_df(sql)
        if not df.empty and "game_date" in df.columns:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        return df

    def load_team_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
    ) -> pd.DataFrame:
        """JOIN a games se construye SOLO cuando se pasa season — team_game_stats no tiene
        columna de temporada propia. Sin filtro de season, consulta la tabla directa para no
        depender de que games exista (paridad de contrato: load no falla por tablas ajenas
        que la consulta no necesita)."""
        table = _full_table_id(self.project_id, self.dataset, "team_game_stats")
        if season:
            games_table = _full_table_id(self.project_id, self.dataset, "games")
            clauses: list[str] = [f"g.season = '{season}'"]
            if team_id is not None:
                clauses.append(f"t.team_id = {team_id}")
            where = "WHERE " + " AND ".join(clauses)
            sql = (
                f"SELECT t.* FROM `{table}` t"
                f" JOIN `{games_table}` g USING (game_id)"
                f" {where}"
                f" ORDER BY g.game_date"
            )
        else:
            clauses_direct: list[str] = []
            if team_id is not None:
                clauses_direct.append(f"team_id = {team_id}")
            where_direct = ("WHERE " + " AND ".join(clauses_direct)) if clauses_direct else ""
            sql = f"SELECT * FROM `{table}` {where_direct}"
        return self._bq_query_df(sql)

    def load_player_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
        player_id: int | None = None,
    ) -> pd.DataFrame:
        """JOIN a games se construye SOLO cuando se pasa season — player_game_stats no tiene
        columna de temporada propia. Sin filtro de season, consulta la tabla directa para no
        depender de que games exista (paridad de contrato: load no falla por tablas ajenas
        que la consulta no necesita)."""
        table = _full_table_id(self.project_id, self.dataset, "player_game_stats")
        if season:
            games_table = _full_table_id(self.project_id, self.dataset, "games")
            clauses: list[str] = [f"g.season = '{season}'"]
            if team_id is not None:
                clauses.append(f"p.team_id = {team_id}")
            if player_id is not None:
                clauses.append(f"p.player_id = {player_id}")
            where = "WHERE " + " AND ".join(clauses)
            sql = (
                f"SELECT p.* FROM `{table}` p"
                f" JOIN `{games_table}` g USING (game_id)"
                f" {where}"
                f" ORDER BY g.game_date"
            )
        else:
            clauses_direct: list[str] = []
            if team_id is not None:
                clauses_direct.append(f"team_id = {team_id}")
            if player_id is not None:
                clauses_direct.append(f"player_id = {player_id}")
            where_direct = ("WHERE " + " AND ".join(clauses_direct)) if clauses_direct else ""
            sql = f"SELECT * FROM `{table}` {where_direct}"
        return self._bq_query_df(sql)

    def load_teams(self) -> pd.DataFrame:
        table = _full_table_id(self.project_id, self.dataset, "teams")
        return self._bq_query_df(
            f"SELECT * FROM `{table}` ORDER BY team_id"
        )

    def existing_game_ids(self, season: str) -> set[str]:
        table = _full_table_id(self.project_id, self.dataset, "games")
        sql = f"SELECT game_id FROM `{table}` WHERE season = '{season}'"
        rows = self._bq.query(sql).result()
        return {row.game_id for row in rows}

    # ------------------------------------------------------------------
    # Features → GCS Parquet
    # ------------------------------------------------------------------

    def save_features(self, features: pd.DataFrame, version: str = "v1") -> None:
        buf = io.BytesIO()
        features.to_parquet(buf, index=False)
        buf.seek(0)
        self._gcs.bucket(self.bucket_name).blob(
            self._gcs_path(_gcs_features_path(version))
        ).upload_from_file(buf, content_type="application/octet-stream")

    def load_features(self, version: str = "v1") -> pd.DataFrame:
        gcs_path = self._gcs_path(_gcs_features_path(version))
        blob = self._gcs.bucket(self.bucket_name).blob(gcs_path)
        buf = io.BytesIO()
        try:
            blob.download_to_file(buf)
        except Exception as exc:
            raise FileNotFoundError(
                f"Features versión '{version}' no encontradas en GCS: "
                f"gs://{self.bucket_name}/{gcs_path}"
            ) from exc
        buf.seek(0)
        return pd.read_parquet(buf)

    # ------------------------------------------------------------------
    # Modelos → GCS (model.joblib + metadata.json)
    # ------------------------------------------------------------------

    def save_model(self, pipeline: Any, metadata: dict, version_name: str) -> Path:
        bucket = self._gcs.bucket(self.bucket_name)

        model_buf = io.BytesIO()
        joblib.dump(pipeline, model_buf)
        model_buf.seek(0)
        bucket.blob(
            self._gcs_path(_gcs_model_path(version_name, "model.joblib"))
        ).upload_from_file(model_buf, content_type="application/octet-stream")

        meta_bytes = json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8")
        bucket.blob(
            self._gcs_path(_gcs_model_path(version_name, "metadata.json"))
        ).upload_from_string(meta_bytes, content_type="application/json")

        return Path(version_name)

    # ------------------------------------------------------------------
    # Señales de plantilla (D-PRE-8) → BigQuery roster_signals + RAW GCS
    # ------------------------------------------------------------------

    def save_roster_signals(self, signals: pd.DataFrame) -> None:
        """MERGE con staging por (player_id, source, ref_id). Idempotente.

        Usa la máquina de _save_tabular (staging con expiración + MERGE +
        delete). Solo la escribe el ingest job, cuya SA tiene dataEditor del
        DATASET y por tanto puede crear la staging. La tabla destino la
        provisiona el operador con su DDL explícito; el CREATE IF NOT EXISTS de
        _save_tabular es entonces un no-op.
        """
        if signals.empty:
            return
        df = signals[list(ROSTER_SIGNAL_COLUMNS)].copy()
        df["player_id"] = df["player_id"].astype("int64")
        df["team_id"] = df["team_id"].astype("int64")
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True)
        self._save_tabular(df, _ROSTER_SIGNALS_TABLE)

    def load_roster_signals(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Se ITERAN las filas (como load_player_names): ningún lector nuevo
        debe depender de bigquery.readsessions.create (capa 5, reincidente en
        D-ODDS). Son miles de filas por temporada: el transporte por filas sobra.
        """
        table = _full_table_id(self.project_id, self.dataset, _ROSTER_SIGNALS_TABLE)
        clauses: list[str] = []
        if start_date:
            clauses.append(f"game_date >= '{start_date.isoformat()}'")
        if end_date:
            clauses.append(f"game_date <= '{end_date.isoformat()}'")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        cols = ", ".join(ROSTER_SIGNAL_COLUMNS)
        rows = self._bq.query(f"SELECT {cols} FROM `{table}` {where}").result()
        df = pd.DataFrame(
            [{c: getattr(r, c) for c in ROSTER_SIGNAL_COLUMNS} for r in rows],
            columns=list(ROSTER_SIGNAL_COLUMNS),
        )
        if not df.empty:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        return df

    def save_raw_preseason_boxscore(self, game_id: str, payload: dict) -> None:
        self._gcs.bucket(self.bucket_name).blob(
            self._gcs_path(_gcs_preseason_boxscore_path(game_id))
        ).upload_from_string(
            json.dumps(payload, ensure_ascii=False),
            content_type="application/json",
        )

    # ------------------------------------------------------------------
    # Injury Reports → GCS (PDF bytes)
    # ------------------------------------------------------------------

    def save_raw_injury_report(self, date_str: str, suffix: str, pdf_bytes: bytes) -> None:
        self._gcs.bucket(self.bucket_name).blob(
            self._gcs_path(_gcs_injury_report_path(date_str, suffix))
        ).upload_from_string(pdf_bytes, content_type="application/pdf")

    # ------------------------------------------------------------------
    # predictions_log → BigQuery (APPEND puro, sin MERGE)
    # ------------------------------------------------------------------

    def save_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas de evidencia. WRITE_APPEND — nunca MERGE, nunca staging.

        DECISIÓN DE IMPLEMENTACIÓN (no de diseño): el patrón MERGE+staging del
        resto de las tablas existe para garantizar idempotencia sobre una clave
        natural, y su rama WHEN MATCHED THEN UPDATE es exactamente lo que el
        diseño de predictions_log PROHÍBE ("grading = query; log = intocable").
        Además no hay clave que matchear: dos servidas del mismo partido son dos
        hechos distintos que el log debe conservar (Decisión 13e-2.4).
        Por eso: load_table_from_dataframe con WRITE_APPEND — la misma máquina de
        carga que usa _save_tabular para poblar su staging, sin la capa de MERGE.

        Carga por lote (no streaming insert): sin cuota de streaming, sin buffer
        que retrase el JOIN de grading, y consistente con el resto del adapter.
        """
        if not rows:
            return

        df = pd.DataFrame(rows)
        # Fronteras de tipo del adapter (el resto del sistema pasa datetime/date
        # nativos; BigQuery quiere TIMESTAMP y DATE, no texto).
        if "predicted_at_utc" in df.columns:
            df["predicted_at_utc"] = pd.to_datetime(df["predicted_at_utc"], utc=True)
        if "game_date" in df.columns:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date

        table_id = _full_table_id(self.project_id, self.dataset, _PREDICTIONS_LOG_TABLE)

        job_config = None
        if _bigquery is not None:
            job_config = _bigquery.LoadJobConfig(
                schema=[
                    _bigquery.SchemaField(name, type_)
                    for name, type_ in _PREDICTIONS_LOG_SCHEMA
                ],
                write_disposition=_bigquery.WriteDisposition.WRITE_APPEND,
                # CREATE_NEVER, y no CREATE_IF_NEEDED, por DOS razones que
                # apuntan al mismo sitio (hallazgo D-PROD-1c, 2026-09-24):
                # (1) PERMISOS: CREATE_IF_NEEDED obliga al load job a pedir
                #     bigquery.tables.create, que es permiso de DATASET, e
                #     incompatible con el dataEditor A NIVEL TABLA con el que
                #     corre predictions-api-sa. Con CREATE_IF_NEEDED la
                #     escritura devolvía 403 SIEMPRE — invisible durante toda
                #     la offseason porque un día sin partidos escribe cero
                #     filas y cero filas era el resultado esperado.
                # (2) SEMÁNTICA: la tabla la provisiona el operador (Decisión
                #     13e-2.4). Un escritor de evidencia que pueda CREAR su
                #     propia tabla puede también inventarse un schema distinto
                #     en silencio; si la tabla no existe, lo correcto es
                #     fallar ruidosamente.
                create_disposition=_bigquery.CreateDisposition.CREATE_NEVER,
            )

        load_job = self._bq.load_table_from_dataframe(df, table_id, job_config=job_config)
        load_job.result()

    def load_player_names(self) -> dict[int, str]:
        """player_id → nombre desde la tabla players.

        Se ITERAN las filas en vez de usar to_dataframe(): esta lectura vive en
        el arranque del endpoint, cuya SA tiene jobUser pero NO
        bigquery.readsessions.create (capa 5 de la cebolla, reincidente en
        D-ODDS). Son ~5k filas: el transporte por filas sobra.
        """
        sql = (
            f"SELECT player_id, player_name "
            f"FROM `{_full_table_id(self.project_id, self.dataset, _PLAYERS_TABLE)}`"
        )
        return {int(r.player_id): str(r.player_name) for r in self._bq.query(sql).result()}

    def save_player_names(self, mapping: dict[int, str]) -> None:
        """MERGE por player_id: el catálogo se actualiza, no se duplica.

        Un jugador cambia de nombre (acentos corregidos, sufijos) sin cambiar
        de id; la clave natural es el id y la escritura tiene que ser
        idempotente sobre ella (Decisión 3 de Fase 5b). La fuente va como
        ARRAY<STRUCT> parametrizado y no como tabla staging: la SA del job
        podría crear staging, pero no hace falta para un catálogo de miles de
        filas, y así el mismo método sirve a cualquier SA.
        """
        if not mapping:
            return
        if _bigquery is None:  # pragma: no cover - entorno sin dependencias cloud
            raise RuntimeError("google-cloud-bigquery no disponible")

        table_id = _full_table_id(self.project_id, self.dataset, _PLAYERS_TABLE)
        filas = [
            {"player_id": int(pid), "player_name": str(nombre)}
            for pid, nombre in mapping.items()
        ]
        sql = f"""
            MERGE `{table_id}` AS t
            USING (
                SELECT player_id, player_name FROM UNNEST(@filas)
            ) AS s
            ON t.player_id = s.player_id
            WHEN MATCHED THEN UPDATE SET
                player_name = s.player_name, updated_at = CURRENT_TIMESTAMP()
            WHEN NOT MATCHED THEN INSERT (player_id, player_name, updated_at)
                VALUES (s.player_id, s.player_name, CURRENT_TIMESTAMP())
        """
        # ARRAY<STRUCT> se parametriza con StructQueryParameterType +
        # StructQueryParameter, no con la firma del tipo como cadena: esta
        # ultima da 400 "is not a valid value". Mismo patron que el MERGE de
        # market_odds (D-ODDS), que ya lo dejo resuelto.
        struct_type = _bigquery.StructQueryParameterType(
            _bigquery.ScalarQueryParameterType("INT64", name="player_id"),
            _bigquery.ScalarQueryParameterType("STRING", name="player_name"),
        )
        valores = [
            _bigquery.StructQueryParameter(
                None,
                _bigquery.ScalarQueryParameter("player_id", "INT64", f["player_id"]),
                _bigquery.ScalarQueryParameter("player_name", "STRING", f["player_name"]),
            )
            for f in filas
        ]
        job_config = _bigquery.QueryJobConfig(
            query_parameters=[_bigquery.ArrayQueryParameter("filas", struct_type, valores)]
        )
        self._bq.query(sql, job_config=job_config).result()

    def load_predictions_log(self, game_date: date) -> list[dict]:
        """Filas de predictions_log de una fecha (D-PUB-2). Por filas: capa 5."""
        table_id = _full_table_id(self.project_id, self.dataset, _PREDICTIONS_LOG_TABLE)
        sql = (
            "SELECT game_id, game_date, home_team, away_team, p_home_win, "
            f"predicted_at_utc, absences_applied FROM `{table_id}` WHERE game_date = @dia"
        )
        job_config = _bigquery.QueryJobConfig(query_parameters=[
            _bigquery.ScalarQueryParameter("dia", "DATE", game_date),
        ])
        return [dict(r.items()) for r in self._bq.query(sql, job_config=job_config).result()]

    def load_player_predictions_log(self, start_date: date, end_date: date) -> list[dict]:
        """Filas del log de destacados con game_date en [start_date, end_date].

        Se ITERAN las filas del query result (sin to_dataframe): la SA del
        endpoint no tiene bigquery.readsessions.create (capa 5). Columnas
        explícitas: las que necesita el marcador semanal (D-PROD-2).
        """
        table_id = _full_table_id(self.project_id, self.dataset, _PLAYER_LOG_TABLE)
        sql = (
            "SELECT game_id, game_date, player_id, team_tricode, pts_median, pts_line, "
            "pts_min, pts_max, games_in_window, predicted_at_utc, rank "
            f"FROM `{table_id}` WHERE game_date BETWEEN @desde AND @hasta"
        )
        job_config = _bigquery.QueryJobConfig(query_parameters=[
            _bigquery.ScalarQueryParameter("desde", "DATE", start_date),
            _bigquery.ScalarQueryParameter("hasta", "DATE", end_date),
        ])
        return [dict(r.items()) for r in self._bq.query(sql, job_config=job_config).result()]

    def save_player_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas de destacados. WRITE_APPEND — nunca MERGE, nunca staging.

        DECISIÓN DE IMPLEMENTACIÓN (no de diseño): el patrón MERGE+staging del
        resto de las tablas existe para garantizar idempotencia sobre una clave
        natural, y su rama WHEN MATCHED THEN UPDATE es exactamente lo que el
        diseño de predictions_log PROHÍBE ("grading = query; log = intocable").
        Además no hay clave que matchear: dos servidas del mismo partido son dos
        hechos distintos que el log debe conservar (Decisión 13e-2.4).
        Por eso: load_table_from_dataframe con WRITE_APPEND — la misma máquina de
        carga que usa _save_tabular para poblar su staging, sin la capa de MERGE.

        Carga por lote (no streaming insert): sin cuota de streaming, sin buffer
        que retrase el JOIN de grading, y consistente con el resto del adapter.
        """
        if not rows:
            return

        df = pd.DataFrame(rows)
        # Fronteras de tipo del adapter (el resto del sistema pasa datetime/date
        # nativos; BigQuery quiere TIMESTAMP y DATE, no texto).
        if "predicted_at_utc" in df.columns:
            df["predicted_at_utc"] = pd.to_datetime(df["predicted_at_utc"], utc=True)
        if "game_date" in df.columns:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date

        table_id = _full_table_id(self.project_id, self.dataset, _PLAYER_LOG_TABLE)

        job_config = None
        if _bigquery is not None:
            job_config = _bigquery.LoadJobConfig(
                schema=[
                    _bigquery.SchemaField(name, type_)
                    for name, type_ in _PLAYER_LOG_SCHEMA
                ],
                write_disposition=_bigquery.WriteDisposition.WRITE_APPEND,
                # CREATE_NEVER, y no CREATE_IF_NEEDED, por DOS razones que
                # apuntan al mismo sitio (hallazgo D-PROD-1c, 2026-09-24):
                # (1) PERMISOS: CREATE_IF_NEEDED obliga al load job a pedir
                #     bigquery.tables.create, que es permiso de DATASET, e
                #     incompatible con el dataEditor A NIVEL TABLA con el que
                #     corre predictions-api-sa. Con CREATE_IF_NEEDED la
                #     escritura devolvía 403 SIEMPRE — invisible durante toda
                #     la offseason porque un día sin partidos escribe cero
                #     filas y cero filas era el resultado esperado.
                # (2) SEMÁNTICA: la tabla la provisiona el operador (Decisión
                #     13e-2.4). Un escritor de evidencia que pueda CREAR su
                #     propia tabla puede también inventarse un schema distinto
                #     en silencio; si la tabla no existe, lo correcto es
                #     fallar ruidosamente.
                create_disposition=_bigquery.CreateDisposition.CREATE_NEVER,
            )

        load_job = self._bq.load_table_from_dataframe(df, table_id, job_config=job_config)
        load_job.result()

    def get_latest_model_version(self) -> str:
        """Versión más reciente del registry en GCS (gs://{bucket}/models/).

        Lista todos los blobs bajo el prefijo models/, extrae los nombres de
        directorio de versión y devuelve el mayor (orden lexicográfico ==
        cronológico gracias al formato YYYY-MM-DD del sufijo).

        Falla ruidosamente si no hay ninguna versión.
        """
        from nba_predictor.models.registry import VERSION_PREFIX

        prefix = self._gcs_path("models/")
        blobs = list(self._gcs.bucket(self.bucket_name).list_blobs(prefix=prefix))
        versions: set[str] = set()
        for blob in blobs:
            rel = blob.name[len(prefix):]       # "v1_logistic_bclean_YYYY-MM-DD/model.joblib"
            parts = rel.split("/")
            if parts[0].startswith(VERSION_PREFIX) and len(parts) > 1:
                versions.add(parts[0])
        if not versions:
            raise FileNotFoundError(
                f"No hay versiones de modelo en gs://{self.bucket_name}/{prefix}"
            )
        return sorted(versions)[-1]

    def load_model(self, version_name: str) -> tuple[Any, dict]:
        bucket = self._gcs.bucket(self.bucket_name)

        model_blob = bucket.blob(
            self._gcs_path(_gcs_model_path(version_name, "model.joblib"))
        )
        meta_blob = bucket.blob(
            self._gcs_path(_gcs_model_path(version_name, "metadata.json"))
        )

        model_buf = io.BytesIO()
        try:
            model_blob.download_to_file(model_buf)
        except Exception as exc:
            raise FileNotFoundError(
                f"Modelo '{version_name}' no encontrado en GCS: "
                f"gs://{self.bucket_name}/{self._gcs_path('models/' + version_name + '/')}"
            ) from exc
        model_buf.seek(0)
        loaded_pipeline = joblib.load(model_buf)

        meta_buf = io.BytesIO()
        meta_blob.download_to_file(meta_buf)
        meta_buf.seek(0)
        metadata = json.loads(meta_buf.read().decode("utf-8"))

        return loaded_pipeline, metadata
