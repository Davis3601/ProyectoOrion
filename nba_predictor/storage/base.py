"""Abstract interface for NBA data storage."""
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

# CHECK 4 — Simetría: todo save_* tiene su load_* correspondiente.

# Columnas de roster_signals (D-PRE-8), en orden. Definición única para ambos
# adapters y para los productores de señales.
ROSTER_SIGNAL_COLUMNS: tuple[str, ...] = (
    "player_id", "team_id", "source", "ref_id", "game_date", "observed_at",
)


class DataStore(ABC):
    """Interface for NBA data storage.
    
    Any implementation (local, cloud) must implement these methods.
    Business logic depends on this interface, not on concrete implementations.
    """
    
    # ----- Write -----

    @abstractmethod
    def save_teams(self, teams: pd.DataFrame) -> None:
        """Saves the teams catalog (30 teams, rarely changes). Idempotent."""
        ...

    @abstractmethod
    def save_games(self, games: pd.DataFrame) -> None:
        """Saves game metadata. Idempotent."""
        ...
    
    @abstractmethod
    def save_team_game_stats(self, stats: pd.DataFrame) -> None:
        ...
    
    @abstractmethod
    def save_player_game_stats(self, stats: pd.DataFrame) -> None:
        ...
    
    @abstractmethod
    def save_raw_boxscore(self, game_id: str, payload: dict) -> None:
        """Saves the raw API response."""
        ...
    
    # ----- Read -----
    
    @abstractmethod
    def load_games(
        self,
        season: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        ...
    
    @abstractmethod
    def load_team_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
    ) -> pd.DataFrame:
        ...

    @abstractmethod
    def load_player_game_stats(
        self,
        season: str | None = None,
        team_id: int | None = None,
        player_id: int | None = None,
    ) -> pd.DataFrame:
        ...
    
    @abstractmethod
    def load_teams(self) -> pd.DataFrame:
        """Returns the teams catalog: team_id, abbreviation, name."""
        ...

    @abstractmethod
    def save_features(self, features: pd.DataFrame, version: str = "v1") -> None:
        """Persiste la capa FEATURES (Layer 3) en Parquet. Idempotente: sobreescribe."""
        ...

    @abstractmethod
    def load_features(self, version: str = "v1") -> pd.DataFrame:
        """Carga la capa FEATURES desde Parquet. Lanza FileNotFoundError si no existe."""
        ...

    # ----- Modelos (Fase 4) -----

    @abstractmethod
    def save_model(self, pipeline: Any, metadata: dict, version_name: str) -> Path:
        """
        Serializa pipeline + metadata en el registry de modelos.

        Devuelve la ruta del directorio de la versión guardada.
        Idempotente: sobreescribe si ya existe.
        """
        ...

    @abstractmethod
    def load_model(self, version_name: str) -> tuple[Any, dict]:
        """
        Carga (pipeline, metadata) de una versión del registry.

        Falla ruidosamente con FileNotFoundError si la versión no existe.
        """
        ...

    @abstractmethod
    def get_latest_model_version(self) -> str:
        """Devuelve el version_name más reciente del registry.

        Criterio: orden lexicográfico del nombre de versión (v1_logistic_bclean_YYYY-MM-DD),
        que coincide con orden cronológico gracias al formato ISO 8601 de la fecha.

        Registry vacío o inaccesible → FileNotFoundError con mensaje claro.
        Nunca devuelve None silencioso.
        """
        ...

    # ----- Utilidad -----

    @abstractmethod
    def existing_game_ids(self, season: str) -> set[str]:
        """Check which games are already stored."""
        ...

    # ----- predictions_log (Fase 5b / 13e-2.4) -----

    @abstractmethod
    def load_player_names(self) -> dict[int, str]:
        """player_id → nombre display de TODOS los jugadores conocidos.

        Catálogo simétrico con teams. Existe porque la capa STRUCTURED no
        guarda nombres de jugador: viven solo en los JSON crudos, y en la nube
        el endpoint no tiene esos archivos. Sin este método, el NameIndex del
        injury report nace vacío y NINGUNA ausencia hace match — el bug 2 de
        D-PROD-1c, que predijo un mes entero como si nadie estuviera lesionado
        sin emitir un solo error.

        Un mapa vacío es un estado DEGRADADO que el llamador debe declarar,
        jamás un "no hay lesionados" de aspecto sano.
        """

    @abstractmethod
    def save_player_names(self, mapping: dict[int, str]) -> None:
        """Persiste/actualiza el catálogo de nombres. Idempotente por player_id."""

    @abstractmethod
    def save_player_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas de evidencia de destacados. APPEND-ONLY (D-PROD-1c).

        Espejo exacto de save_predictions_log en semántica: una fila por
        jugador por servida, sin deduplicar, sin update jamás. El grading se
        computa después como JOIN contra player_game_stats.
        """

    @abstractmethod
    def load_player_predictions_log(self, start_date: date, end_date: date) -> list[dict]:
        """Filas del log de destacados con game_date en [start_date, end_date].

        Lector del marcador semanal (D-PROD-2). Devuelve dicts, no un DataFrame:
        en la nube se itera el query result por filas (capa 5).
        """

    @abstractmethod
    def save_predictions_log(self, rows: list[dict]) -> None:
        """Anexa filas de evidencia al log de predicciones. APPEND-ONLY.

        Una fila por partido por servida (Decisión 13e-2.4): se loggea CADA
        servida SIN deduplicar — predicted_at_utc las distingue. La servida
        "de record" del día se identifica en el ANÁLISIS, jamás en la escritura.

        NUNCA actualiza ni sobreescribe filas existentes: el grading se computa
        después como JOIN contra resultados (grading = query; log = intocable).
        Por eso este método es la excepción documentada al patrón idempotente
        MERGE/INSERT OR REPLACE del resto del contrato.

        Cada fila lleva las 9 claves del schema cerrado:
            game_id, game_date, home_team, away_team, p_home_win,
            model_version, predicted_at_utc, served_by, absences_applied

        rows vacía → no-op (día sin partidos: nada que registrar).
        """
        ...

    @abstractmethod
    def load_predictions_log(self, game_date: date) -> list[dict]:
        """Filas de predictions_log de UNA fecha de partido, todas las servidas.

        Lector de la actualización de las 15:20 (D-PUB-2). Dicts y no DataFrame:
        en la nube se itera el query result por filas (capa 5). Elegir la
        servida de record es cosa del que lee, no del almacén.
        """

    # ----- Señales de plantilla (D-PRE-8) -----

    @abstractmethod
    def save_roster_signals(self, signals: pd.DataFrame) -> None:
        """Persiste señales de plantilla. Idempotente por (player_id, source, ref_id).

        Columnas: player_id, team_id, source ('preseason' | 'injury_report'),
        ref_id (game_id del partido 001 o nombre del snapshot del PDF),
        game_date, observed_at.

        Tabla SEPARADA a propósito: una señal dice "visto con este equipo",
        jamás aporta números. Nada de esto entra a games, team_game_stats,
        player_game_stats ni a las features (D-PRE-8).
        """

    @abstractmethod
    def load_roster_signals(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Señales de plantilla con game_date en [start_date, end_date] (ambos opcionales).

        Devuelve las seis columnas de save_roster_signals, game_date como date.
        Tabla vacía o inexistente en local → DataFrame vacío con esas columnas.
        """

    @abstractmethod
    def save_raw_preseason_boxscore(self, game_id: str, payload: dict) -> None:
        """RAW del boxscore de PRETEMPORADA (prefijo 001) en raw/boxscores_preseason/.

        Directorio propio, jamás boxscores/ ni boxscores_live/: esos alimentan
        la capa STRUCTURED, y la pretemporada nunca debe entrar ahí.
        """

    # ----- Injury Reports (Fase 5b / 13e-1) -----

    @abstractmethod
    def save_raw_injury_report(self, date_str: str, suffix: str, pdf_bytes: bytes) -> None:
        """Persiste el PDF de injury report como bytes (no JSON).

        Ruta canónica: raw/injury_reports/{date_str}_{suffix}.pdf
        date_str formato: YYYY-MM-DD  (ej. "2026-03-13")
        suffix formato:   sufijo de la URL sin extensión (ej. "01_15PM", "11PM")
        Idempotente: sobreescribe si ya existe.
        """
        ...