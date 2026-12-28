from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Project configuration. Reads from .env and environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="NBA_PREDICTOR_")

    mode: Literal["local", "cloud"] = "local"
    data_dir: Path = Path("./data")
    db_path: Path = Path("./data/nba.sqlite")

    # Estos solo se usan en mode='cloud'
    gcp_project_id: str = "predictorsnonprod"
    gcs_bucket: str = "predictorsnonprod-nba-predictors"
    bq_dataset: str = "nba_predictor"

    # Cuotas (Camino 5 / criterio v2): OPCIONAL porque el job que las consume
    # todavía no existe — declararla aquí solo evita que su presencia en .env
    # rompa la carga de Settings. SecretStr y no str: el valor jamás aparece en
    # repr(), logs ni tracebacks. Cobrado el 2026-09-13, cuando el campo aún no
    # estaba declarado y pydantic volcó la clave COMPLETA en el error de
    # validación de campo extra (clave rotada después).
    # extra="forbid" se conserva a propósito: un typo en .env debe seguir
    # fallando ruidosamente, que es exactamente lo que este incidente demostró
    # que funciona.
    odds_api_key: SecretStr | None = None

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"
    
    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()


# Hiperparámetro de ventana móvil — nunca hardcodear en módulos de features.
# Se experimentará con 5/15/20 en la fase de iteración midiendo log loss OOS.
ROLLING_WINDOW_GAMES: int = 10

# ---------------------------------------------------------------------------
# Destacados del mensaje 2 (D-PROD-1f)
# ---------------------------------------------------------------------------

# Ventana de RECENCIA para que un jugador sea candidato a destacado: su último
# partido CON ESE EQUIPO debe caer dentro de estos días antes del partido.
#
# 250 días cubre el offseason completo (la temporada regular acaba a mediados
# de abril y la siguiente arranca a finales de octubre: ~190 días), de modo que
# el primer día de temporada los candidatos siguen siendo los del cierre de la
# anterior. Es el mismo precedente de "roster change v0: aceptar lag" — se
# acepta el desfase de traspasos del verano, NO el de una década.
#
# Sin esta cota el universo de candidatos era TODA la historia del equipo:
# el dry-run del 2026-10-21 proponía a Luol Deng por Miami (último partido en
# 2016, 3 843 días antes) porque promedió más minutos en 2015-16 que cualquier
# jugador vigente (D-PROD-1f).
HIGHLIGHT_RECENCY_DAYS: int = 250

# Temporadas de historial que se CARGAN para calcular medianas y rangos.
# Distinto de la recencia, y a propósito: la recencia decide QUIÉN es candidato
# (roster vigente), y esto decide cuánto pasado hace falta para que sus
# "últimos 10 partidos jugados" estén completos. Tres temporadas sobran incluso
# para un suplente de rotación corta, y recortan la lectura de ~371k filas a
# ~90k — que es lo que hizo que 1 GiB de Cloud Run no alcanzara (OOM del
# 2026-09-24: "Memory limit of 1024 MiB exceeded with 1029 MiB used").
HIGHLIGHT_HISTORY_SEASONS: int = 3

# ── D-PRE-11 (adjudicación de D-EXP-7, 2026-10-25) ──
# Régimen de arranque: los primeros 21 días de cada temporada regular, contados
# desde su primer partido 002, el valor central publicado es C3 (shrinkage hacia
# la temporada anterior, K = 5); después, la mediana de los últimos 10 (B0).
# D-EXP-7: C3 cruzó la puerta de arranque en los cuatro stats (+3.4% a +5.8% del
# MAE, 6/6 temporadas); ningún centro cruzó la puerta general.
HIGHLIGHT_REGIME_DAYS: int = 21
HIGHLIGHT_SHRINK_K: float = 5.0

# Rango de PUNTOS fuera del régimen: R1 conformal escalado al 80% alrededor de B0,
# centro ± q * dispersión_10 (desviación absoluta media de los últimos 10); con
# dispersión 0 cae a R2, centro ± q_abs. CONSTANTES VERSIONADAS, calibradas con
# TODO el histórico hasta la temporada anterior (sin la actual). Recalibrar es
# cambiar estas tres líneas con su nueva fecha y su nuevo n, jamás en caliente.
# D-EXP-7: R1 cubrió 79.0-79.5% por temporada en la población de destacados.
PTS_R1_Q_SCALED: float = 1.902174
PTS_R2_Q_ABS: float = 7.5
PTS_R1_CALIBRATION: str = (
    "2026-10-25 · n=291764 · temporadas 2014-15..2025-26 · centro B0 · cuantil 0.80"
)

# RETIRADA DEL "80%" (regla adjudicada en D-EXP-7: cobertura viva de los últimos
# 100 < 72% = el texto vuelve a "rango de sus últimos 10" sin número). El monitor
# dio 68% con los partidos hasta el 2026-12-27. Desde esta fecha, INCLUSIVE, el
# rango de puntos publicado es [mín, máx] de los últimos 10 y ningún texto lleva
# "80%". Por FECHA, como las demás activaciones: antes de ella el mensaje 2 no
# cambia, y el marcador y el monitor saben qué filas del log eran R1. Tiene que
# ser el primer día servido por la imagen que la contiene: si el deploy se
# retrasa, se mueve. Volver a R1 exige un pre-registro nuevo, no esta línea.
R1_RANGE_END_DATE: date = date(2026, 12, 29)

# RANGO M (D-EXP-15, 2026-12-28): modelo cuantílico lineal, coeficientes en
# api/range_m_v1.json. Desde esta fecha, INCLUSIVE, sustituye al [mín, máx] en modo
# R1 y el "80%" vuelve al título: 81.5% de cobertura en 1 144 destacados publicados.
# Es el primer día que puede servir la imagen que lo contiene; si el deploy se
# retrasa, se mueve. Antes de ella el mensaje 2 es el de v25.
RANGE_M_START_DATE: date = date(2026, 12, 30)
# M se midió en el top 2. Los ranks 3 a 5 del top 5 van sin rango hasta medirlos.
RANGE_M_MAX_RANK: int = 2

# ── D-PROD-2 (diseño sellado 2026-10-29T02:30:32Z; D-PROD-2a: la línea .5 acertó
# 50.10% en la población histórica de destacados, 6/6 folds en banda) ──
# Activación por FECHA, EXCEPCIÓN DE ESTA TEMPORADA: el 12-nov y no el 10-nov
# porque D-EXP-12 dejó sellado "nunca el mismo día que el estreno de R1". Antes
# de esta fecha el mensaje 2 es byte a byte el de v21. Se RETIRA tras 2026-27:
# a partir de la temporada siguiente las piezas siguen solo al modo R1.
DPROD2_START_DATE: date = date(2026, 11, 12)
# Split con/sin: baja fuerte = Out con rolling de minutos >= 25 (definición
# auditada 25/25 de D-EXP-9); ventana de 20 jugados del destacado con su equipo
# actual; mínimo 5 partidos con y 5 sin.
SPLIT_MIN_MATE_MINUTES: float = 25.0
SPLIT_WINDOW: int = 20
SPLIT_MIN_GAMES: int = 5
# Marcador semanal: mínimo de observaciones evaluables por métrica.
SCOREBOARD_MIN_OBS: int = 50

# ── D-PROD-3 (diseño sellado 2026-11-02T23:29:05Z + anexos; D-EXP-13 cerrado) ──
# Cinco destacados por equipo, en 1 a 4 mensajes cortados entre partidos.
# Activación por FECHA, como DPROD2_START_DATE: no antes del 18-nov, después del
# estreno de D-PROD-2 (12-nov) y de su primer marcador (16-nov). Antes de esta
# fecha el mensaje 2 es byte a byte el de v23 (top 2).
# DIFERIDA (Antonio, 2026-11-30): el 18-nov pasó sin que v24 recibiera tráfico
# ni n8n recorriera players_messages. Esta imagen sale desde un árbol que ya
# contiene D-PROD-3; con la fecha vieja, el primer deploy encendería el top 5
# con n8n leyendo solo el primer mensaje. Fecha PROVISIONAL de enero, después
# de la adjudicación del criterio: antes de llegar a ella, n8n debe enviar la
# lista y verificarse con disparo de prueba, o esta fecha se mueve.
# MOVIDA al 18-ene (Antonio, 2026-12-28): la actualización de las 15:20 (D-PUB-2)
# también cambia n8n y va antes; un cambio de transporte cada vez.
TOP5_START_DATE: date = date(2027, 1, 18)

# ── D-PUB-2 (sellado 2026-12-28T23:29:19Z) ── Cambio mínimo de probabilidad para
# avisar a las 15:20 de un partido cuyas bajas cambiaron (2 puntos porcentuales).
UPDATE_MIN_DELTA: float = 0.02
HIGHLIGHTS_PER_TEAM_TOP5: int = 5
# D-EXP-13, regla de contigüidad: la línea .5 cruzó su puerta en el rank 3 y no
# en el 4 (52.07%) ni en el 5 (52.42%), así que llega hasta el rank 3. R1 cruzó
# en los tres ranks nuevos: vale para los cinco. Los ranks 4 y 5 publican la
# mediana redondeada con su R1 (anexo de adjudicación, lectura 1).
LINE_MAX_RANK: int = 3
# Tope de mensajes de destacados por día; más = vuelta declarada al top 2.
PLAYERS_MAX_MESSAGES: int = 4

# Cap de días de descanso. Más de una semana no añade frescura marginal
# y los ~100 días de offseason distorsionarían rest_diff.
REST_DAYS_CAP: int = 7

# Temporadas del proyecto — fuente canónica (ver inventario en CLAUDE.md)
# Usar estas constantes en todo el código; nunca definir listas locales.
WARMUP_SEASONS: tuple[str, ...] = ("2014-15", "2015-16")

TRAINING_SEASONS: tuple[str, ...] = (
    "2016-17", "2017-18", "2018-19", "2019-20", "2020-21",
    "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
)

# All seasons to be downloaded (warmup + training)
ALL_SEASONS: tuple[str, ...] = WARMUP_SEASONS + TRAINING_SEASONS

# ---------------------------------------------------------------------------
# ELO Baseline — parámetros CERRADOS (Fase 3, ver CLAUDE.md)
# K, HOME_ADV y DIVISOR son interdependientes: no cambiar uno sin repensar
# los otros. FiveThirtyEight usa valores similares para NBA.
# ---------------------------------------------------------------------------
ELO_K: int = 20                      # K-factor; memoria efectiva ~10-15 partidos
ELO_HOME_ADV: int = 100              # Ventaja ELO al local; ≈64% entre iguales; 0 en neutral
ELO_DIVISOR: int = 400               # Divisor logístico (convención)
ELO_SEASON_CARRYOVER: float = 0.75   # 75/25 hacia regression_mean entre temporadas
ELO_REGRESSION_MEAN: float = 1505.0  # Media de regresión ≈1500
ELO_INITIAL_RATING: float = 1500.0   # Rating inicial de todos los equipos en 2014-15

# Walk-forward: primer fold valida TRAINING_SEASONS[FIRST_VAL_IDX]
# "Primer fold valida 2020-21 (entrenando 2016-17..2019-20)" → índice 4
FIRST_VAL_IDX: int = 4

# ---------------------------------------------------------------------------
# Regresión logística — parámetros (Fase 3, ver CLAUDE.md)
# C = 1/λ: mayor C = menos regularización. L2 por defecto.
# Afinar con búsqueda anidada es iteración posterior al duelo A/B.
# ---------------------------------------------------------------------------
LOGREG_C: float = 1.0

# ---------------------------------------------------------------------------
# XGBoost — parámetros iniciales (Fase 3, ver CLAUDE.md)
# Todos en config.py para no hardcodear en el módulo del modelo.
# El primer XGBoost responde "¿hay no-linealidad?" — el tuning fino es posterior.
# ---------------------------------------------------------------------------
XGB_MAX_DEPTH: int = 3            # interacciones pares/tríos; evita memorizar con ~9.6k filas
XGB_LEARNING_RATE: float = 0.05   # shrinkage conservador
XGB_N_ESTIMATORS: int = 1000      # techo; early stopping decide el número real
XGB_SUBSAMPLE: float = 0.8        # 80% de filas por árbol (ligero bagging)
XGB_COLSAMPLE: float = 0.8        # 80% de features por árbol
XGB_EARLY_STOP_ROUNDS: int = 50   # si no mejora 50 rondas consecutivas, para

# ---------------------------------------------------------------------------
# Registry de modelos — Fase 4 (ver CLAUDE.md)
# Cadencia documental hasta Cloud Scheduler en Fase 5b.
# ---------------------------------------------------------------------------
RETRAIN_CADENCE_DAYS: int = 7     # reentrenamiento semanal


# Tasa de filas con equipo fuera de su matchup por encima de la cual el parser
# del corpus legacy emite un WARNING agregado (invariante interno, D-RES-3e).
# 1% y no 0%: el invariante es una GUARDA y el corpus tiene fronteras raras
# (nombres de equipo de dos lineas, bloques que cruzan pagina); un umbral en
# cero convertiria el log en ruido y enseñaria a ignorarlo. La medicion previa
# al fix fue 0.49% en ITEXT_V1 y 0.00% en ITEXT_V2, asi que 1% distingue
# "residuo conocido" de "algo se rompio".
INJURY_INCOHERENT_WARN_RATE = 0.01
