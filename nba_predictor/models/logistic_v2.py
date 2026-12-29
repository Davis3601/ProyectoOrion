"""Logística v2 — candidato de D-EXP-16. NO usada en producción.

La misma logística de siempre con menos variables y memoria larga. Único cambio en el
ajuste: el intercepto se recalibra con las dos últimas temporadas del train, porque la
ventaja de local ha ido bajando y la media de una década sobrestima al local.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nba_predictor.models.logistic import _fit_fold

V2_BASE_COLS: tuple[str, ...] = (
    "margin_rating_diff", "availability_diff", "rest_diff", "home_b2b", "away_b2b",
    "neutral_site")
V2_TALENT_COLS: tuple[str, ...] = (*V2_BASE_COLS, "talent_diff")
INTERCEPT_SEASONS = 2


def intercept_shift(z: np.ndarray, y: np.ndarray) -> float:
    """Desplazamiento b tal que la media de sigmoide(z + b) iguala la tasa real."""
    z, meta = np.asarray(z, float), float(np.mean(y))
    if not 0.0 < meta < 1.0:
        raise ValueError(f"tasa de victoria local degenerada: {meta}")
    lo, hi = -10.0, 10.0
    for _ in range(80):  # bisección: la media es monótona en b
        b = (lo + hi) / 2
        lo, hi = (b, hi) if float(np.mean(1 / (1 + np.exp(-(z + b))))) < meta else (lo, b)
    return (lo + hi) / 2


@dataclass
class LogisticV2:
    cols: tuple[str, ...]
    scaler: StandardScaler
    lr: LogisticRegression
    shift: float

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        z = self.lr.decision_function(self.scaler.transform(df[list(self.cols)].to_numpy(float)))
        return 1 / (1 + np.exp(-(z + self.shift)))


def fit_v2(train: pd.DataFrame, cols: tuple[str, ...]) -> LogisticV2:
    """Ajusta con `train` (columnas de `cols`, home_won y season)."""
    if train[list(cols)].isna().any().any():
        raise ValueError("NaN en las features de entrenamiento")
    y = train["home_won"].to_numpy(int)
    scaler, lr = _fit_fold(train[list(cols)].to_numpy(float), y)
    rec = train["season"].isin(sorted(train["season"].unique())[-INTERCEPT_SEASONS:]).to_numpy()
    z = lr.decision_function(scaler.transform(train.loc[rec, list(cols)].to_numpy(float)))
    return LogisticV2(tuple(cols), scaler, lr, intercept_shift(z, y[rec]))
