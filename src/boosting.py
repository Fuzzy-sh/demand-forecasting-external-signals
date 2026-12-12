"""XGBoost and LightGBM for the same honest backtest.

Two questions this module is built to answer:

1. Do the popular gradient-boosting libraries beat ridge on a small (~150-row),
   strongly seasonal monthly series once the backtest is honest?
2. Does tuning help when it is done *without* peeking -- that is, choosing
   hyperparameters only on months before the first forecast origin?

Tuning
------
`tune_on_train_window` runs a small grid through an *inner* rolling-origin backtest
that stops before the outer backtest starts. The chosen settings are then frozen
for every outer origin. Tuning on the full backtest instead would be the same
selection leak measured for lag choice in `leakage.py`.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


# ------------------------------------------------------------------ constructors

def xgb_default() -> XGBRegressor:
    """Library defaults (100 trees, depth 6, learning rate 0.3)."""
    return XGBRegressor(random_state=0, n_jobs=1, verbosity=0)


def lgbm_default() -> LGBMRegressor:
    """Library defaults (100 trees, 31 leaves, min 20 rows per leaf)."""
    return LGBMRegressor(random_state=0, n_jobs=1, verbose=-1)


def xgb_with(params: dict):
    def ctor() -> XGBRegressor:
        return XGBRegressor(random_state=0, n_jobs=1, verbosity=0,
                            subsample=0.8, colsample_bytree=0.8, **params)
    return ctor


def lgbm_with(params: dict):
    def ctor() -> LGBMRegressor:
        return LGBMRegressor(random_state=0, n_jobs=1, verbose=-1,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             **params)
    return ctor


# Small grids on purpose: with ~80 training rows, a large search mostly fits noise.
XGB_GRID = {
    "max_depth": [2, 3],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [200, 400],
    "min_child_weight": [3],
    "reg_lambda": [5.0],
}
LGBM_GRID = {
    "num_leaves": [4, 8],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [200, 400],
    "min_child_samples": [5],
    "reg_lambda": [5.0],
}


def _grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]


# ------------------------------------------------------------------ tuning

def tune_on_train_window(X: pd.DataFrame, y: pd.Series, make, grid: dict, *,
                         stop: int, inner_start: int) -> tuple[dict, pd.DataFrame]:
    """Pick hyperparameters with an inner rolling-origin backtest on rows < `stop`.

    For each candidate, refit at every inner origin in [inner_start, stop) and forecast
    one month ahead. Rows from `stop` onward -- the outer backtest -- are never seen.
    Returns the best parameters (lowest inner MAE) and the full grid table.
    """
    Xn, yn = X.to_numpy(float), y.to_numpy(float)
    rows = []
    for params in _grid(grid):
        errs = []
        for i in range(inner_start, stop):
            m = make(params)().fit(Xn[:i], yn[:i])
            errs.append(abs(float(m.predict(Xn[i:i + 1])[0]) - yn[i]))
        rows.append({**params, "inner_mae": float(np.mean(errs))})
    table = pd.DataFrame(rows).sort_values("inner_mae").reset_index(drop=True)
    best = {k: type(grid[k][0])(table.loc[0, k]) for k in grid}   # restore int / float
    return best, table


# ------------------------------------------------------------------ importance

def top_importance(model, columns, n: int = 8) -> pd.DataFrame:
    """Gain-based importance, normalised to sum to 1 (a rough guide, not causal)."""
    if isinstance(model, XGBRegressor):
        gain = model.get_booster().get_score(importance_type="total_gain")
        vals = np.array([gain.get(f"f{i}", 0.0) for i in range(len(columns))])
    else:
        vals = model.booster_.feature_importance(importance_type="gain").astype(float)
    vals = vals / vals.sum() if vals.sum() > 0 else vals
    return (pd.DataFrame({"feature": list(columns), "gain_share": vals})
            .sort_values("gain_share", ascending=False).head(n).reset_index(drop=True))
