"""XGBoost and LightGBM under the same honest backtest as run_analysis.py.

    python run_boosting.py

Same data, same features, same rolling-origin backtest and seasonal-naive benchmark.
Adds: library-default vs train-window-tuned XGBoost and LightGBM, what leakage is worth
for each, a ridge + LightGBM average, decision metrics, and gain importance.
Writes data/boosting_*.csv.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd

from src import boosting as B
from src import features as F
from src import generate as G
from src import leakage as L
from src import models as M

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

MIN_TRAIN = 84      # identical to run_analysis.py: first forecast after 7 years
INNER_START = 60    # tuning backtest: origins 60..83, all before the first outer forecast

fmt3 = lambda v: f"{v:8.3f}"


def matrices():
    """Rebuild the leaky and honest feature matrices exactly as run_analysis.py does."""
    raw = G.make_dataset()
    train_end = raw.index[MIN_TRAIN - 1]

    sel_leaky = L.select_lags(raw, G.EXTERNAL_COLS, train_end=None)
    map_leaky = {r.feature: int(r.selected_lag) for r in sel_leaky.itertuples()}
    XA, yA = F.xy(F.build_matrix(G.drop_oracle(raw), map_leaky,
                                 include_contemporaneous_internal=True,
                                 drop_raw_external=False))

    wm = F.add_segment_margins(G.apply_publication_delay(raw))
    map_honest = L.lag_map(L.select_lags(wm, G.DRIVER_COLS, train_end=train_end), minimum=1)
    XB, yB = F.xy(F.build_matrix(G.drop_oracle(wm), map_honest,
                                 include_contemporaneous_internal=False,
                                 drop_raw_external=True))
    return (XA, yA), (XB, yB)


def main() -> None:
    (XA, yA), (XB, yB) = matrices()
    print(f"honest matrix: {XB.shape[0]} months x {XB.shape[1]} features | "
          f"outer origins: {XB.shape[0] - MIN_TRAIN} | tuning origins: {MIN_TRAIN - INNER_START}")

    # ------------------------------------------------------------ 1. tune without peeking
    print("\n--- tuning on the training window only (inner backtest, rows < first forecast) ---")
    xgb_best, xgb_tab = B.tune_on_train_window(XB, yB, B.xgb_with, B.XGB_GRID,
                                               stop=MIN_TRAIN, inner_start=INNER_START)
    lgb_best, lgb_tab = B.tune_on_train_window(XB, yB, B.lgbm_with, B.LGBM_GRID,
                                               stop=MIN_TRAIN, inner_start=INNER_START)
    print("xgboost  best:", xgb_best, f"inner MAE {xgb_tab.inner_mae.min():.1f}")
    print("lightgbm best:", lgb_best, f"inner MAE {lgb_tab.inner_mae.min():.1f}")
    xgb_tab.to_csv(DATA / "boosting_tuning_xgb.csv", index=False)
    lgb_tab.to_csv(DATA / "boosting_tuning_lgbm.csv", index=False)

    models = {
        "ridge": M.ridge_model,
        "sklearn_gbm": M.gbm_model,
        "xgb_default": B.xgb_default,
        "xgb_tuned": B.xgb_with(xgb_best),
        "lgbm_default": B.lgbm_default,
        "lgbm_tuned": B.lgbm_with(lgb_best),
    }

    # ------------------------------------------------------------ 2. honest leaderboard
    resB = M.rolling_origin_backtest(XB, yB, min_train=MIN_TRAIN, models=models)
    pred = resB.predictions.copy()
    pred["ridge+lgbm_avg"] = (pred["ridge"] + pred["lgbm_tuned"]) / 2
    board = M.evaluate(pred)
    print("\n=== honest pipeline: leaderboard (MASE < 1 beats seasonal naive) ===")
    print(board.to_string(index=False, float_format=fmt3))
    board.to_csv(DATA / "boosting_metrics_honest.csv", index=False)

    # ------------------------------------------------------------ 3. what leakage is worth
    resA = M.rolling_origin_backtest(
        XA, yA, min_train=MIN_TRAIN,
        models={"xgb_tuned": B.xgb_with(xgb_best), "lgbm_tuned": B.lgbm_with(lgb_best)})
    a, b = resA.metrics.set_index("model"), board.set_index("model")
    leak = pd.DataFrame([{
        "model": m, "leaky_mae": a.loc[m, "mae"], "honest_mae": b.loc[m, "mae"],
        "leaky_mase": a.loc[m, "mase"], "honest_mase": b.loc[m, "mase"],
        "mae_understated_by_pct": 100 * (b.loc[m, "mae"] - a.loc[m, "mae"]) / b.loc[m, "mae"],
    } for m in ["xgb_tuned", "lgbm_tuned"]])
    print("\n--- what the leaks were worth (boosting) ---")
    print(leak.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    leak.to_csv(DATA / "boosting_leak_cost.csv", index=False)

    # ------------------------------------------------------------ 4. the decision
    ev = pd.DataFrame([M.threshold_events(pred, m)
                       for m in ["ridge", "xgb_tuned", "lgbm_tuned", "ridge+lgbm_avg",
                                 "seasonal_naive"]])
    print("\n--- decision metrics: 'build inventory next month?' ---")
    print(ev[["model", "n", "precision", "recall", "f1"]]
          .to_string(index=False, float_format=fmt3))
    ev.to_csv(DATA / "boosting_threshold_events.csv", index=False)

    # ------------------------------------------------------------ 5. what drives them
    Xn, yn = XB.to_numpy(float), yB.to_numpy(float)
    for name, ctor in [("xgb_tuned", B.xgb_with(xgb_best)), ("lgbm_tuned", B.lgbm_with(lgb_best))]:
        imp = B.top_importance(ctor().fit(Xn, yn), XB.columns, n=6)
        print(f"\n--- {name}: top features by gain share (fit on all months) ---")
        print(imp.to_string(index=False, float_format=fmt3))
        imp.to_csv(DATA / f"boosting_importance_{name}.csv", index=False)


if __name__ == "__main__":
    main()
