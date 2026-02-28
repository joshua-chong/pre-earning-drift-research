#!/usr/bin/env python3
# pip install numpy pandas matplotlib seaborn scipy scikit-learn yfinance xgboost lightgbm lxml

import warnings
warnings.filterwarnings("ignore")

import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from scipy import stats as sp_stats
from collections import defaultdict
import yfinance as yf

from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    classification_report, mean_squared_error, r2_score,
)
from sklearn.model_selection import TimeSeriesSplit

import xgboost as xgb
import lightgbm as lgb

np.random.seed(42)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SP500_TICKERS = [
    "AAPL","MSFT","GOOG","AMZN","META","NVDA","AVGO","CSCO","ADBE","CRM",
    "ORCL","INTC","AMD","TXN","QCOM","IBM","NOW","INTU","AMAT","MU",
    "JNJ","UNH","PFE","ABBV","MRK","TMO","ABT","LLY","BMY","AMGN",
    "GILD","MDT","ISRG","SYK","ZTS","JPM","BAC","WFC","GS","MS",
    "BLK","SCHW","AXP","C","USB","PNC","TFC","COF","CME","ICE",
    "TSLA","HD","NKE","MCD","SBUX","LOW","TJX","BKNG","MAR","YUM",
    "PG","KO","PEP","WMT","COST","CL","MDLZ","MO","PM","KHC",
    "HON","UPS","BA","CAT","GE","MMM","LMT","RTX","DE","UNP",
    "XOM","CVX","COP","SLB","EOG","NEE","DUK","SO","D","AEP",
    "AMT","PLD","CCI","EQIX","SPG","LIN","APD","ECL","DIS","NFLX",
]

MEGA_CAPS = {"AAPL","MSFT","GOOG","AMZN","META","NVDA","TSLA","LLY","UNH","JPM","WMT","AVGO"}

# Sector mapping for relative strength calculation
SECTOR_MAP = {
    **{t: "XLK" for t in ["AAPL","MSFT","GOOG","AMZN","META","NVDA","AVGO","CSCO","ADBE","CRM","ORCL","INTC","AMD","TXN","QCOM","IBM","NOW","INTU","AMAT","MU"]},
    **{t: "XLV" for t in ["JNJ","UNH","PFE","ABBV","MRK","TMO","ABT","LLY","BMY","AMGN","GILD","MDT","ISRG","SYK","ZTS"]},
    **{t: "XLF" for t in ["JPM","BAC","WFC","GS","MS","BLK","SCHW","AXP","C","USB","PNC","TFC","COF","CME","ICE"]},
    **{t: "XLY" for t in ["TSLA","HD","NKE","MCD","SBUX","LOW","TJX","BKNG","MAR","YUM"]},
    **{t: "XLP" for t in ["PG","KO","PEP","WMT","COST","CL","MDLZ","MO","PM","KHC"]},
    **{t: "XLI" for t in ["HON","UPS","BA","CAT","GE","MMM","LMT","RTX","DE","UNP"]},
    **{t: "XLE" for t in ["XOM","CVX","COP","SLB","EOG"]},
    **{t: "XLU" for t in ["NEE","DUK","SO","D","AEP"]},
    **{t: "XLRE" for t in ["AMT","PLD","CCI","EQIX","SPG"]},
    **{t: "XLC" for t in ["LIN","APD","ECL","DIS","NFLX"]},
}

# Market cap buckets (log scale, simulated)
CAP_BUCKETS = {
    **{t: "mega" for t in MEGA_CAPS},
    **{t: "large" for t in set(SP500_TICKERS) - MEGA_CAPS},
}

HORIZONS = [5, 10, 20]
TRAIN_END = "2021-12-31"
TEST_START = "2022-01-01"
COVID_START = "2020-02-01"
COVID_END = "2020-06-30"
TRANSACTION_COST_BPS = 10  # 10bps per trade
RANDOM_STATE = 42
ALPHA_VANTAGE_CSV = "alpha_earnings_sue_filtered.csv"  # EPS + SUE from Alpha Vantage

# ==============================================================================
# FEATURE DEFINITIONS
# ==============================================================================

ALL_FEATURES = [
    "ret_5d_pre",
    "ret_10d_pre",
    "ret_20d_pre",
    "pre_earn_vol_20d",
    "volume_ratio",
    "earnings_vol_spike",
    "log_mcap",
    "rolling_beta_60d",
    "sector_rs_20d",
    "eps_surprise",
    "sue",
    "lagged_surprise",
    "interaction_surprise_momentum",
    "interaction_surprise_vol",
]

FEATURE_DESCRIPTIONS = {
    "ret_5d_pre": "5-Day Pre-Earnings Return",
    "ret_20d_pre": "20-Day Pre-Earnings Return",
    "abnormal_ret_5d": "5-Day Abnormal Return vs SPY",
    "volume_ratio": "Volume Ratio (5d / 60d)",
    "eps_surprise": "EPS Surprise (%)",
    "sue": "Standardized Unexpected Earnings (SUE)",
    "log_mcap": "Log Market Cap",
    "earnings_vol_spike": "Earnings-Day Volume Spike",
    "pre_earn_vol_20d": "20-Day Pre-Earnings Volatility",
    "interaction_surprise_momentum": "Surprise × Momentum",
    "interaction_surprise_vol": "Surprise × Volatility",
    "lagged_surprise": "Lagged Quarter Surprise",
    "sector_rs_20d": "20-Day Sector Relative Strength",
    "rolling_beta_60d": "60-Day Rolling Beta vs SPY",
}

FEATURE_INTUITIONS = {
    "ret_5d_pre": "Short-term momentum captures pre-earnings drift. Chan et al. (1996) shows stocks trending up often continue post-announcement.",
    "ret_20d_pre": "Medium-term momentum signal. Jegadeesh & Titman (1993) document 3-12 month winner persistence.",
    "abnormal_ret_5d": "Market-adjusted return isolates stock-specific alpha from systematic β exposure.",
    "volume_ratio": "Elevated pre-earnings volume signals informed trading or hedging activity. (Chordia & Swaminathan 2000)",
    "eps_surprise": "Raw earnings surprise. Ball & Brown (1968) documented post-earnings drift as the core anomaly.",
    "sue": "Bernard & Thomas (1989) standardized surprise by historical forecast error volatility — stronger predictor than raw surprise.",
    "log_mcap": "Size factor: smaller firms exhibit stronger PEAD due to less analyst coverage and slower information diffusion.",
    "earnings_vol_spike": "Abnormal volume on earnings day indicates market disagreement and information content.",
    "pre_earn_vol_20d": "Pre-earnings volatility captures uncertainty. High-vol stocks have more extreme post-earnings moves.",
    "interaction_surprise_momentum": "Surprise combined with momentum: positive surprise ON momentum stock amplifies drift.",
    "interaction_surprise_vol": "Surprise in high-volatility regimes may produce larger abnormal returns or reversals.",
    "lagged_surprise": "Surprise persistence — firms that beat last quarter may beat again (earnings momentum).",
    "sector_rs_20d": "Relative performance vs sector isolates stock-level outperformance from sector rotations.",
    "rolling_beta_60d": "Market sensitivity. High-beta stocks respond more strongly to market-wide earnings surprises.",
}


# ==============================================================================
# PLOT STYLING
# ==============================================================================

def set_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "#0a0e17", "axes.facecolor": "#0f1420",
        "axes.edgecolor": "#2a3a5c", "axes.labelcolor": "#c8d6e5",
        "axes.titlesize": 13, "axes.labelsize": 10,
        "xtick.color": "#8395a7", "ytick.color": "#8395a7",
        "text.color": "#c8d6e5", "grid.color": "#1a2744", "grid.alpha": 0.6,
        "legend.facecolor": "#0f1420", "legend.edgecolor": "#2a3a5c",
        "font.family": "sans-serif",
    })

set_plot_style()
C_AMBER = "#f0b429"; C_GREEN = "#0fbf6e"; C_RED = "#e74c3c"
C_BLUE = "#3498db"; C_PURPLE = "#9b59b6"; C_CYAN = "#00d2d3"


# ==============================================================================
# 1. SYNTHETIC DATA GENERATION
#    Calibrated to empirical financial distributions.
#    Replace with real yfinance data when running locally.
# ==============================================================================

def generate_real_dataset(tickers, start="2014-01-01", end="2024-12-31"):
    print("[DATA] Downloading real price + earnings data from yfinance...")
    records = []

    # -------- SPY --------
    spy_data = yf.download("SPY", start=start, end=end, progress=False)
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_data.columns = spy_data.columns.get_level_values(0)

    spy_data.index = pd.to_datetime(spy_data.index).tz_localize(None)
    spy_data["return"] = spy_data["Close"].pct_change()

    # -------- Sector ETF cache (download once per ETF) --------
    unique_sector_etfs = set(SECTOR_MAP.values())
    sector_cache = {}

    for etf in unique_sector_etfs:
        try:
            data = yf.download(etf, start=start, end=end, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.index = pd.to_datetime(data.index).tz_localize(None)
            data["ret_20d"] = data["Close"].pct_change(20)
            sector_cache[etf] = data
        except:
            sector_cache[etf] = None

    # -------- Loop through tickers --------
    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] Processing {ticker}...")
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            shares_out = info.get("sharesOutstanding", None)

            price = stock.history(start=start, end=end, auto_adjust=True)
            if price.empty:
                continue

            price.index = pd.to_datetime(price.index).tz_localize(None)

            # -------- Feature engineering --------
            price["return"] = price["Close"].pct_change()
            price["ret_5d"] = price["Close"].pct_change(5)
            price["ret_10d"] = price["Close"].pct_change(10)
            price["ret_20d"] = price["Close"].pct_change(20)

            price["vol_20d"] = price["return"].rolling(20).std()
            price["volume_5d"] = price["Volume"].rolling(5).mean()
            price["volume_60d"] = price["Volume"].rolling(60).mean()
            price["volume_ratio"] = price["volume_5d"] / price["volume_60d"]

            # -------- Rolling beta (60d) --------
            merged = price[["return"]].merge(
                spy_data[["return"]],
                left_index=True,
                right_index=True,
                how="left",
                suffixes=("_stock", "_spy")
            )
            cov = merged["return_stock"].rolling(60).cov(merged["return_spy"])
            var = merged["return_spy"].rolling(60).var()
            price["rolling_beta_60d"] = cov / var

            # -------- Earnings --------
            earnings = stock.get_earnings_dates(limit=40)
            if earnings is None or len(earnings) == 0:
                continue

            earnings.index = pd.to_datetime(earnings.index).tz_localize(None)

            sector_etf = SECTOR_MAP.get(ticker, None)
            sector_data = sector_cache.get(sector_etf, None)

            for dt in earnings.index:

                # Align to trading day
                if dt not in price.index:
                    future_dates = price.index[price.index >= dt]
                    if len(future_dates) == 0:
                        continue
                    dt = future_dates[0]

                if dt not in spy_data.index:
                    continue

                idx = price.index.get_loc(dt)
                spy_idx = spy_data.index.get_loc(dt)

                # History / forward bounds
                if idx < 60 or idx + 20 >= len(price):
                    continue
                if spy_idx + 20 >= len(spy_data):
                    continue

                try:
                    # -------- log market cap --------
                    if shares_out is not None:
                        mcap = shares_out * price["Close"].iloc[idx]
                        log_mcap = np.log(mcap) if mcap > 0 else np.nan
                    else:
                        log_mcap = np.nan

                    # -------- Sector relative strength --------
                    if sector_data is not None and dt in sector_data.index:
                        sector_ret_20d = sector_data.loc[dt, "ret_20d"]
                        sector_rs_20d = price["ret_20d"].iloc[idx] - sector_ret_20d
                    else:
                        sector_rs_20d = np.nan

                    # -------- Pre features --------
                    ret_5d_pre = price["ret_5d"].iloc[idx]
                    ret_10d_pre = price["ret_10d"].iloc[idx]
                    ret_20d_pre = price["ret_20d"].iloc[idx]
                    vol_20d = price["vol_20d"].iloc[idx]
                    earnings_vol_spike = (
                        price["Volume"].iloc[idx] /
                        price["volume_60d"].iloc[idx]
                    )
                    rolling_beta = price["rolling_beta_60d"].iloc[idx]

                    # -------- Forward returns --------
                    ret_5d_post = (
                        price["Close"].iloc[idx+5] /
                        price["Close"].iloc[idx] - 1
                    )
                    ret_10d_post = (
                        price["Close"].iloc[idx+10] /
                        price["Close"].iloc[idx] - 1
                    )
                    ret_20d_post = (
                        price["Close"].iloc[idx+20] /
                        price["Close"].iloc[idx] - 1
                    )

                    spy_5d = (
                        spy_data["Close"].iloc[spy_idx+5] /
                        spy_data["Close"].iloc[spy_idx] - 1
                    )
                    spy_10d = (
                        spy_data["Close"].iloc[spy_idx+10] /
                        spy_data["Close"].iloc[spy_idx] - 1
                    )
                    spy_20d = (
                        spy_data["Close"].iloc[spy_idx+20] /
                        spy_data["Close"].iloc[spy_idx] - 1
                    )

                    abnormal_5d = ret_5d_post - spy_5d
                    abnormal_10d = ret_10d_post - spy_10d
                    abnormal_20d = ret_20d_post - spy_20d

                    # -------- Safety filter --------
                    if not np.isfinite([
                        ret_5d_pre,
                        ret_10d_pre,
                        ret_20d_pre,
                        vol_20d,
                        earnings_vol_spike,
                        abnormal_5d,
                        rolling_beta
                    ]).all():
                        continue

                    records.append({
                        "ticker": ticker,
                        "earnings_date": dt,

                        # Features
                        "ret_5d_pre": ret_5d_pre,
                        "ret_10d_pre": ret_10d_pre,
                        "ret_20d_pre": ret_20d_pre,
                        "pre_earn_vol_20d": vol_20d,
                        "volume_ratio": price["volume_ratio"].iloc[idx],
                        "earnings_vol_spike": earnings_vol_spike,
                        "log_mcap": log_mcap,
                        "rolling_beta_60d": rolling_beta,
                        "sector_rs_20d": sector_rs_20d,

                        # Targets
                        "abnormal_ret_5d_post": abnormal_5d,
                        "abnormal_ret_10d_post": abnormal_10d,
                        "abnormal_ret_20d_post": abnormal_20d,

                        "target_5d": int(abnormal_5d > 0),
                        "target_10d": int(abnormal_10d > 0),
                        "target_20d": int(abnormal_20d > 0),
                    })

                except Exception as e:
                    print(f"[ERROR] {ticker} {dt}: {e}")
                    continue

        except Exception as e:
            print(f"[WARN] {ticker} failed: {e}")
            continue

    df = pd.DataFrame(records)

    if df.empty:
        print("[ERROR] No earnings events collected.")
        return pd.DataFrame()

    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    df = df.sort_values("earnings_date").reset_index(drop=True)

    print(f"[DATA] Final dataset: {len(df)} events")
    return df


def merge_alpha_vantage_eps(df: pd.DataFrame, csv_path: str) -> pd.DataFrame:
    """
    Merge EPS surprise and SUE from Alpha Vantage earnings data to existing dataset.
    """
    print(f"[EPS] Loading Alpha Vantage EPS/SUE data from {csv_path}...")

    av = pd.read_csv(csv_path, parse_dates=["earnings_date"])

    # Rename Alpha Vantage columns to our feature names
    av = av.rename(columns={
        "surprisePercentage": "eps_surprise",
    })

    # Keep only the columns we need for the merge
    av_merge = av[["ticker", "earnings_date", "eps_surprise", "sue"]].copy()

    # Normalise dates to midnight for clean merge
    av_merge["earnings_date"] = av_merge["earnings_date"].dt.normalize()
    df["earnings_date"] = pd.to_datetime(df["earnings_date"]).dt.normalize()

    pre_len = len(df)

    # ---------- Merge: try exact date first, then fuzzy (±3 days) ----------
    df = df.merge(av_merge, on=["ticker", "earnings_date"], how="left")
    missing_mask = df["eps_surprise"].isna()
    n_missing = missing_mask.sum()

    if n_missing > 0:
        print(f"[EPS] {n_missing}/{len(df)} events unmatched on exact date — trying ±3-day fuzzy merge...")
        df_missing = df.loc[missing_mask].drop(columns=["eps_surprise", "sue"]).copy()

        # Cross-merge on ticker only, then filter by date proximity
        fuzzy = df_missing[["ticker", "earnings_date"]].merge(
            av_merge, on="ticker", suffixes=("_yf", "_av"),
        )
        fuzzy["date_diff"] = (fuzzy["earnings_date_yf"] - fuzzy["earnings_date_av"]).dt.days.abs()
        fuzzy = fuzzy[fuzzy["date_diff"] <= 3]

        # Keep closest match per yfinance event
        fuzzy = fuzzy.sort_values("date_diff").drop_duplicates(
            subset=["ticker", "earnings_date_yf"], keep="first"
        )

        fuzzy_map = fuzzy.set_index(["ticker", "earnings_date_yf"])[["eps_surprise", "sue"]]

        for idx in df.loc[missing_mask].index:
            key = (df.loc[idx, "ticker"], df.loc[idx, "earnings_date"])
            if key in fuzzy_map.index:
                df.loc[idx, "eps_surprise"] = fuzzy_map.loc[key, "eps_surprise"]
                df.loc[idx, "sue"] = fuzzy_map.loc[key, "sue"]

        n_still_missing = df["eps_surprise"].isna().sum()
        print(f"[EPS] After fuzzy merge: {n_still_missing}/{len(df)} events still missing EPS data")

    # Fill remaining NaNs with 0 (neutral surprise assumption)
    df["eps_surprise"] = df["eps_surprise"].fillna(0.0)
    df["sue"] = df["sue"].fillna(0.0)

    # Lagged surprise: previous quarter's eps_surprise for same ticker
    df = df.sort_values(["ticker", "earnings_date"])
    df["lagged_surprise"] = df.groupby("ticker")["eps_surprise"].shift(1)
    df["lagged_surprise"] = df["lagged_surprise"].fillna(0.0)

    # Interaction: surprise × momentum
    df["interaction_surprise_momentum"] = df["eps_surprise"] * df["ret_5d_pre"]

    # Interaction: surprise × volatility
    df["interaction_surprise_vol"] = df["eps_surprise"] * df["pre_earn_vol_20d"]

    # Re-sort by date
    df = df.sort_values("earnings_date").reset_index(drop=True)

    matched = (df["eps_surprise"] != 0).sum()
    print(f"[EPS] Merge complete: {matched}/{len(df)} events have non-zero EPS surprise")
    print(f"[EPS] Features added: eps_surprise, sue, lagged_surprise, "
          f"interaction_surprise_momentum, interaction_surprise_vol")

    return df


# ==============================================================================
# 2. TIME-SERIES CROSS-VALIDATION
# ==============================================================================

def expanding_window_split(
    df: pd.DataFrame,
    n_splits: int = 4,
    min_train_years: int = 3,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Expanding window time-series split.

    Each fold expands the training window while keeping a fixed-size test window.
    This prevents look-ahead bias and mimics real deployment.

    Example with 2015-2024 data, 4 splits:
        Fold 1: Train 2015-2018, Test 2019
        Fold 2: Train 2015-2019, Test 2020
        Fold 3: Train 2015-2021, Test 2022
        Fold 4: Train 2015-2022, Test 2023-2024
    """
    df = df.sort_values("earnings_date")
    years = sorted(df["earnings_date"].dt.year.unique())

    splits = []
    test_start_years = years[min_train_years:]

    # Distribute test years across n_splits
    if len(test_start_years) <= n_splits:
        fold_boundaries = test_start_years
    else:
        step = max(1, len(test_start_years) // n_splits)
        fold_boundaries = test_start_years[::step][:n_splits]

    for test_year in fold_boundaries:
        train = df[df["earnings_date"].dt.year < test_year]
        test = df[df["earnings_date"].dt.year == test_year]
        if len(train) > 100 and len(test) > 30:
            splits.append((train, test))

    print(f"[CV] Created {len(splits)} expanding-window folds")
    for i, (tr, te) in enumerate(splits):
        print(f"  Fold {i+1}: Train {tr['earnings_date'].dt.year.min()}-{tr['earnings_date'].dt.year.max()} "
              f"({len(tr)}) → Test {te['earnings_date'].dt.year.min()} ({len(te)})")

    return splits


# ==============================================================================
# 3. MODEL TRAINING ENGINE
# ==============================================================================

def train_models_for_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    features: List[str],
) -> Dict[str, Any]:
    """
    Train classification + regression models for a single horizon.

    Models:
    - Classification: XGBoost, LightGBM, Regularized LR, GBT
    - Regression: XGBoost, LightGBM, Ridge

    Returns metrics, predictions, and feature importances.
    """
    target_cls = f"target_{horizon}d"
    target_reg = f"abnormal_ret_{horizon}d_post"

    X_train = train[features].values.astype(np.float64)
    y_train_cls = train[target_cls].values
    y_train_reg = train[target_reg].values
    X_test = test[features].values.astype(np.float64)
    y_test_cls = test[target_cls].values
    y_test_reg = test[target_reg].values

    # Clean NaN/Inf
    for arr in [X_train, X_test]:
        arr[~np.isfinite(arr)] = 0

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {"horizon": horizon, "n_train": len(train), "n_test": len(test)}
    results["classification"] = {}
    results["regression"] = {}

    # ========== CLASSIFICATION MODELS ==========

    cls_models = {
        "xgboost": xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, verbosity=0, eval_metric="logloss",
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, verbosity=-1,
        ),
        "logistic_l2": LogisticRegression(
            C=0.5, max_iter=2000, random_state=RANDOM_STATE,
            solver="lbfgs", penalty="l2",
        ),
        "gbt": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=RANDOM_STATE,
        ),
    }

    for name, model in cls_models.items():
        try:
            if name in ["logistic_l2"]:
                model.fit(X_train_s, y_train_cls)
                pred = model.predict(X_test_s)
                prob = model.predict_proba(X_test_s)[:, 1]
            else:
                model.fit(X_train, y_train_cls)
                pred = model.predict(X_test)
                prob = model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test_cls, pred)
            auc = roc_auc_score(y_test_cls, prob)
            cm = confusion_matrix(y_test_cls, pred).tolist()

            # Feature importance
            if hasattr(model, "feature_importances_"):
                fi = dict(zip(features, model.feature_importances_.tolist()))
            elif hasattr(model, "coef_"):
                fi = dict(zip(features, np.abs(model.coef_[0]).tolist()))
            else:
                fi = {}

            results["classification"][name] = {
                "accuracy": float(acc),
                "auc": float(auc),
                "confusion_matrix": cm,
                "feature_importance": fi,
                "predictions": prob.tolist(),
            }
        except Exception as e:
            print(f"    [WARN] {name} classification failed: {e}")
            results["classification"][name] = {"accuracy": 0.5, "auc": 0.5, "error": str(e)}

    # ========== REGRESSION MODELS ==========

    reg_models = {
        "xgboost_reg": xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, verbosity=0,
        ),
        "lightgbm_reg": lgb.LGBMRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, verbosity=-1,
        ),
        "ridge": Ridge(alpha=1.0),
    }

    for name, model in reg_models.items():
        try:
            if name == "ridge":
                model.fit(X_train_s, y_train_reg)
                pred_reg = model.predict(X_test_s)
            else:
                model.fit(X_train, y_train_reg)
                pred_reg = model.predict(X_test)

            mse = mean_squared_error(y_test_reg, pred_reg)
            r2 = r2_score(y_test_reg, pred_reg)

            # Information Coefficient = Spearman rank correlation
            ic, ic_pval = sp_stats.spearmanr(pred_reg, y_test_reg)

            if hasattr(model, "feature_importances_"):
                fi = dict(zip(features, model.feature_importances_.tolist()))
            elif hasattr(model, "coef_"):
                fi = dict(zip(features, np.abs(model.coef_).tolist()))
            else:
                fi = {}

            results["regression"][name] = {
                "mse": float(mse),
                "r2": float(r2),
                "ic": float(ic),
                "ic_pval": float(ic_pval),
                "feature_importance": fi,
                "predictions": pred_reg.tolist(),
            }
        except Exception as e:
            print(f"    [WARN] {name} regression failed: {e}")

    # ========== IC & ACTUAL VALUES for downstream analysis ==========
    results["y_test_cls"] = y_test_cls.tolist()
    results["y_test_reg"] = y_test_reg.tolist()
    results["test_dates"] = test["earnings_date"].dt.strftime("%Y-%m-%d").tolist()
    results["test_tickers"] = test["ticker"].tolist()

    return results


# ==============================================================================
# 4. INFORMATION COEFFICIENT ANALYSIS
# ==============================================================================

def compute_ic_time_series(
    df: pd.DataFrame,
    features: List[str],
    horizons: List[int],
    window: str = "Q",
) -> Dict:
    """
    Compute rolling IC (Spearman rank correlation) between each feature
    and future abnormal returns, aggregated by quarter.

    IC is the gold standard metric in quantitative finance for evaluating
    signal quality. An IC of 0.05 is considered good; 0.10 is exceptional.
    """
    print("[IC] Computing Information Coefficient time series...")

    ic_results = {}

    for h in horizons:
        target = f"abnormal_ret_{h}d_post"
        ic_by_quarter = {}

        # Group by quarter
        df_sorted = df.sort_values("earnings_date")
        df_sorted["quarter"] = df_sorted["earnings_date"].dt.to_period("Q").astype(str)

        for quarter, group in df_sorted.groupby("quarter"):
            if len(group) < 20:
                continue
            quarter_ics = {}
            for feat in features:
                vals = group[[feat, target]].dropna()
                if len(vals) > 10:
                    corr, _ = sp_stats.spearmanr(vals[feat], vals[target])
                    quarter_ics[feat] = float(corr) if np.isfinite(corr) else 0.0
            ic_by_quarter[quarter] = quarter_ics

        ic_results[f"{h}d"] = ic_by_quarter

    # Summary statistics
    ic_summary = {}
    for h in horizons:
        key = f"{h}d"
        if ic_results[key]:
            all_quarters = list(ic_results[key].values())
            summary = {}
            for feat in features:
                feat_ics = [q.get(feat, 0) for q in all_quarters if feat in q]
                if feat_ics:
                    summary[feat] = {
                        "mean_ic": float(np.mean(feat_ics)),
                        "std_ic": float(np.std(feat_ics)),
                        "ic_ir": float(np.mean(feat_ics) / max(np.std(feat_ics), 1e-8)),
                        "pct_positive": float(np.mean([1 for x in feat_ics if x > 0])),
                        "t_stat": float(np.mean(feat_ics) / max(np.std(feat_ics) / np.sqrt(len(feat_ics)), 1e-8)),
                    }
            ic_summary[key] = summary

    return {"time_series": ic_results, "summary": ic_summary}


# ==============================================================================
# 5. TRADING SIMULATION
# ==============================================================================

def simulate_long_short_strategy(
    df_test: pd.DataFrame,
    predictions: np.ndarray,
    horizon: int,
    cost_bps: float = TRANSACTION_COST_BPS,
    threshold: float = 0.5,
) -> Dict:
    """
    Simulate a long-short strategy:
      - LONG top quintile (highest predicted probability)
      - SHORT bottom quintile
      - Rebalance at each earnings event cluster

    Includes:
      - Transaction costs (10bps per trade)
      - Sharpe ratio
      - Max drawdown
      - Hit rate
      - Cumulative PnL
    """
    target_ret = f"abnormal_ret_{horizon}d_post"

    df_sim = df_test.copy()
    df_sim["prediction"] = predictions
    df_sim["actual_return"] = df_sim[target_ret]

    # Group by quarter for portfolio construction
    df_sim["quarter"] = df_sim["earnings_date"].dt.to_period("Q").astype(str)

    quarterly_returns = []
    cumulative_pnl = []
    running_pnl = 0
    n_trades = 0

    for quarter, group in df_sim.groupby("quarter"):
        if len(group) < 10:
            continue

        # Quintile assignment
        group = group.copy()
        group["quintile"] = pd.qcut(group["prediction"], 5, labels=False, duplicates="drop")

        # Long top quintile, short bottom quintile
        longs = group[group["quintile"] == 4]
        shorts = group[group["quintile"] == 0]

        if len(longs) == 0 or len(shorts) == 0:
            continue

        # Equal-weight portfolio returns
        long_ret = longs["actual_return"].mean()
        short_ret = shorts["actual_return"].mean()

        # Long-short return
        ls_ret = long_ret - short_ret

        # Transaction costs: cost per leg × 2 (long + short) × turnover
        n_positions = len(longs) + len(shorts)
        tc = cost_bps / 10000 * 2  # round-trip cost per trade
        net_ret = ls_ret - tc

        quarterly_returns.append({
            "quarter": quarter,
            "gross_return": float(ls_ret),
            "net_return": float(net_ret),
            "long_return": float(long_ret),
            "short_return": float(short_ret),
            "n_longs": len(longs),
            "n_shorts": len(shorts),
            "long_hit_rate": float((longs["actual_return"] > 0).mean()),
            "short_hit_rate": float((shorts["actual_return"] < 0).mean()),
        })

        running_pnl += net_ret
        cumulative_pnl.append({"quarter": quarter, "cumulative_pnl": float(running_pnl)})
        n_trades += n_positions

    if not quarterly_returns:
        return {"error": "Insufficient data for simulation"}

    # Strategy metrics
    returns_series = [r["net_return"] for r in quarterly_returns]
    gross_returns = [r["gross_return"] for r in quarterly_returns]

    # Annualize (4 quarters per year)
    mean_qtr = np.mean(returns_series)
    std_qtr = np.std(returns_series) if len(returns_series) > 1 else 1e-8
    sharpe = (mean_qtr / max(std_qtr, 1e-8)) * np.sqrt(4)  # annualized

    # Max drawdown
    cum = np.cumsum(returns_series)
    peak = np.maximum.accumulate(cum)
    drawdown = cum - peak
    max_dd = float(np.min(drawdown)) if len(drawdown) > 0 else 0

    # Hit rate
    hit_rate = np.mean([1 for r in returns_series if r > 0])

    return {
        "sharpe_ratio": float(sharpe),
        "annualized_return": float(mean_qtr * 4),
        "annualized_vol": float(std_qtr * np.sqrt(4)),
        "max_drawdown": max_dd,
        "hit_rate": float(hit_rate),
        "total_trades": n_trades,
        "total_transaction_costs_bps": float(cost_bps * 2),
        "quarterly_returns": quarterly_returns,
        "cumulative_pnl": cumulative_pnl,
        "gross_sharpe": float((np.mean(gross_returns) / max(np.std(gross_returns), 1e-8)) * np.sqrt(4)),
    }


def threshold_optimization(
    y_test: np.ndarray,
    predictions: np.ndarray,
    actual_returns: np.ndarray,
    cost_bps: float = TRANSACTION_COST_BPS,
) -> Dict:
    """
    Optimize prediction probability threshold.

    Instead of fixed 0.5, test thresholds from 0.45 to 0.70.
    A higher threshold means trading only when the model is more confident,
    which reduces turnover but may improve net returns.
    """
    thresholds = np.arange(0.45, 0.71, 0.05)
    results = []

    for thresh in thresholds:
        long_mask = predictions > thresh
        short_mask = predictions < (1 - thresh)

        if long_mask.sum() < 5 or short_mask.sum() < 5:
            continue

        long_ret = actual_returns[long_mask].mean()
        short_ret = actual_returns[short_mask].mean()
        ls_ret = long_ret - short_ret

        tc = cost_bps / 10000 * 2
        net_ret = ls_ret - tc

        n_trades = long_mask.sum() + short_mask.sum()
        coverage = n_trades / len(predictions)

        # Hit rates
        long_hits = (actual_returns[long_mask] > 0).mean() if long_mask.sum() > 0 else 0
        short_hits = (actual_returns[short_mask] < 0).mean() if short_mask.sum() > 0 else 0

        results.append({
            "threshold": float(thresh),
            "net_return": float(net_ret),
            "gross_return": float(ls_ret),
            "n_trades": int(n_trades),
            "coverage": float(coverage),
            "long_hit_rate": float(long_hits),
            "short_hit_rate": float(short_hits),
        })

    return {"thresholds": results}


# ==============================================================================
# 6. ROBUSTNESS CHECKS
# ==============================================================================

def run_robustness_checks(
    df: pd.DataFrame,
    features: List[str],
    best_horizon: int,
) -> Dict:
    """
    Comprehensive robustness analysis:
    1. Exclude mega-caps
    2. Bull vs bear regime
    3. Remove COVID period
    4. Feature importance stability over time
    """
    print("[ROBUSTNESS] Running robustness checks...")
    results = {}

    target_cls = f"target_{best_horizon}d"

    # --- 1. Mega-cap exclusion ---
    df_no_mega = df[~df["is_mega"]].copy()
    train_nm = df_no_mega[df_no_mega["earnings_date"] <= TRAIN_END]
    test_nm = df_no_mega[df_no_mega["earnings_date"] >= TEST_START]

    if len(train_nm) > 100 and len(test_nm) > 30:
        r = train_models_for_horizon(train_nm, test_nm, best_horizon, features)
        results["ex_mega_cap"] = {
            model: {"accuracy": v.get("accuracy", 0), "auc": v.get("auc", 0)}
            for model, v in r["classification"].items()
        }
        results["ex_mega_cap"]["n_train"] = len(train_nm)
        results["ex_mega_cap"]["n_test"] = len(test_nm)
    print("  ✓ Mega-cap exclusion complete")

    # --- 2. Regime analysis ---
    regime_results = {}
    for regime in ["bull", "bear", "covid"]:
        df_regime = df[df["regime"] == regime]
        if len(df_regime) < 50:
            continue

        # Use simple train/test for each regime
        target_ret = f"abnormal_ret_{best_horizon}d_post"
        regime_results[regime] = {
            "n_events": len(df_regime),
            "mean_abnormal_return": float(df_regime[target_ret].mean()),
            "std_abnormal_return": float(df_regime[target_ret].std()),
            "pct_positive": float((df_regime[target_ret] > 0).mean()),
            "mean_eps_surprise": float(df_regime["eps_surprise"].mean()),
        }
    results["regime_analysis"] = regime_results
    print("  ✓ Regime analysis complete")

    # --- 3. COVID exclusion ---
    df_no_covid = df[df["regime"] != "covid"].copy()
    train_nc = df_no_covid[df_no_covid["earnings_date"] <= TRAIN_END]
    test_nc = df_no_covid[df_no_covid["earnings_date"] >= TEST_START]

    if len(train_nc) > 100 and len(test_nc) > 30:
        r = train_models_for_horizon(train_nc, test_nc, best_horizon, features)
        results["ex_covid"] = {
            model: {"accuracy": v.get("accuracy", 0), "auc": v.get("auc", 0)}
            for model, v in r["classification"].items()
        }
    print("  ✓ COVID exclusion complete")

    # --- 4. Feature importance stability ---
    df_sorted = df.sort_values("earnings_date")
    yearly_importance = {}

    for year in sorted(df_sorted["earnings_date"].dt.year.unique()):
        if year < 2017:  # need min training data
            continue
        train_y = df_sorted[df_sorted["earnings_date"].dt.year < year]
        test_y = df_sorted[df_sorted["earnings_date"].dt.year == year]

        if len(train_y) < 100 or len(test_y) < 30:
            continue

        X_tr = train_y[features].values.astype(np.float64)
        y_tr = train_y[target_cls].values
        X_tr[~np.isfinite(X_tr)] = 0

        try:
            model = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                random_state=RANDOM_STATE, verbosity=0,
            )
            model.fit(X_tr, y_tr)
            fi = dict(zip(features, model.feature_importances_.tolist()))
            yearly_importance[str(year)] = fi
        except:
            pass

    results["feature_stability"] = yearly_importance
    print("  ✓ Feature stability analysis complete")

    return results


# ==============================================================================
# 7. SURPRISE BUCKETING (ENHANCED)
# ==============================================================================

def enhanced_surprise_bucketing(df: pd.DataFrame, horizons: List[int]) -> Dict:
    """
    Multi-horizon surprise bucketing with conditional hit rates.
    """
    print("[ANALYSIS] Enhanced surprise-bucketing across horizons...")
    results = {}

    for h in horizons:
        target = f"abnormal_ret_{h}d_post"
        df_a = df.copy()
        df_a["quintile"] = pd.qcut(df_a["eps_surprise"], 5,
            labels=["Q1 (Most Neg)", "Q2", "Q3", "Q4", "Q5 (Most Pos)"])

        stats = df_a.groupby("quintile", observed=True).agg(
            avg_return=(target, "mean"),
            median_return=(target, "median"),
            count=(target, "count"),
            std=(target, "std"),
            pct_positive=(target, lambda x: (x > 0).mean()),
        ).reset_index()

        stats["se"] = stats["std"] / np.sqrt(stats["count"])
        stats["t_stat"] = stats["avg_return"] / stats["se"]

        quintile_list = []
        for _, row in stats.iterrows():
            quintile_list.append({
                "quintile": str(row["quintile"]),
                "avg_return": round(float(row["avg_return"]), 6),
                "median_return": round(float(row["median_return"]), 6),
                "count": int(row["count"]),
                "std": round(float(row["std"]), 6),
                "pct_positive": round(float(row["pct_positive"]), 4),
                "t_stat": round(float(row["t_stat"]), 4),
            })

        # Conditional hit rate for large surprises (top/bottom 10%)
        large_pos = df_a["eps_surprise"] > df_a["eps_surprise"].quantile(0.9)
        large_neg = df_a["eps_surprise"] < df_a["eps_surprise"].quantile(0.1)

        conditional = {
            "large_positive_surprise": {
                "n": int(large_pos.sum()),
                "mean_return": float(df_a.loc[large_pos, target].mean()),
                "hit_rate": float((df_a.loc[large_pos, target] > 0).mean()),
            },
            "large_negative_surprise": {
                "n": int(large_neg.sum()),
                "mean_return": float(df_a.loc[large_neg, target].mean()),
                "hit_rate": float((df_a.loc[large_neg, target] < 0).mean()),
            },
        }

        results[f"{h}d"] = {"quintiles": quintile_list, "conditional": conditional}

    return results


# ==============================================================================
# 8. VISUALIZATION
# ==============================================================================

def plot_ic_heatmap(ic_summary: Dict, save_path: str):
    """IC heatmap across features and horizons."""
    fig, ax = plt.subplots(figsize=(14, 8))

    horizons_keys = sorted(ic_summary.keys())
    features_in_summary = list(next(iter(ic_summary.values())).keys()) if ic_summary else []

    if not features_in_summary:
        return

    data = []
    labels_y = [FEATURE_DESCRIPTIONS.get(f, f) for f in features_in_summary]
    labels_x = horizons_keys

    for f in features_in_summary:
        row = []
        for h in horizons_keys:
            row.append(ic_summary[h].get(f, {}).get("mean_ic", 0))
        data.append(row)

    data = np.array(data)
    cmap = LinearSegmentedColormap.from_list("ic", [C_RED, "#0f1420", C_GREEN])

    sns.heatmap(data, annot=True, fmt=".3f", cmap=cmap, center=0,
                xticklabels=labels_x, yticklabels=labels_y,
                ax=ax, cbar_kws={"label": "Mean IC"}, linewidths=0.5, linecolor="#2a3a5c")
    ax.set_title("Information Coefficient (Spearman) — Feature × Horizon", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {save_path}")


def plot_cumulative_pnl(trading_results: Dict, save_path: str):
    """Plot cumulative PnL for each horizon."""
    fig, ax = plt.subplots(figsize=(14, 7))

    colors = {5: C_AMBER, 10: C_GREEN, 20: C_BLUE}
    for h, res in trading_results.items():
        if "cumulative_pnl" not in res:
            continue
        pnl_data = res["cumulative_pnl"]
        quarters = [p["quarter"] for p in pnl_data]
        pnl = [p["cumulative_pnl"] * 100 for p in pnl_data]
        ax.plot(range(len(quarters)), pnl, color=colors.get(h, C_PURPLE),
                linewidth=2.5, label=f"{h}-Day Horizon (Sharpe={res.get('sharpe_ratio', 0):.2f})")
        ax.fill_between(range(len(quarters)), 0, pnl,
                        color=colors.get(h, C_PURPLE), alpha=0.08)

    ax.axhline(0, color="#8395a7", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Cumulative PnL (%)")
    ax.set_title("Long-Short Strategy — Cumulative PnL (Net of 10bps Transaction Costs)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {save_path}")


def plot_horizon_comparison(horizon_results: Dict, save_path: str):
    """Compare model performance across horizons."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Performance Across Return Horizons", fontsize=16, fontweight="bold")

    horizons = sorted(horizon_results.keys())
    models = ["xgboost", "lightgbm", "logistic_l2", "gbt"]
    model_colors = {"xgboost": C_AMBER, "lightgbm": C_GREEN, "logistic_l2": C_BLUE, "gbt": C_PURPLE}

    # AUC comparison
    for model_name in models:
        aucs = []
        for h in horizons:
            cls = horizon_results[h].get("classification", {})
            aucs.append(cls.get(model_name, {}).get("auc", 0.5))
        axes[0].plot(horizons, aucs, marker="o", linewidth=2, markersize=8,
                     color=model_colors.get(model_name, C_CYAN),
                     label=model_name.replace("_", " ").title())

    axes[0].axhline(0.5, color="#3a4a6c", linewidth=1, linestyle="--", label="Random")
    axes[0].set_xlabel("Return Horizon (days)")
    axes[0].set_ylabel("AUC")
    axes[0].set_title("Classification AUC", fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # IC comparison (regression)
    reg_models = ["xgboost_reg", "lightgbm_reg", "ridge"]
    reg_colors = {"xgboost_reg": C_AMBER, "lightgbm_reg": C_GREEN, "ridge": C_BLUE}

    for model_name in reg_models:
        ics = []
        for h in horizons:
            reg = horizon_results[h].get("regression", {})
            ics.append(reg.get(model_name, {}).get("ic", 0))
        axes[1].plot(horizons, ics, marker="s", linewidth=2, markersize=8,
                     color=reg_colors.get(model_name, C_CYAN),
                     label=model_name.replace("_", " ").title())

    axes[1].axhline(0, color="#3a4a6c", linewidth=1, linestyle="--")
    axes[1].set_xlabel("Return Horizon (days)")
    axes[1].set_ylabel("Information Coefficient (Spearman)")
    axes[1].set_title("Regression IC", fontsize=12)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {save_path}")

def cross_sectional_rank(df, feature_cols):
    for col in feature_cols:
        if col.endswith("_ranked"):
            continue
        
        ranked_col = f"{col}_ranked"
        df[ranked_col] = (
            df.groupby("earnings_date")[col]
              .rank(pct=True)
        )
    return df
# def plot_feature_stability(stability_data: Dict, features: List[str], save_path: str):
#     """Plot feature importance stability over time."""
#     if not stability_data:
#         return

#     fig, ax = plt.subplots(figsize=(16, 8))

#     years = sorted(stability_data.keys())
#     top_features = features[:8]  # Top 8 features
#     colors_list = [C_AMBER, C_GREEN, C_BLUE, C_PURPLE, C_RED, C_CYAN, "#e17055", "#fdcb6e"]

#     for i, feat in enumerate(top_features):
#         vals = [stability_data[y].get(feat, 0) for y in years]
#         ax.plot(years, vals, marker="o", linewidth=2, markersize=6,
#                 color=colors_list[i % len(colors_list)],
#                 label=FEATURE_DESCRIPTIONS.get(feat, feat)[:30])

#     ax.set_xlabel("Year (Training cutoff)")
#     ax.set_ylabel("Feature Importance (XGBoost)")
#     ax.set_title("Feature Importance Stability Over Time", fontsize=14, fontweight="bold")
#     ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
#     ax.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=200, bbox_inches="tight")
#     plt.close()
#     print(f"[PLOT] Saved: {save_path}")


# def plot_regime_analysis(regime_data: Dict, save_path: str):
#     """Visualize performance across market regimes."""
#     if not regime_data:
#         return

#     fig, axes = plt.subplots(1, 2, figsize=(14, 6))
#     fig.suptitle("Market Regime Analysis", fontsize=16, fontweight="bold")

#     regimes = list(regime_data.keys())
#     regime_colors = {"bull": C_GREEN, "bear": C_RED, "covid": C_PURPLE}

#     # Mean abnormal return by regime
#     means = [regime_data[r]["mean_abnormal_return"] * 100 for r in regimes]
#     bars = axes[0].bar(regimes, means,
#                        color=[regime_colors.get(r, C_BLUE) for r in regimes],
#                        edgecolor="#2a3a5c", width=0.5)
#     axes[0].axhline(0, color="#8395a7", linewidth=0.8, linestyle="--")
#     axes[0].set_ylabel("Mean Abnormal Return (%)")
#     axes[0].set_title("Mean Post-Earnings Abnormal Return", fontsize=12)

#     for bar, val in zip(bars, means):
#         axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
#                      f"{val:.3f}%", ha="center", fontsize=10)

#     # Pct positive by regime
#     pcts = [regime_data[r]["pct_positive"] * 100 for r in regimes]
#     bars2 = axes[1].bar(regimes, pcts,
#                         color=[regime_colors.get(r, C_BLUE) for r in regimes],
#                         edgecolor="#2a3a5c", width=0.5)
#     axes[1].axhline(50, color="#8395a7", linewidth=0.8, linestyle="--", label="50%")
#     axes[1].set_ylabel("% Positive Abnormal Return")
#     axes[1].set_title("Hit Rate by Regime", fontsize=12)

#     for bar, val in zip(bars2, pcts):
#         axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
#                      f"{val:.1f}%", ha="center", fontsize=10)

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=200, bbox_inches="tight")
#     plt.close()
#     print(f"[PLOT] Saved: {save_path}")


# ==============================================================================
# 9. JSON EXPORT
# ==============================================================================

def export_results_json(
    df: pd.DataFrame,
    horizon_results: Dict,
    ic_analysis: Dict,
    trading_results: Dict,
    threshold_results: Dict,
    robustness: Dict,
    surprise_bucketing: Dict,
    best_horizon: int,
    save_path: str,
) -> Dict:
    """Export all results to structured JSON for dashboard integration."""

    output = {
        "metadata": {
            "n_events": len(df),
            "n_tickers": int(df["ticker"].nunique()),
            "date_range": {
                "start": str(df["earnings_date"].min().date()),
                "end": str(df["earnings_date"].max().date()),
            },
            "horizons_tested": HORIZONS,
            "best_horizon": best_horizon,
            "n_features": len(ALL_FEATURES),
            "feature_list": ALL_FEATURES,
            "train_test_split": TRAIN_END,
        },
        "dataset": {
            "total_events": len(df),
            "tickers": int(df["ticker"].nunique()),
            "date_range": {
                "start": str(df["earnings_date"].min().date()),
                "end": str(df["earnings_date"].max().date()),
            },
            "target_distribution": {},
            "events_per_year": {
                str(k): int(v) for k, v in
                df.groupby(df["earnings_date"].dt.year).size().items()
            },
            "feature_stats": {},
            "regime_counts": df["regime"].value_counts().to_dict() if "regime" in df.columns else {},
        },
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "feature_intuitions": FEATURE_INTUITIONS,
        "horizon_comparison": {},
        "ic_analysis": ic_analysis.get("summary", {}),
        "ic_time_series": {},
        "trading_simulation": {},
        "threshold_optimization": threshold_results,
        "robustness": robustness,
        "surprise_bucketing": surprise_bucketing,
    }

    # Target distributions per horizon
    for h in HORIZONS:
        tc = f"target_{h}d"
        output["dataset"]["target_distribution"][f"{h}d"] = {
            "positive": int(df[tc].sum()),
            "negative": int(len(df) - df[tc].sum()),
            "positive_rate": round(float(df[tc].mean()), 4),
        }

    # Feature stats
    for col in ALL_FEATURES:
        if col in df.columns:
            output["dataset"]["feature_stats"][col] = {
                "mean": round(float(df[col].mean()), 6),
                "std": round(float(df[col].std()), 6),
                "median": round(float(df[col].median()), 6),
                "min": round(float(df[col].min()), 6),
                "max": round(float(df[col].max()), 6),
            }

    # Horizon results
    for h, res in horizon_results.items():
        h_data = {"classification": {}, "regression": {}}
        for model, metrics in res.get("classification", {}).items():
            h_data["classification"][model] = {
                k: v for k, v in metrics.items()
                if k not in ["predictions"]  # skip large arrays
            }
        for model, metrics in res.get("regression", {}).items():
            h_data["regression"][model] = {
                k: v for k, v in metrics.items()
                if k not in ["predictions"]
            }
        output["horizon_comparison"][f"{h}d"] = h_data

    # IC time series (simplified for JSON)
    for horizon_key, quarters in ic_analysis.get("time_series", {}).items():
        output["ic_time_series"][horizon_key] = {
            q: {f: round(v, 4) for f, v in fvals.items()}
            for q, fvals in list(quarters.items())[-20:]  # last 20 quarters
        }

    # Trading simulation
    for h, res in trading_results.items():
        output["trading_simulation"][f"{h}d"] = {
            k: v for k, v in res.items()
        }

    with open(save_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"[EXPORT] Results saved to {save_path}")
    return output


# ==============================================================================
# 10. MAIN PIPELINE
# ==============================================================================

def main():
    t_start = time.time()

    print("=" * 72)
    print("  ADVANCED PEAD RESEARCH FRAMEWORK")
    print("  Multi-Horizon · IC Analysis · Trading Simulation")
    print("=" * 72)

    # --- Step 1: Generate Data ---
    df = generate_real_dataset(SP500_TICKERS)

    # --- Step 1b: Merge EPS Surprise & SUE from Alpha Vantage ---
    df = merge_alpha_vantage_eps(df, ALPHA_VANTAGE_CSV)

    df.to_csv(os.path.join(OUTPUT_DIR, "earnings_dataset.csv"), index=False)

    # --- Step 2: IC Analysis ---
    ic_analysis = compute_ic_time_series(df, ALL_FEATURES, HORIZONS)
    plot_ic_heatmap(ic_analysis["summary"], os.path.join(OUTPUT_DIR, "01_ic_heatmap.png"))

    # --- Step 3: Train/Test Split ---
    train = df[df["earnings_date"] <= TRAIN_END]
    test = df[df["earnings_date"] >= TEST_START]
    print(f"\n[SPLIT] Train: {len(train)} events | Test: {len(test)} events")

    # --- Step 4: Multi-Horizon Model Training ---
    horizon_results = {}
    for h in HORIZONS:
        print(f"\n{'─'*50}")
        print(f"  HORIZON: {h}-Day Post-Earnings Return")
        print(f"{'─'*50}")
        results = train_models_for_horizon(train, test, h, ALL_FEATURES)
        horizon_results[h] = results

        # Print summary
        print(f"\n  Classification Results ({h}d):")
        for model, m in results["classification"].items():
            if "accuracy" in m:
                print(f"    {model:15s} → Acc={m['accuracy']:.4f}  AUC={m['auc']:.4f}")
        print(f"\n  Regression Results ({h}d):")
        for model, m in results["regression"].items():
            if "ic" in m:
                print(f"    {model:15s} → IC={m['ic']:.4f}  R²={m['r2']:.4f}")

    plot_horizon_comparison(horizon_results, os.path.join(OUTPUT_DIR, "02_horizon_comparison.png"))

    # --- Step 5: Determine Best Horizon ---
    best_horizon = max(HORIZONS, key=lambda h:
        max(m.get("auc", 0.5) for m in horizon_results[h]["classification"].values()))
    print(f"\n[BEST] Best classification horizon: {best_horizon}-day")

    # --- Step 6: Trading Simulation ---
    print("\n[TRADING] Running long-short strategy simulations...")
    trading_results = {}
    for h in HORIZONS:
        best_model = max(
            horizon_results[h]["classification"].items(),
            key=lambda x: x[1].get("auc", 0)
        )
        model_name, model_data = best_model
        if "predictions" in model_data:
            preds = np.array(model_data["predictions"])
            sim = simulate_long_short_strategy(test, preds, h)
            trading_results[h] = sim
            print(f"  {h}d: Sharpe={sim.get('sharpe_ratio', 0):.2f}  "
                  f"Ann.Ret={sim.get('annualized_return', 0) * 100:.2f}%  "
                  f"MaxDD={sim.get('max_drawdown', 0) * 100:.2f}%")

    plot_cumulative_pnl(trading_results, os.path.join(OUTPUT_DIR, "03_cumulative_pnl.png"))

    # --- Step 7: Threshold Optimization ---
    print("\n[THRESHOLD] Optimizing prediction thresholds...")
    threshold_results = {}
    for h in HORIZONS:
        best_cls = max(
            horizon_results[h]["classification"].items(),
            key=lambda x: x[1].get("auc", 0)
        )
        if "predictions" in best_cls[1]:
            preds = np.array(best_cls[1]["predictions"])
            y_test_reg = np.array(horizon_results[h]["y_test_reg"])
            y_test_cls = np.array(horizon_results[h]["y_test_cls"])
            thresh = threshold_optimization(y_test_cls, preds, y_test_reg)
            threshold_results[f"{h}d"] = thresh

    # # --- Step 8: Surprise Bucketing ---
    # surprise_bucketing = enhanced_surprise_bucketing(df, HORIZONS)

    # # # --- Step 9: Robustness Checks ---
    # # robustness = run_robustness_checks(df, ALL_FEATURES, best_horizon)
    # plot_feature_stability(
    #     robustness.get("feature_stability", {}), ALL_FEATURES,
    #     os.path.join(OUTPUT_DIR, "04_feature_stability.png")
    # )
    # plot_regime_analysis(
    #     robustness.get("regime_analysis", {}),
    #     os.path.join(OUTPUT_DIR, "05_regime_analysis.png")
    # )

    # --- Step 10: Export ---
    output = export_results_json(
        df, horizon_results, ic_analysis, trading_results,
        threshold_results, {}, {},
        best_horizon, os.path.join(OUTPUT_DIR, "results.json"),
    )

    elapsed = time.time() - t_start
    print(f"\n{'='*72}")
    print(f"  PIPELINE COMPLETE — {elapsed:.1f}s")
    print(f"{'='*72}")
    print(f"  Events: {len(df)} | Tickers: {df['ticker'].nunique()}")
    print(f"  Features: {len(ALL_FEATURES)} | Horizons: {HORIZONS}")
    print(f"  Best horizon: {best_horizon}d")
    print(f"\n  Outputs saved to: {OUTPUT_DIR}/")

    return output


if __name__ == "__main__":
    main()