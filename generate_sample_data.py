#!/usr/bin/env python3
"""
Sample Data Generator for Post-Earnings Predictor
Generates realistic data based on empirical distributions from financial literature.

This allows the pipeline and frontend to be demonstrated when yfinance is unavailable.
Run the main earnings_predictor.py with real data when you have internet access.
"""

import json
import os
import numpy as np
import pandas as pd

np.random.seed(42)
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Realistic parameters from empirical research ----
# Based on Ball & Brown (1968), Bernard & Thomas (1989), PEAD literature

SP500_TICKERS = [
    "AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "AVGO", "CSCO", "ADBE", "CRM",
    "ORCL", "INTC", "AMD", "TXN", "QCOM", "IBM", "NOW", "INTU", "AMAT", "MU",
    "JNJ", "UNH", "PFE", "ABBV", "MRK", "TMO", "ABT", "LLY", "BMY", "AMGN",
    "GILD", "MDT", "ISRG", "SYK", "ZTS", "JPM", "BAC", "WFC", "GS", "MS",
    "BLK", "SCHW", "AXP", "C", "USB", "PNC", "TFC", "COF", "CME", "ICE",
    "TSLA", "HD", "NKE", "MCD", "SBUX", "LOW", "TJX", "BKNG", "MAR", "YUM",
    "PG", "KO", "PEP", "WMT", "COST", "CL", "MDLZ", "MO", "PM", "KHC",
    "HON", "UPS", "BA", "CAT", "GE", "MMM", "LMT", "RTX", "DE", "UNP",
    "XOM", "CVX", "COP", "SLB", "EOG", "NEE", "DUK", "SO", "D", "AEP",
    "AMT", "PLD", "CCI", "EQIX", "SPG", "LIN", "APD", "ECL", "DIS", "NFLX",
]

MEGA_CAP = {"AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "LLY", "UNH", "JPM", "WMT", "AVGO"}

def generate_earnings_dataset(n_events_per_ticker=32):
    """
    Generate earnings events through yahoo finance data.
    """
    records = []
    
    for ticker in SP500_TICKERS:
        is_mega = ticker in MEGA_CAP
        # Generate quarterly earnings dates (4 per year, 2015-2024 = 10 years = ~40 quarters)
        # We'll sample ~32 per ticker
        dates = pd.date_range("2015-01-15", "2024-12-15", periods=n_events_per_ticker)
        dates = dates + pd.to_timedelta(np.random.randint(-10, 10, len(dates)), unit="D")
        
        for date in dates:
            # EPS Surprise: right-skewed (companies more likely to beat)
            # Mean ~4%, std ~18%, with fat tails
            eps_surprise = np.random.normal(0.04, 0.18)
            if np.random.random() < 0.05:  # 5% chance of extreme surprise
                eps_surprise = np.random.choice([-1, 1]) * np.random.uniform(0.5, 2.0)
            
            # Pre-earnings momentum (5-day return)
            # Slightly positive (pre-earnings drift), more positive for positive surprise stocks
            ret_5d_pre = np.random.normal(0.003 + 0.01 * eps_surprise, 0.025)
            
            # 20-day return (medium-term momentum)
            ret_20d_pre = np.random.normal(0.008 + 0.015 * eps_surprise, 0.055)
            
            # Abnormal return vs SPY (5-day)
            abnormal_ret_5d = ret_5d_pre - np.random.normal(0.002, 0.012)
            
            # Volume ratio: slight pickup before earnings
            volume_ratio = np.random.lognormal(np.log(1.05), 0.25)
            volume_ratio = np.clip(volume_ratio, 0.3, 4.0)
            
            # 3-day post-earnings abnormal return
            # KEY: Correlated with EPS surprise (PEAD) + noise
            # Mega-caps react faster (more efficient), smaller names drift more
            surprise_sensitivity = 0.015 if is_mega else 0.025
            momentum_carry = 0.05  # weak momentum continuation
            
            abnormal_ret_3d_post = (
                surprise_sensitivity * eps_surprise  # PEAD
                + momentum_carry * ret_5d_pre        # Weak momentum
                + np.random.normal(0.0, 0.025)       # Idiosyncratic noise
            )
            
            target = 1 if abnormal_ret_3d_post > 0 else 0
            
            records.append({
                "ticker": ticker,
                "earnings_date": date,
                "ret_5d_pre": ret_5d_pre,
                "ret_20d_pre": ret_20d_pre,
                "abnormal_ret_5d": abnormal_ret_5d,
                "volume_ratio": volume_ratio,
                "eps_surprise": np.clip(eps_surprise, -5, 5),
                "abnormal_ret_3d_post": abnormal_ret_3d_post,
                "target": target,
            })
    
    df = pd.DataFrame(records)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    return df


def run_models(df):
    """Train models and return results dict."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
    
    FEATURE_COLS = ["ret_5d_pre", "ret_20d_pre", "abnormal_ret_5d", "volume_ratio", "eps_surprise"]
    
    results = {}
    
    for label, data in [("full_sample", df), ("ex_mega_cap", df[~df["ticker"].isin(MEGA_CAP)])]:
        train = data[data["earnings_date"] <= "2021-12-31"]
        test = data[data["earnings_date"] >= "2022-01-01"]
        
        X_train = train[FEATURE_COLS].values
        y_train = train["target"].values
        X_test = test[FEATURE_COLS].values
        y_test = test["target"].values
        
        # Clean
        mask_tr = np.isfinite(X_train).all(axis=1)
        mask_te = np.isfinite(X_test).all(axis=1)
        X_train, y_train = X_train[mask_tr], y_train[mask_tr]
        X_test, y_test = X_test[mask_te], y_test[mask_te]
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        model_results = {}
        
        # Logistic Regression
        lr = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        lr.fit(X_train_s, y_train)
        lr_pred = lr.predict(X_test_s)
        lr_prob = lr.predict_proba(X_test_s)[:, 1]
        
        model_results["lr"] = {
            "accuracy": float(accuracy_score(y_test, lr_pred)),
            "auc": float(roc_auc_score(y_test, lr_prob)),
            "confusion_matrix": confusion_matrix(y_test, lr_pred).tolist(),
            "coefficients": dict(zip(FEATURE_COLS, lr.coef_[0].tolist())),
        }
        
        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=6, min_samples_leaf=20,
            max_features="sqrt", random_state=42, n_jobs=-1, class_weight="balanced"
        )
        rf.fit(X_train_s, y_train)
        rf_pred = rf.predict(X_test_s)
        rf_prob = rf.predict_proba(X_test_s)[:, 1]
        
        model_results["rf"] = {
            "accuracy": float(accuracy_score(y_test, rf_pred)),
            "auc": float(roc_auc_score(y_test, rf_prob)),
            "confusion_matrix": confusion_matrix(y_test, rf_pred).tolist(),
            "feature_importance": dict(zip(FEATURE_COLS, rf.feature_importances_.tolist())),
        }
        
        results[label] = model_results
        
        print(f"[{label}] LR Acc={model_results['lr']['accuracy']:.4f} AUC={model_results['lr']['auc']:.4f}")
        print(f"[{label}] RF Acc={model_results['rf']['accuracy']:.4f} AUC={model_results['rf']['auc']:.4f}")
    
    return results


def surprise_bucketing(df):
    """Compute quintile analysis."""
    df_analysis = df.copy()
    df_analysis["surprise_quintile"] = pd.qcut(
        df_analysis["eps_surprise"], q=5,
        labels=["Q1 (Most Negative)", "Q2", "Q3", "Q4", "Q5 (Most Positive)"]
    )
    
    stats = df_analysis.groupby("surprise_quintile", observed=True).agg(
        avg_abnormal_return=("abnormal_ret_3d_post", "mean"),
        median_abnormal_return=("abnormal_ret_3d_post", "median"),
        count=("abnormal_ret_3d_post", "count"),
        std_abnormal_return=("abnormal_ret_3d_post", "std"),
        pct_positive=("target", "mean"),
        avg_eps_surprise=("eps_surprise", "mean"),
    ).reset_index()
    
    stats["se"] = stats["std_abnormal_return"] / np.sqrt(stats["count"])
    stats["t_stat"] = stats["avg_abnormal_return"] / stats["se"]
    
    return stats


def build_json_output(df, model_results, quintile_stats):
    """Build the JSON output for the frontend."""
    FEATURE_COLS = ["ret_5d_pre", "ret_20d_pre", "abnormal_ret_5d", "volume_ratio", "eps_surprise"]
    FEATURE_DESCRIPTIONS = {
        "ret_5d_pre": "5-Day Pre-Earnings Return",
        "ret_20d_pre": "20-Day Pre-Earnings Return",
        "abnormal_ret_5d": "5-Day Abnormal Return vs SPY",
        "volume_ratio": "Volume Ratio (5d / 60d)",
        "eps_surprise": "EPS Surprise (%)",
    }
    
    output = {
        "dataset": {
            "total_events": len(df),
            "tickers": int(df["ticker"].nunique()),
            "date_range": {
                "start": str(df["earnings_date"].min().date()),
                "end": str(df["earnings_date"].max().date()),
            },
            "target_distribution": {
                "positive": int(df["target"].sum()),
                "negative": int(len(df) - df["target"].sum()),
                "positive_rate": round(float(df["target"].mean()), 4),
            },
            "events_per_year": {
                str(k): int(v) for k, v in
                df.groupby(df["earnings_date"].dt.year).size().items()
            },
            "feature_stats": {},
        },
        "models": model_results,
        "surprise_bucketing": [],
        "feature_descriptions": FEATURE_DESCRIPTIONS,
    }
    
    for col in FEATURE_COLS:
        output["dataset"]["feature_stats"][col] = {
            "mean": round(float(df[col].mean()), 6),
            "std": round(float(df[col].std()), 6),
            "median": round(float(df[col].median()), 6),
            "min": round(float(df[col].min()), 6),
            "max": round(float(df[col].max()), 6),
        }
    
    for _, row in quintile_stats.iterrows():
        output["surprise_bucketing"].append({
            "quintile": str(row["surprise_quintile"]),
            "avg_abnormal_return": round(float(row["avg_abnormal_return"]), 6),
            "median_abnormal_return": round(float(row["median_abnormal_return"]), 6),
            "count": int(row["count"]),
            "std": round(float(row["std_abnormal_return"]), 6),
            "pct_positive": round(float(row["pct_positive"]), 4),
            "avg_eps_surprise": round(float(row["avg_eps_surprise"]), 6),
            "t_stat": round(float(row["t_stat"]), 4),
        })
    
    return output


if __name__ == "__main__":
    print("Generating realistic sample data...")
    df = generate_earnings_dataset()
    print(f"Generated {len(df)} earnings events across {df['ticker'].nunique()} tickers")
    
    df.to_csv(os.path.join(OUTPUT_DIR, "earnings_dataset.csv"), index=False)
    
    print("\nTraining models...")
    model_results = run_models(df)
    
    print("\nRunning surprise-bucketing analysis...")
    quintile_stats = surprise_bucketing(df)
    print(quintile_stats.to_string(index=False))
    
    print("\nBuilding JSON output...")
    output = build_json_output(df, model_results, quintile_stats)
    
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\nDone! Results saved to {OUTPUT_DIR}/results.json")
