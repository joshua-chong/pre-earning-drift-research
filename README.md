# Post-Earnings Announcement Drift (PEAD) Framework

Multi-horizon machine learning framework for evaluating whether earnings-related variables predict abnormal stock returns following earnings announcements.

Timeframe: 2014–2024  
Universe: ~100 US equities  
Return Horizons: 5D, 10D, 20D  

---

## Project Overview

This repository implements a quantitative research pipeline that:

- Extracts and processes earnings data
- Engineers momentum, volatility, volume, and structural features
- Evaluates predictive power using cross-sectional metrics
- Trains classification and regression models
- Tests economic viability via long–short backtesting

Abnormal return is defined as:

Abnormal Return = Stock Return − SPY Return

---

## Repository Structure

### predictor.py

Main research pipeline.

- Downloads price data
- Aligns earnings events with trading days
- Engineers features
- Trains classification and regression models
- Computes Information Coefficient (IC)
- Generates long–short strategy results

This is the core execution script.

---

### eps_sue.py

Earnings extraction and SUE computation.

- Pulls quarterly earnings data from Alpha Vantage
- Computes EPS surprise
- Computes rolling Standardized Unexpected Earnings (SUE)
- Exports processed earnings dataset

Requires Alpha Vantage API key.

---

### filter.py

Utility script for:

- Filtering earnings data by date range
- Cleaning datasets before modeling

---

### generate_sample_data.py

Generates synthetic or structured sample data for testing and debugging the pipeline.

---

### alpha_earnings_sue_filtered.csv

Processed earnings dataset used by the main framework.

---

## Setup

### 1. Create Virtual Environment

Mac/Linux:

python -m venv .venv  
source .venv/bin/activate  

Windows:

python -m venv .venv  
.venv\Scripts\activate  

---

### 2. Install Dependencies

If a requirements file exists:

pip install -r requirements.txt  

Otherwise install manually:

pip install pandas numpy yfinance xgboost lightgbm scikit-learn requests  

---

## Running the Project

Run the full research framework:

python predictor.py  

To extract earnings data separately:

python eps_sue.py  

---

## Modeling Framework

Two prediction tasks are implemented:

### Classification (Direction)

Target:
1 if abnormal return > 0, else 0  

Models:
- Logistic Regression (L2)
- Gradient Boosting
- XGBoost
- LightGBM

Metric:
- AUC

---

### Regression (Return Magnitude)

Target:
Continuous abnormal return  

Models:
- Ridge Regression
- Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor

Metric:
- Spearman Information Coefficient (IC)

---

## Notes

- Train/Test split: 2014–2021 (train), 2022–2024 (test)
- All returns are market-adjusted using SPY
- Tree-based models are used to capture non-linear feature interactions
- Designed for research and educational purposes
