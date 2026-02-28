import requests
import pandas as pd
import numpy as np
import time


SP500_TICKERS = [
    "MMM","LMT","RTX","DE","UNP",
    "XOM","CVX","COP","SLB","EOG","NEE","DUK","SO","D","AEP",
    "AMT","PLD","CCI","EQIX","SPG","LIN","APD","ECL","DIS","NFLX"
]

API_KEY = "you are not stealing my api key bruh"
SLEEP_SECONDS = 15  # free tier safety

def fetch_earnings_alpha(ticker):
    url = (
        f"https://www.alphavantage.co/query?"
        f"function=EARNINGS&symbol={ticker}&apikey={API_KEY}"
    )

    r = requests.get(url)
    data = r.json()

    if "quarterlyEarnings" not in data:
        print(f"[WARN] No earnings data for {ticker}")
        return pd.DataFrame()

    df = pd.DataFrame(data["quarterlyEarnings"])
    if df.empty:
        return df

    df["ticker"] = ticker
    df["reportedDate"] = pd.to_datetime(df["reportedDate"])
    df["reportedEPS"] = pd.to_numeric(df["reportedEPS"], errors="coerce")
    df["estimatedEPS"] = pd.to_numeric(df["estimatedEPS"], errors="coerce")

    df["surprise"] = df["reportedEPS"] - df["estimatedEPS"]

    return df.sort_values("reportedDate")


def compute_sue(df):
    df = df.copy()

    df["rolling_std"] = (
        df.groupby("ticker")["surprise"]
          .rolling(8, min_periods=4)
          .std()
          .reset_index(level=0, drop=True)
    )

    df["sue"] = df["surprise"] / df["rolling_std"]

    return df


def main():
    all_data = []

    for ticker in SP500_TICKERS:
        print(f"[FETCHING] {ticker}")
        df = fetch_earnings_alpha(ticker)

        if not df.empty:
            all_data.append(df)

        time.sleep(SLEEP_SECONDS)

    if not all_data:
        print("No data collected.")
        return

    earnings_df = pd.concat(all_data, ignore_index=True)
    earnings_df = compute_sue(earnings_df)

    earnings_df.rename(columns={"reportedDate": "earnings_date"}, inplace=True)

    earnings_df.to_csv("alpha_earnings_sue.csv", index=False)

    print("\n[SUCCESS] Data saved to alpha_earnings_sue.csv")
    print(f"Total rows: {len(earnings_df)}")
    print(f"Tickers covered: {earnings_df['ticker'].nunique()}")


if __name__ == "__main__":
    main()
