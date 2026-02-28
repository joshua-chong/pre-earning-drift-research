import pandas as pd

sue_df = pd.read_csv("alpha_earnings_sue 4th.csv")
sue_df["earnings_date"] = pd.to_datetime(sue_df["earnings_date"])

# Filter to model window
sue_df = sue_df[
    (sue_df["earnings_date"] >= "2014-01-01") &
    (sue_df["earnings_date"] <= "2024-12-31")
]

# Drop bad rows
sue_df = sue_df.dropna(subset=["surprise", "sue"])

# Remove zero rolling std cases if still present
sue_df = sue_df[sue_df["sue"].replace([float("inf"), float("-inf")], pd.NA).notna()]

sue_df.to_csv("alpha_earnings_sue_filtered 4.csv", index=False)

print("Rows remaining:", len(sue_df))
print("Tickers:", sue_df["ticker"].nunique())
print("Date range:",
      sue_df["earnings_date"].min(),
      sue_df["earnings_date"].max())
