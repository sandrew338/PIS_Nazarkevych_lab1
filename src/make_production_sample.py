"""Генерує навчальний production-like датасет з навмисним зсувом розподілу (імітація drift)."""
import pandas as pd

SRC = "data/processed/churn_v1.csv"
OUT = "data/monitoring/production_sample.csv"

df = pd.read_csv(SRC).sample(n=30, random_state=42).reset_index(drop=True)
df["MonthlyCharges"] = (df["MonthlyCharges"] * 1.35).round(2)          # подорожчання тарифів
df["tenure"] = (df["tenure"] * 0.5).round().astype(int)                # більше нових клієнтів
df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2)
df = df.drop(columns=["Churn"])                                        # у production labels невідомі

df.to_csv(OUT, index=False)
print(f"Saved {len(df)} rows to {OUT}")
