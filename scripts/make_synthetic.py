"""Generate a schema-identical synthetic train.csv for the S4E7 service.

Kaggle credentials are unavailable in this environment, so this keeps the
service deployable end-to-end. Distributions follow docs/eda-sample.json.
The resulting model is a demo artifact, NOT a Kaggle-trained model.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/raw/train.csv")
out.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n = rows
gender = rng.choice(["Male", "Female"], n, p=[0.54, 0.46])
age = np.clip(rng.normal(38, 13, n), 20, 83).round().astype(int)
driving = (rng.random(n) < 0.998).astype(int)
region = rng.integers(0, 53, n)
prev_insured = (rng.random(n) < 0.46).astype(int)
veh_age = rng.choice(["< 1 Year", "1-2 Year", "> 2 Years"], n, p=[0.17, 0.40, 0.43])
veh_damage = rng.choice(["Yes", "No"], n, p=[0.50, 0.50])
premium = np.clip(rng.lognormal(10.35, 0.45, n), 2630, 356577).round()
channel = rng.choice([26, 124, 152, 160, 122, 156, 157, 154, 151, 163],
                     n, p=[0.32, 0.17, 0.14, 0.10, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02])
channel = np.where(rng.random(n) < 0.15, rng.integers(1, 164, n), channel)
vintage = rng.integers(10, 300, n)

# Plausible cross-sell signal: uninsured + prior damage + middle age + long tenure.
signal = (
    3.0 * (prev_insured == 0)
    + 2.6 * (veh_damage == "Yes")
    + 1.4 * (veh_age == "< 1 Year")
    + 0.7 * (veh_age == "1-2 Year")
    + 0.06 * (vintage - 150) / 10
)
# Solve the intercept so the positive rate matches the EDA sample (0.1215).
lo, hi = -12.0, 4.0
for _ in range(60):
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(mid + signal)))).mean() > 0.1215:
        hi = mid
    else:
        lo = mid
p = 1 / (1 + np.exp(-(mid + signal)))
response = (rng.random(n) < p).astype(int)

df = pd.DataFrame({
    "id": np.arange(n),
    "Gender": gender,
    "Age": age,
    "Driving_License": driving,
    "Region_Code": region,
    "Previously_Insured": prev_insured,
    "Vehicle_Age": veh_age,
    "Vehicle_Damage": veh_damage,
    "Annual_Premium": premium,
    "Policy_Sales_Channel": channel,
    "Vintage": vintage,
    "Response": response,
})
df.to_csv(out, index=False)
print(f"wrote {out} rows={len(df)} positive_rate={df.Response.mean():.4f}")
