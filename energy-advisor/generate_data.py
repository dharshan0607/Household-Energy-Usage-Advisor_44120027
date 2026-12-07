"""Generate the synthetic sample dataset -> data/energy_usage.csv (270 rows)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2025-04-01", "2025-06-29", freq="D")  # 90 days
houses = {"H001": 4, "H002": 2, "H003": 5}  # house_id -> occupants

rows = []
for hid, occ in houses.items():
    for i, d in enumerate(dates):
        # warming trend + noise (Chennai-like summer)
        temp = 32 + 6 * np.sin(i / 90 * np.pi) + rng.normal(0, 1.4)
        weekend = d.weekday() >= 5
        occupants = occ + (1 if weekend and rng.random() < 0.25 else 0)
        ac = np.clip((temp - 28) * 0.9 + occupants * 0.35 + rng.normal(0, 1.0) + (1.5 if weekend else 0), 0, 16)
        kwh = 1.1 * occupants + 1.4 * ac + (1.2 if weekend else 0) + rng.normal(0, 0.8)
        rows.append([d.date(), hid, round(max(kwh, 0.5), 2), round(ac, 1), occupants, round(temp, 1)])

df = pd.DataFrame(rows, columns=["date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c"])
# Edge case: a day with zero usage (H002 away from home)
m = (df.house_id == "H002") & (df.date == pd.Timestamp("2025-05-10").date())
df.loc[m, ["kwh_used", "ac_hours", "occupants"]] = [0.0, 0.0, 0]
df.to_csv("data/energy_usage.csv", index=False)
print(df.shape)
