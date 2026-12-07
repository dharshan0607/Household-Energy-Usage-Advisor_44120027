"""
Forecast add-on for Household Energy Usage Advisor.
Usage in your Streamlit app (after you have `df` and the selected `house`):

    from forecast_section import render_forecast_section
    render_forecast_section(df, house, bill_fn=your_slab_bill_function)   # bill_fn optional
"""
import re
import numpy as np
import pandas as pd
import streamlit as st


def parse_horizon(text: str, default_days: int = 30) -> int:
    """Turn 'next month', 'next 2 weeks', 'next 45 days' into a number of days."""
    t = (text or "").lower()
    m = re.search(r"(\d+)\s*(day|week|month)", t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        return min(n * {"day": 1, "week": 7, "month": 30}[unit], 180)
    if "week" in t:
        return 7
    if "month" in t:
        return 30
    return default_days


def forecast_usage(df: pd.DataFrame, house_id: str, days: int) -> pd.DataFrame:
    """Forecast daily kWh = recent level + damped trend, scaled by day-of-week pattern."""
    h = df[df["house_id"] == house_id].sort_values("date").copy()
    h["date"] = pd.to_datetime(h["date"])
    y = h["kwh_used"].to_numpy(dtype=float)

    recent = y[-28:]
    level = recent.mean()
    # trend from last 42 days, damped so it can't run away
    tail = y[-42:]
    slope = np.polyfit(np.arange(len(tail)), tail, 1)[0]

    h["dow"] = h["date"].dt.dayofweek
    dow_idx = (h.groupby("dow")["kwh_used"].mean() / h["kwh_used"].mean()).reindex(range(7)).fillna(1.0)

    resid_sd = np.std(recent - level) or 1.0
    future = pd.date_range(h["date"].max() + pd.Timedelta(days=1), periods=days)
    steps = np.arange(1, days + 1)
    damped_trend = slope * np.cumsum(0.97 ** steps)
    pred = (level + damped_trend) * dow_idx.loc[future.dayofweek].to_numpy()
    pred = np.clip(pred, 0, None)

    return pd.DataFrame({
        "date": future.date,
        "house_id": house_id,
        "predicted_kwh": pred.round(2),
        "lower_kwh": np.clip(pred - 1.28 * resid_sd, 0, None).round(2),
        "upper_kwh": (pred + 1.28 * resid_sd).round(2),
    })


def render_forecast_section(df: pd.DataFrame, house_id: str, bill_fn=None):
    st.header("6. Forecast & export")
    st.caption("Ask for a future period. Python computes the forecast from past usage; "
               "it is an estimate, not a guarantee.")

    q = st.text_input("Ask a forecast question", placeholder="e.g. next month, next 2 weeks, next 45 days",
                      key="forecast_q")
    if st.button("Run forecast", key="forecast_btn"):
        days = parse_horizon(q)
        fc = forecast_usage(df, house_id, days)
        st.session_state["forecast"] = (days, fc)

    if "forecast" in st.session_state:
        days, fc = st.session_state["forecast"]
        total = fc["predicted_kwh"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Next {days} days (kWh)", f"{total:.1f}")
        c2.metric("Avg per day (kWh)", f"{fc['predicted_kwh'].mean():.2f}")
        if bill_fn is not None:
            try:
                c3.metric("Est. bill (Rs, sample tariff)", f"{bill_fn(total):,.2f}")
            except Exception:
                pass
        st.line_chart(fc.set_index("date")[["lower_kwh", "predicted_kwh", "upper_kwh"]])
        st.dataframe(fc, use_container_width=True)

        st.download_button("⬇ Download forecast CSV", fc.to_csv(index=False).encode("utf-8"),
                           file_name=f"forecast_{house_id}_{days}days.csv", mime="text/csv")
        if st.button("Save CSV to data/ folder", key="save_fc"):
            import os
            os.makedirs("data", exist_ok=True)
            path = f"data/forecast_{house_id}_{days}days.csv"
            fc.to_csv(path, index=False)
            st.success(f"Saved to {path}")
