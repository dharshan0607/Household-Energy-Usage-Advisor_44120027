"""Household Energy Usage Advisor - Streamlit + Groq + Pandas (AI-28).

Rule: ALL numbers and ALL money values come from pandas / the coded slab tariff.
The LLM only explains patterns, writes tips, and converts what-if questions into JSON parameters.
"""
import json
import os
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
MODEL = "openai/gpt-oss-20b"
REQUIRED_COLS = ["date", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c"]
PROMPT_DIR = Path(__file__).parent / "prompts"

# SAMPLE slab tariff (NOT an official rate): (upper limit of slab in units, Rs per unit)
SLABS = [(100, 0.0), (200, 2.35), (400, 4.70), (500, 6.30),
         (600, 8.40), (800, 9.45), (1000, 10.50), (float("inf"), 11.55)]

MONEY_RE = re.compile(r"(₹|\brs\.?|\binr\b|\$|rupee)", re.I)


# ---------------------------------------------------------------- billing
def slab_breakdown(units: float) -> pd.DataFrame:
    """Incremental slab billing for one month of units."""
    units = max(float(units), 0.0)
    rows, lower = [], 0.0
    for upper, rate in SLABS:
        used = max(min(units, upper) - lower, 0.0)
        if used > 0:
            label = f"{int(lower) + (1 if lower else 0)}-{int(upper)}" if upper != float("inf") else f"{int(lower) + 1}+"
            rows.append({"Slab (units)": label, "Units": round(used, 2), "Rate (Rs/unit)": rate,
                         "Amount (Rs)": round(used * rate, 2)})
        lower = upper
    return pd.DataFrame(rows, columns=["Slab (units)", "Units", "Rate (Rs/unit)", "Amount (Rs)"])


def calc_bill(units: float) -> float:
    b = slab_breakdown(units)
    return round(float(b["Amount (Rs)"].sum()), 2) if not b.empty else 0.0


# ---------------------------------------------------------------- data
def load_data(file):
    """Return (df, error_message). Validates empty file, columns, types."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        return None, "The uploaded file is empty."
    except Exception as e:
        return None, f"Could not read the file as CSV: {e}"
    if df.empty:
        return None, "The file has headers but no data rows."
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, f"Missing required column(s): {', '.join(missing)}. Expected: {', '.join(REQUIRED_COLS)}."
    df = df[REQUIRED_COLS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["kwh_used", "ac_hours", "occupants", "avg_temp_c"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    if df.empty:
        return None, "No valid rows after cleaning (check date and number formats)."
    if (df[["kwh_used", "ac_hours"]] < 0).any().any():
        return None, "kwh_used and ac_hours cannot be negative."
    df["house_id"] = df["house_id"].astype(str)
    df = df.sort_values(["house_id", "date"]).reset_index(drop=True)
    df.attrs["dropped"] = bad
    return df, None


def monthly_table(d: pd.DataFrame, kwh_col="kwh_used") -> pd.DataFrame:
    g = d.set_index("date")[kwh_col].resample("MS").agg(["sum", "count"])
    g.columns = ["kwh", "days"]
    g["bill"] = g["kwh"].apply(calc_bill)
    g.index = g.index.strftime("%Y-%m")
    g.index.name = "month"
    return g.round(2)


def kwh_per_ac_hour(d: pd.DataFrame) -> float:
    """Slope of kwh vs ac_hours (pandas/numpy); falls back to 1.5 if not estimable."""
    if d["ac_hours"].nunique() < 3:
        return 1.5
    slope = np.polyfit(d["ac_hours"], d["kwh_used"], 1)[0]
    return float(np.clip(slope, 0.3, 3.0))


def build_facts(d: pd.DataFrame) -> dict:
    """Small, pre-computed fact sheet sent to the LLM (never the raw CSV)."""
    hot_cut, cool_cut = d["avg_temp_c"].quantile(0.67), d["avg_temp_c"].quantile(0.33)
    hot, cool = d[d.avg_temp_c >= hot_cut], d[d.avg_temp_c <= cool_cut]
    wk = d[d.date.dt.weekday >= 5]
    wd = d[d.date.dt.weekday < 5]
    peaks = d.nlargest(5, "kwh_used")
    mt = monthly_table(d)
    return {
        "days_of_data": int(len(d)),
        "total_kwh": round(d.kwh_used.sum(), 1),
        "avg_daily_kwh": round(d.kwh_used.mean(), 2),
        "avg_ac_hours_per_day": round(d.ac_hours.mean(), 2),
        "avg_occupants": round(d.occupants.mean(), 1),
        "zero_usage_days": int((d.kwh_used == 0).sum()),
        "avg_daily_kwh_hot_days": round(hot.kwh_used.mean(), 2),
        "avg_daily_kwh_cool_days": round(cool.kwh_used.mean(), 2),
        "hot_day_threshold_c": round(hot_cut, 1),
        "avg_ac_hours_hot_days": round(hot.ac_hours.mean(), 2),
        "avg_daily_kwh_weekend": round(wk.kwh_used.mean(), 2) if len(wk) else None,
        "avg_daily_kwh_weekday": round(wd.kwh_used.mean(), 2) if len(wd) else None,
        "correlation_kwh_vs_temp": round(d.kwh_used.corr(d.avg_temp_c), 2),
        "correlation_kwh_vs_ac_hours": round(d.kwh_used.corr(d.ac_hours), 2),
        "estimated_kwh_per_ac_hour": round(kwh_per_ac_hour(d), 2),
        "monthly_kwh": {m: float(v) for m, v in mt["kwh"].items()},
        "peak_days": [{"date": r.date.strftime("%Y-%m-%d"), "kwh": r.kwh_used,
                       "temp_c": r.avg_temp_c, "ac_hours": r.ac_hours} for r in peaks.itertuples()],
    }


# ---------------------------------------------------------------- LLM (Groq only)
def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def ask_groq(prompt: str) -> dict:
    """Call Groq in JSON mode. Raises RuntimeError with a UI-friendly message."""
    key = get_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY not found. Add it to .env (local) or Streamlit Secrets (cloud).")
    try:
        from groq import Groq
        resp = Groq(api_key=key).chat.completions.create(
            model=MODEL, temperature=0.3,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        raise RuntimeError("The AI returned invalid JSON. Please try again.")
    except Exception as e:
        raise RuntimeError(f"Groq API error: {e}")


def load_prompt(name: str, **repl) -> str:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    for k, v in repl.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def validate_insights(out: dict):
    """Keep only well-formed, money-free patterns/tips."""
    patterns = [p for p in out.get("patterns", []) if isinstance(p, str) and p.strip() and not MONEY_RE.search(p)]
    tips = []
    for t in out.get("tips", []):
        if isinstance(t, dict) and isinstance(t.get("tip"), str) and not MONEY_RE.search(t["tip"]):
            tips.append({"tip": t["tip"], "linked_pattern": str(t.get("linked_pattern", ""))})
    return patterns, tips[:5]


def validate_whatif(out: dict):
    try:
        ac = float(out["ac_hours_reduction_per_day"])
        other = float(out["other_usage_reduction_percent"])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("The AI did not return valid what-if parameters.")
    return float(np.clip(ac, 0, 12)), float(np.clip(other, 0, 40)), str(out.get("note", ""))[:200]


# ---------------------------------------------------------------- what-if (pure pandas)
def apply_whatif(d: pd.DataFrame, ac_cut: float, other_pct: float, per_ac: float) -> pd.DataFrame:
    s = d.copy()
    ac_saved = np.minimum(s["ac_hours"], ac_cut) * per_ac
    s["new_kwh"] = ((s["kwh_used"] - ac_saved).clip(lower=0)) * (1 - other_pct / 100)
    return s


def whatif_compare(d, ac_cut, other_pct):
    s = apply_whatif(d, ac_cut, other_pct, kwh_per_ac_hour(d))
    before, after = monthly_table(d), monthly_table(s, "new_kwh")
    cmp = pd.DataFrame({"kwh_before": before["kwh"], "kwh_after": after["kwh"],
                        "bill_before": before["bill"], "bill_after": after["bill"]})
    cmp["bill_saved"] = (cmp["bill_before"] - cmp["bill_after"]).round(2)
    return cmp


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="Household Energy Usage Advisor", page_icon="⚡", layout="wide")
st.title("⚡ Household Energy Usage Advisor")
st.caption("Bills use a SAMPLE slab tariff defined in code - not an official rate. "
           "All numbers come from pandas; the AI only explains and suggests.")

with st.sidebar:
    st.header("Upload data")
    up = st.file_uploader("energy_usage.csv", type=["csv"])
    use_sample = st.checkbox("Use sample CSV (data/energy_usage.csv)", value=up is None)
    with st.expander("Sample tariff (editable in code)"):
        st.dataframe(pd.DataFrame([{"Up to (units)": ("above 1000" if u == float("inf") else u), "Rs/unit": r}
                                   for u, r in SLABS]), hide_index=True)

source = up if up is not None else (Path(__file__).parent / "data" / "energy_usage.csv" if use_sample else None)
if source is None:
    st.info("Upload a CSV or tick 'Use sample CSV' to begin.")
    st.stop()

df, err = load_data(source)
if err:
    st.error(err)
    st.stop()
if df.attrs.get("dropped"):
    st.warning(f"{df.attrs['dropped']} row(s) with missing/invalid values were skipped.")

st.subheader("1. Data preview")
st.dataframe(df.head(50), use_container_width=True)

house = st.selectbox("Household", sorted(df.house_id.unique()))
d = df[df.house_id == house].reset_index(drop=True)
if len(d) < 2:
    st.error("Not enough rows for this household.")
    st.stop()
if (d.kwh_used == 0).any():
    st.warning(f"{int((d.kwh_used == 0).sum())} day(s) with zero usage found (e.g. household away). They are kept in totals.")

# ---- usage summaries
st.subheader("2. Usage summary")
weekly = d.set_index("date")["kwh_used"].resample("W").sum().round(2)
monthly = monthly_table(d)
peaks = d.nlargest(5, "kwh_used")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total units (kWh)", f"{d.kwh_used.sum():.1f}")
c2.metric("Avg daily (kWh)", f"{d.kwh_used.mean():.2f}")
c3.metric("Peak day (kWh)", f"{peaks.kwh_used.iloc[0]:.1f}", peaks.date.iloc[0].strftime("%d %b %Y"), delta_color="off")
c4.metric("Avg AC hours/day", f"{d.ac_hours.mean():.1f}")

line = alt.Chart(d).mark_line(color="#2a4d8f").encode(
    x=alt.X("date:T", title="Date"), y=alt.Y("kwh_used:Q", title="kWh per day"))
pts = alt.Chart(peaks).mark_point(color="red", size=120, filled=True).encode(
    x="date:T", y="kwh_used:Q", tooltip=["date:T", "kwh_used", "avg_temp_c", "ac_hours"])
st.altair_chart((line + pts).properties(height=320, title="Daily usage (red = top 5 peak days)"),
                use_container_width=True)

t1, t2, t3 = st.tabs(["Daily", "Weekly", "Monthly"])
t1.dataframe(d[["date", "kwh_used", "ac_hours", "avg_temp_c"]], use_container_width=True, hide_index=True)
t2.bar_chart(weekly)
t3.dataframe(monthly[["kwh", "days"]], use_container_width=True)
st.markdown("**Peak days**")
st.dataframe(peaks[["date", "kwh_used", "ac_hours", "occupants", "avg_temp_c"]], hide_index=True)

# ---- bill card
st.subheader("3. Bill estimate (sample tariff)")
latest = monthly.index[-1]
b1, b2, b3 = st.columns(3)
b1.metric(f"Latest month ({latest})", f"Rs {monthly.bill.iloc[-1]:,.2f}", f"{monthly.kwh.iloc[-1]:.0f} units", delta_color="off")
b2.metric("Total for period", f"Rs {monthly.bill.sum():,.2f}")
b3.metric("Highest month", f"Rs {monthly.bill.max():,.2f}", monthly.bill.idxmax(), delta_color="off")
with st.expander(f"Slab breakdown for {latest}"):
    st.dataframe(slab_breakdown(monthly.kwh.iloc[-1]), hide_index=True)
st.dataframe(monthly.rename(columns={"kwh": "units (kWh)", "bill": "bill (Rs)"}), use_container_width=True)

# ---- AI insights
st.subheader("4. AI patterns & saving tips")
facts = build_facts(d)
with st.expander("Facts sent to the AI (summary only, not the CSV)"):
    st.json(facts)
if st.button("Generate AI insights", type="primary"):
    with st.spinner("Asking Groq..."):
        try:
            out = ask_groq(load_prompt("patterns_tips.txt", FACTS=json.dumps(facts, indent=1)))
            patterns, tips = validate_insights(out)
            if not patterns or not tips:
                raise RuntimeError("The AI output was empty or invalid. Please try again.")
            st.session_state["insights"] = (patterns, tips)
        except RuntimeError as e:
            st.session_state.pop("insights", None)
            st.error(str(e))
if "insights" in st.session_state:
    patterns, tips = st.session_state["insights"]
    st.markdown("**Usage patterns**")
    for p in patterns:
        st.write(f"- {p}")
    st.markdown("**Saving tips**")
    for i, t in enumerate(tips, 1):
        st.write(f"{i}. {t['tip']}  \n   _Linked pattern: {t['linked_pattern']}_")
    if len(tips) < 5:
        st.warning(f"Only {len(tips)} valid tip(s) returned (others were removed). Click generate again for more.")

# ---- what-if
st.subheader("5. What-if scenario")
st.caption("The AI only turns your question into parameters (JSON). Python recomputes the bill with the slab tariff.")
q = st.text_input("Ask a what-if question", placeholder="What if I use the AC 2 hours less every day?")
if st.button("Run what-if") and q.strip():
    with st.spinner("Converting question to parameters..."):
        try:
            ac_cut, other_pct, note = validate_whatif(ask_groq(load_prompt("whatif.txt", QUESTION=q.strip())))
            st.session_state["whatif"] = (ac_cut, other_pct, note)
        except RuntimeError as e:
            st.session_state.pop("whatif", None)
            st.error(str(e))
with st.expander("Or set the scenario manually"):
    m_ac = st.slider("Reduce AC hours per day by", 0.0, 8.0, 0.0, 0.5)
    m_other = st.slider("Reduce other usage by (%)", 0, 40, 0)
    if st.button("Use manual values"):
        st.session_state["whatif"] = (m_ac, float(m_other), "Manual scenario")

if "whatif" in st.session_state:
    ac_cut, other_pct, note = st.session_state["whatif"]
    st.json({"ac_hours_reduction_per_day": ac_cut, "other_usage_reduction_percent": other_pct, "note": note})
    if ac_cut == 0 and other_pct == 0:
        st.info("No change to apply for this scenario.")
    else:
        cmp = whatif_compare(d, ac_cut, other_pct)
        w1, w2, w3 = st.columns(3)
        w1.metric("Bill before", f"Rs {cmp.bill_before.sum():,.2f}")
        w2.metric("Bill after", f"Rs {cmp.bill_after.sum():,.2f}")
        w3.metric("Estimated saving", f"Rs {cmp.bill_saved.sum():,.2f}")
        st.dataframe(cmp, use_container_width=True)
        st.bar_chart(cmp[["bill_before", "bill_after"]])

st.divider()
st.caption("Tariff is a sample for learning, not an official rate. Use only synthetic / non-personal data.")
