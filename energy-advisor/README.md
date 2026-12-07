# Household Energy Usage Advisor (AI-28)

Streamlit app that analyses household electricity usage, estimates the bill with a **coded slab tariff**,
and uses **Groq (LLM)** to explain usage patterns, give 5 tips, and turn what-if questions into JSON parameters.

## Problem & dataset
Households struggle to see why their bill is high. Users upload daily meter data and get patterns, tips and a what-if saving estimate.
Dataset: **synthetic** (`generate_data.py` -> `data/energy_usage.csv`, 3 houses x 90 days = 270 rows, Apr-Jun 2025).
Columns: `date, house_id, kwh_used, ac_hours, occupants, avg_temp_c`. Includes a zero-usage day (H002, 2025-05-10).

## AI workflow
1. Pandas validates the CSV and computes daily/weekly/monthly usage, peak days, hot-vs-cool averages, correlations.
2. Only a small **fact summary** (not the CSV) goes to Groq - `prompts/patterns_tips.txt` -> patterns + 5 tips (JSON).
3. What-if: user question -> `prompts/whatif.txt` -> JSON `{ac_hours_reduction_per_day, other_usage_reduction_percent}`.
4. **Python** applies the parameters and recomputes every monthly bill with the slab calculator. The AI never produces money values
   (outputs containing currency are rejected).

## Model
`llama-3.3-70b-versatile` via the Groq API.

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # add your GROQ_API_KEY
streamlit run app.py
```
Deployment: Streamlit Community Cloud -> App settings -> Secrets: `GROQ_API_KEY = "..."`.

## Sample tariff (NOT official)
0-100 units Rs 0 | 101-200 Rs 2.35 | 201-400 Rs 4.70 | 401-500 Rs 6.30 | 501-600 Rs 8.40 | 601-800 Rs 9.45 | 801-1000 Rs 10.50 | 1000+ Rs 11.55

## Test results
See [test-log.md](test-log.md).

## Improvement and re-test
See the "Prompt improvement" section of [test-log.md](test-log.md).

## Responsible AI checks
- Tariff is a sample, not an official rate (shown in the app).
- Tips are tied to a named pattern; irrelevant/money-containing output is filtered.
- Only synthetic data; no personal or confidential data. No API key in code.

## Live app
<add your Streamlit Community Cloud link here>
