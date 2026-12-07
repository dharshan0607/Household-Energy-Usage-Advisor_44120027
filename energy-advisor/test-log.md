# Test Log

Run each test in the app, then fill **Result** with PASS / FAIL and write real notes. Do not pre-fill.

| # | Input | Expected | Result | Notes |
|---|-------|----------|--------|-------|
| 1 | Sample CSV (data/energy_usage.csv) | Preview, charts, bill card load | | |
| 2 | Empty file | "The uploaded file is empty." | | |
| 3 | CSV with a missing column (delete `ac_hours`) | Clear missing-column error | | |
| 4 | Non-CSV text renamed .csv | Clear read error, no crash | | |
| 5 | H002 (has a zero-usage day, 2025-05-10) | Warning shown; totals still correct | | |
| 6 | Month crossing a slab (e.g. H001 May ≈ 609 units) | Bill matches hand calculation of slab breakdown | | |
| 7 | Exactly 100 units / 200 units | Bill = 0 / 235.00 | | |
| 8 | "What if I use AC 2 hours less every day?" | JSON params, Python recomputed bill | | |
| 9 | "What if I switch to LED bulbs?" | Small % cut, no money from AI | | |
| 10 | Unrelated what-if ("what is the capital of France?") | Zeros / info message, no crash | | |
| 11 | Remove GROQ_API_KEY | Clear key-missing message | | |
| 12 | Generate AI insights | 5 tips, each linked to a pattern, no money values | | |

## Prompt improvement (ONE change)
- **Change made:**
- **Why:**
- **Before (tip relevance, 1-5):**
- **After (tip relevance, 1-5):**
- **Honest conclusion (did it help?):**
