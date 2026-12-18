# Reuse audit: Investment-Optimizer

Source: `C:\Users\Owner\OneDrive\Desktop\Investment-Optimizer\investment_optimizer\` (read-only; the copy under `projects\Coding` was ignored). Rules cited are from `MASTER_BRIEF.md` section 4.

Overall: almost nothing in the engine carries over. The old code is a knapsack-style portfolio picker with a closed-form score and a non-reproducible Monte Carlo. Only the annealing loop shape, the stop/progress pattern and the Matrix CSS are worth keeping.

| Piece | File:lines | Verdict | Why |
|---|---|---|---|
| Annealing constants `INITIAL_TEMP=500`, `COOLING_RATE`, `MIN_TEMP`, `ITERATIONS_PER_TEMP` | engine.py:9-12 | drop | Temperature tuned for a 0-100 score; our score is 0-1. R13 sets start temperature from sampled score differences (about 80% of worse moves accepted). |
| Metropolis accept `_accept` | engine.py:73-80 | adapt | The rule `exp(delta/T)` is right. Rewrite on top of an explicit seeded Generator (R2); it uses the global `random` module. |
| Cooling loop, best tracking, history lists | engine.py:242-290 | adapt | Structure is fine (cool, N moves per step, track best, record history). Add the R13 stop rules (300 tries without improvement, max tries, time limit, Stop flag) and the plan-score cache; it only stops on temperature. |
| `stop_check` / `progress_callback` hooks | engine.py:166-167, 243-250, 284 | adapt | Good pattern for the Stop button and live log. Callback currently fires every 10 temperature steps and passes only temp and best score; needs try count, P(win), P(disaster) (brief section 7). |
| Neighbour moves toggle / shift / add | engine.py:82-160 | rewrite | Built around a budget split across opportunities with `deepcopy` on dicts. R12 plans are grid points (lever value per lever); a move changes one lever by one or a few steps. |
| Random initial portfolio, `_is_valid`, capital map | engine.py:15-71 | drop | Budget-knapsack concepts that do not exist in R12. Starting point is "doing nothing" (all levers at `current`). |
| Use of `random.seed` / `random.*` | engine.py:171-173 and throughout | drop | Violates R2 (global `random`, no explicit Generator). |
| Single-item and empty shortcuts | engine.py:175-217 | drop | Portfolio-specific. Exhaustive search for grids up to 3,000 plans (R13) replaces them. |
| Monte Carlo vectorisation style | monte_carlo.py:85-122 | adapt (idea only) | Whole-array numpy with no Python loop over simulations matches R5. The code itself is yearly ROI compounding, not a month-by-month world. |
| Income draw `rng.normal(...)` then `np.clip(..., 0)` | monte_carlo.py:87-88 | drop | The exact clipped-normal bias R3 forbids. Use Beta / lognormal / PERT. |
| Unseeded `np.random.default_rng()` | monte_carlo.py:63 | drop | Violates R1 and R2 (no seed, so same input gives different output; plans not compared on common futures). |
| Inflation and recession draws inside the sim | monte_carlo.py:91-92, 103-113 | drop | Random numbers drawn per call, not pre-drawn into `Futures` (R1). The recession idea becomes a per-month shock chance in the recipe. |
| Percentile summary p5..p95, success/loss rate | monte_carlo.py:128-148 | adapt | Output stats are useful for the Judge, but win and disaster must follow R9 (rolling average, whole-path disaster check), not end-of-horizon gain. |
| `score_opportunity` / `score_portfolio` | scorer.py:4-105 | drop | Hand-weighted 0-100 heuristic on ROI, volatility, horizon. Replaced by R11 (P(win), closeness, upside, penalty). |
| Finance maths, CI helpers, payback | utils.py:36-100 | drop | Compound ROI and payback intervals; not relevant to a business simulation. |
| Risk labels, warnings, verdict banners | utils.py:155-240, 415-495 | drop | Tied to the old model and to `translations.py`. UI is English only; wording will come from the new results screen (stage 5). |
| `format_currency`, `format_percent`, `format_*_range` | utils.py:302-345 | adapt | Small formatters are reusable once checked for the euro sign and encoding (risk 17). Rewrite fresh in app/ when stage 5 needs them. |
| Page config, hidden header/footer | app.py:65-70, CSS near 293-296 | keep | Wide layout, collapsed sidebar, hidden Streamlit chrome. Carry into `app/theme.py` / `main.py`. |
| Matrix CSS (colours, glow, buttons, inputs, alerts) | app.py:147-300 | adapt | Keep palette `#00CC33` / `#006614` / black and the button glow. Remove the Google Fonts `@import` at line 150 (breaks section 2; risk 16) and use a local monospace stack. Also trim the many `!important` blanket rules and add amber/red tokens. |
| Matrix rain canvas | app.py:72-145 | adapt | Works by injecting a canvas into the parent document. Fonts: replace `'Share Tech Mono'` with a local stack. The katakana string is fine (no network). Keep the "already exists" guard so reruns do not stack canvases. |
| `matrix_progress` HTML bar | app.py:753-783 | adapt | Simple and offline. Reuse look; feed it from the thread-safe progress object. |
| Background thread + job dict + stop flag | app.py:786-810, 2524-2526 | adapt | Right idea (thread, `job["stop"]`). Problems: job is a plain dict mutated without a lock, and the worker's result is polled with `time.sleep(0.3)` + `st.rerun()` (app.py:2540-2562), which re-executes the whole script every 0.3 s. Replace with a locked Progress object and `st.fragment(run_every=...)` so other widgets do not restart the run (risk 15). |
| Run / Stop buttons with `disabled=job_running` | app.py:2506-2526 | keep | Good UX pattern; keep disabled-state logic. |
| PDF export, `ensure_font`, DejaVu download | app.py:1484-1920 (download at ~1490) | drop | Downloads fonts from GitHub (urllib), breaks section 2 and the brief section 7 explicitly says not to copy it. |
| `translations.py`, DejaVu fonts, server logs, `fpdf`, `plotly` deps | whole files | drop | English only (section 2); extra libraries need lead approval. |

## Notes
- Nothing in the old code is imported or copied verbatim into SimulationWorld; the "adapt" rows are re-implemented.
- The old app greps clean of `http` only after removing line 150 (Google Fonts) and the PDF download block.
