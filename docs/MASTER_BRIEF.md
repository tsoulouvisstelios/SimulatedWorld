# SimulationWorld — Master Brief

Every agent working on this project reads this file in full before doing anything.
It is the single source of truth. If a stage prompt and this file disagree, stop and ask.

Reference material in this folder:
- `docs/plan.pdf` — the agreed product plan (what the owner wants).
- `docs/flow.png` — the engine flow picture (8 steps, 3 loops).

---

## 1. What we are building

A local Windows app that takes a business decision, plays every candidate plan through
1,000 possible futures with different luck, searches for the plan that holds up best, and
shows the top plans, their risks, surprising plans worth testing small, and how each
compares with doing nothing. Real results are entered later and tighten the guesses.

It does **not** predict the future. It **compares choices** using the owner's numbers.

It is a **general** engine for many small-business ideas, not for one project. Known
target decisions: a new company with a partner, website pricing / cold outreach, food
imports. The first test case is website cold outreach (numbers in section 9).

### The flow (see `docs/flow.png`)

```
Recipe ──> Explorer ──> World (x1,000 futures) ──> Judge ──> Still improving?
  ^          ^                                                  │yes  │no
  │          └──────────────────────────────────────────────────┘     v
  │                                                    Retest finalists on fresh futures
  │                                                                    v
  │                                                             Results screen
  │                                                                    v
  └────────────── Learning <──────────── Owner tries it small in real life
```

Three loops: **luck loop** (1,000 futures per plan), **search loop** (Explorer),
**learning loop** (owner enters real results, ranges tighten, rerun).

## 2. Hard constraints

- Runs fully locally on Windows 11. **No API keys, no internet at runtime, no cost.**
  This includes fonts, icons, JS and CSS: nothing loaded from a CDN or Google Fonts.
- Python 3.12 (installed). Libraries: numpy, scipy, streamlit, pytest. Anything else
  needs the lead's approval.
- **Engine is separate from the screen.** `engine/` never imports streamlit. Engine
  inputs and outputs are plain dataclasses that convert to and from JSON, so the engine
  can move online later.
- English only in the UI.
- Speed target: seconds to a few minutes per run.
- Out of scope for now: warning signs, stress tests, safe/balanced/bold plans,
  free-text answers with a local AI model.

## 3. Project layout (target)

```
SimulationWorld/
  engine/            pure Python + numpy/scipy, no UI
    distributions.py   ranges: fixed, beta, lognormal, PERT, poisson helpers
    recipe.py          Recipe, Input, Lever, Win, Disaster dataclasses + JSON
    futures.py         pre-drawn random numbers ("the futures") from a seed
    world.py           month-by-month simulation, vectorised over futures
    judge.py           Monte Carlo scoring of one plan
    explorer.py        exhaustive search or simulated annealing over plans
    finalists.py       retest on fresh futures, surprises, doing-nothing baseline
    sensitivity.py     "which unknown matters most"
    learning.py        Bayesian updating from real results
  app/               Streamlit screens only
    theme.py           Matrix look (CSS + rain + live log), local fonts only
    main.py            entry point: streamlit run app/main.py
  data/
    questions.json     questionnaire text, slider descriptions, defaults
    recipes/           saved recipes and runs (JSON)
  tests/             pytest
  docs/
```

## 4. Engine rules (numbered so prompts can cite them)

**R1 — Futures are drawn once, independent of the plan (common random numbers).**
All randomness for a run is pre-drawn into a `Futures` object from one seed, with shapes
that depend only on the recipe (number of futures, months, inputs) — never on the plan.
Every plan is judged on the exact same `Futures`. Never call the random generator inside
`world.py`.
*Why:* if a plan that sends 501 emails consumes a different random stream than one that
sends 500, the comparison is noise, and the Explorer chases luck.
*How:* uncertain inputs are drawn **once per future** (e.g. this future's reply rate is
1.3%). Month-to-month noise uses pre-drawn uniforms converted with an inverse CDF
(`scipy.stats.binom.ppf(u, n, p)`, `poisson.ppf(u, lam)`), which stays stable when
`n` or `lam` changes slightly.

**R2 — One explicit `numpy.random.Generator`, seeded.** No `random` module, no global
`np.random.*`, no unseeded generators. Same seed + same recipe + same plan = identical
output. Tests rely on this.

**R3 — Ranges use bounded distributions.** Rates and percentages: Beta (0–1). Money and
durations: lognormal or PERT (always positive). Counts: Poisson/Binomial. **Never a normal
distribution clipped at zero** (the old Monte Carlo code does this; it biases results).
Every distribution supports a `fixed` (zero-width) form, used by the hand-calculation
tests.

**R4 — Skipped questions get sensible wide defaults, not absurd ones.** A skipped reply
rate must not become "uniform 0–100%". Each question in `data/questions.json` carries its
own default range and is flagged `is_guess = true`. Defaults live in data, not code.

**R5 — The World is vectorised over futures and loops over months.** Arrays have shape
`(futures, months)`. No Python loop over futures, no pandas in the hot path.

**R6 — The World keeps a finite pool.** Things like "9,600 contacts" or "market size" are
used up. Without this, sending more always looks better forever.

**R7 — Delays are explicit and tested.** Contact-to-sale delay, payment delay, stock lead
time. Off-by-one month errors are the most likely World bug; each delay gets its own
hand-calculated test.

**R8 — The World records why things went wrong.** For each future it returns flags such
as `ran_out_of_cash`, `too_few_customers`, `hit_capacity`, `person_dropped_out`,
`stock_out`, `shock_hit`. Stage 5 ("how each plan usually goes wrong") depends on this,
so it must exist from stage 2.

**R9 — Win and disaster have precise definitions.**
- Win: a metric (monthly profit, total profit, sales count, customers, cash) reaches a
  target by month M. Monthly metrics use a **3-month rolling average**, so one lucky
  month doesn't count as a win.
- Disaster: at **any** month, the cumulative loss exceeds the owner's limit, or cash goes
  below zero (ran out of runway). The check is on the whole path, not just the end.

**R10 — Disaster is a hard limit, default 5%.** A plan is acceptable only if
P(disaster) ≤ 5% (the owner can change it). During search, a steep penalty is used
instead, so annealing can walk across the edge. The hard limit is applied to finalists
after the retest.
**If no plan, including doing nothing, meets the limit,** the screen says so plainly and
shows the least-bad plans. It is never an empty screen and never a crash.

**R11 — The score must have a slope.** P(win) alone is flat at 0 when the win is out of
reach, and annealing then wanders blindly. Starting formula, all parts on a 0–1 scale
(stage 3 may tune the weights and must document them):
```
score = 0.60 * P(win)
      + 0.20 * closeness   # average of min(outcome / target, 1) across futures
      + 0.20 * upside      # average outcome in the best 25% of futures above target,
                           #   divided by target, capped at 1
      - penalty            # during search: 10 * max(0, P(disaster) - limit)
```

**R12 — Plans are points on a grid.** Each lever has `current`, `min`, `max` and `step`
(or a list of options). A plan is one value per lever. "Doing nothing" = every lever at
`current`. It is always evaluated and always shown.

**R13 — Explorer strategy.**
- If the grid has ≤ 3,000 plans: test them all (exhaustive search). It's exact and simpler.
- Otherwise: simulated annealing. A move changes one lever by one or a few steps. The
  starting temperature is set automatically from a sample of score differences (about
  80% of worse moves accepted at first), not hardcoded. The old code's
  `INITIAL_TEMP = 500` was tuned for a 0–100 score and is wrong here.
- Stop after 300 tries in a row with no better score, **or** a maximum number of tries,
  **or** a time limit, **or** the Stop button — whichever comes first.
- **Cache scores by plan.** Because of R1, the same plan always gets the same score.
  Annealing revisits plans often, and the cache saves a lot of time.
- Keep an archive of every plan tried with its score. Finalists and surprises come from it.

**R14 — Finalists are retested.** The top 10 distinct plans are rerun on **fresh**
futures (a different seed, 10,000 futures). Ranking, P(win), P(disaster) and the hard
limit all use the retest numbers. The search numbers are biased upward because the best
of hundreds of plans was picked on the same futures. Show ± uncertainty: with 1,000
futures, a 5% probability is only accurate to about ±1.4 percentage points.

**R15 — Surprises are a separate list, never bonus points.** A surprise is a plan that
passes the disaster limit after retest and either (a) scores within 10% of the best plan
while differing from it a lot (normalised lever distance ≥ 0.5), or (b) is among the
highest for P(outcome ≥ 2 × target). At most 3 are shown.

**R16 — Sensitivity ("which unknown matters most").** Since uncertain inputs are drawn
once per future (R1), rank each input by how much P(win) differs between the futures
where it was in its lowest third and those in its highest third, for the top plan.
No extra simulations are needed.

**R17 — Learning stores raw observations, not updated ranges.** Each observation (e.g.
"600 sent, 0 replies, plan X, Dec 2026") is saved as is. The current range is always
recomputed as prior + all observations, so updating is repeatable and can be undone.
Conjugate pairs: Beta–Binomial for rates, Gamma–Poisson for counts per month,
Normal on log scale for money amounts. An observation applies only to the lever
settings it was made under.

## 5. The business template (version 1)

One template, built from optional blocks. A block the owner skips is off or uses defaults.

| Block | Contents |
|---|---|
| Time | Monthly steps; horizon 1–60 months, default 12 |
| Money | Starting cash, one-off setup cost, fixed monthly costs, price, cost to deliver each sale, payment delay (months) |
| Customers | Reach per month, finite pool (R6), up to 3 funnel steps (e.g. reached → reply → call → sale) each with a rate, contact-to-sale delay, repeat/recurring revenue and churn |
| Capacity / people | People with hours per month, pay, reliability (monthly chance of being unavailable), hours per sale; sales above capacity are lost |
| Stock (imports) | Unit cost, minimum order, lead time, spoilage per month; stock-outs lose sales |
| Risks and luck | Seasonality by month, chance per month of a shock (demand drop, cost jump, losing the big client) |

If the owner's decision needs something the template can't express, the screen says
"this template only partly fits" and names the gap. It never silently pretends.

## 6. Questionnaire (stage 4)

Five required questions:
1. What are you deciding, and what can you change, from what to what? (These become levers.)
2. Over how long? (Default 12 months.)
3. How much money do you have, and how many months could you last with no income?
4. What counts as a win?
5. What is the disaster you can't accept?

Optional groups: money, customers, people, risks and luck.
- Known numbers are typed in.
- Guesses use a 1–10 slider whose description changes as it's dragged. The slider maps to
  a value through a per-question table in `questions.json`, often on a log scale (a reply
  rate of 0.1% to 20% is not linear).
- A second "how sure am I" slider sets the range width (the distribution's concentration).
- Skipped questions use defaults and are marked as guesses (R4).

## 7. The look: Matrix theme

Same style as the owner's Investment-Optimizer app (`C:\Users\Owner\OneDrive\Desktop\Investment-Optimizer\investment_optimizer\app.py`, CSS around lines 72–300):
- Black background, Matrix green `#00CC33` (dark `#006614`), amber `#FFD700` for warnings,
  red `#FF4444` for disaster. No other colors. No emojis.
- A monospace terminal font. The old app loads Share Tech Mono from Google Fonts, which
  **breaks the no-internet rule**. Use local fonts (`Consolas, 'Courier New', monospace`),
  or bundle a font file in the repo.
- Matrix rain background (the old `MATRIX_RAIN_HTML`, ported without external resources).
- **"Code running" view during a run:** a live terminal-style log fed by the engine's
  progress callback, e.g.
  `>> try 412 | temp 0.031 | best 0.71 | P(win) 64% | P(disaster) 3.1%`, plus a
  progress bar. The engine runs in a background thread. The screen polls a thread-safe
  progress object (e.g. `st.fragment(run_every=...)`). Streamlit is never called from
  the worker thread. A Stop button sets a flag the engine checks.
- Do not copy the old app's PDF code: it downloads DejaVu fonts from GitHub.

## 8. Known risks and where it can break

| # | Risk | Prevention |
|---|---|---|
| 1 | Plans compared on different luck, so the Explorer chases noise | R1, R2, plus a test that the same plan scores identically twice |
| 2 | Best plan looks better than it is (picked on the same futures) | R14 retest |
| 3 | Flat score when the win is unreachable (e.g. 0 replies so far) | R11 closeness term |
| 4 | Hard disaster limit creates cliffs that trap annealing | R10 penalty during search, hard limit at the end |
| 5 | Every plan fails the limit | R10 plain message plus least-bad plans |
| 6 | Annealing temperature on the wrong scale, so it's random walk or greedy | R13 automatic temperature |
| 7 | Too slow: futures × months × tries | R5 vectorise, R13 cache, measure in stage 3, futures as float32 if needed |
| 8 | Unlimited volume looks great | R6 finite pool |
| 9 | Off-by-one month in delays | R7 tests per delay |
| 10 | Negative prices or rates over 100% from bad distributions | R3 bounded distributions |
| 11 | Absurd defaults for skipped questions dominate results | R4 per-question defaults, shown as guesses |
| 12 | Zero-data trap: 0 successes from 600 plus a vague prior | R17 Beta–Binomial. The prior choice is shown to the owner |
| 13 | Learning double-counts data or applies it to the wrong plan | R17 raw observations, tagged with lever settings |
| 14 | One lucky month counts as a win | R9 rolling average |
| 15 | Streamlit reruns the script on every click and restarts the run | Engine in a background thread, results in `st.session_state`, no engine work at the top level of the script |
| 16 | Internet sneaks in (fonts, CDN) | Section 2, plus a review check: grep for `http` in app code |
| 17 | OneDrive locks or half-syncs saved JSON files | Write to a temp file, then `os.replace`. Always `encoding="utf-8"` (for the € sign) |
| 18 | Template doesn't fit the decision | Section 5 "only partly fits" message |
| 19 | Probabilities shown without their uncertainty | R14 ± shown on screen |

## 9. First test case (real numbers)

Website cold outreach to hotels: 9,600 contacts total; 600 received all 4 emails;
about 20% opened; **0 replies so far**; about €1,500 per website; goal 20 websites.
Levers and the remaining funnel numbers are collected in stage 2.

## 10. Build stages

| Stage | Build | Done when |
|---|---|---|
| 1 | Check existing code; project skeleton; Matrix theme shell | Keep/rewrite list exists; `pytest` and `streamlit run` work on an empty shell |
| 2 | Recipe + World (template from section 5), distributions, futures | A zero-width (fixed) case matches a hand calculation; delay tests pass; a statistical test matches the expected value |
| 3 | Judge + Explorer + finalists retest | Finds the known best plan on a small grid (checked by brute force) in ≥ 9 of 10 seeds; timing reported |
| 4 | Questionnaire | A run works with only the 5 core answers |
| 5 | Results screen + live "code running" view | The owner can explain a result without help |
| 6 | Learning + sensitivity view | New numbers visibly tighten the ranges |

## 11. How agents work

- Read this file, then the stage prompt, then the files the prompt names.
- Work only inside `C:\Users\Owner\OneDrive\Desktop\projects\Coding\SimulationWorld`.
  Other projects are **read-only**.
- Run on localhost only. **Do not commit, push or merge.** The lead handles git after
  the owner reviews. Work happens on the stage branch the prompt names, never on `main`.
- Write tests with pytest. Don't mark a stage done if any test fails; report the failure.
- If something in the plan looks wrong, say so in the report with a better option.
  Don't silently change the design.
- End with the report the stage prompt asks for.
