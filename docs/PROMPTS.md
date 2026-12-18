# SimulationWorld — Agent prompts

How to use:
- Open a **new** Claude Code session with `SimulationWorld` as its folder.
- Paste **one** stage block (everything inside its box).
- When the agent finishes, paste its report to the lead session. The lead reviews it and handles git.

Agents read only the brief sections their prompt names, to save tokens.

---

## Stage 1 — Existing code check, skeleton, Matrix shell

```text
You are building stage 1 of SimulationWorld (local business simulation engine) in this folder.
Read docs/MASTER_BRIEF.md sections 2, 3, 7, 11 and skim section 4 (rules R1–R17).

GOAL
1. Audit existing code (READ-ONLY, change nothing there) and write docs/reuse-audit.md:
   table "piece | file:lines | keep/adapt/rewrite/drop | why (cite R-rules)".
   Code: C:\Users\Owner\OneDrive\Desktop\Investment-Optimizer\investment_optimizer\
   engine.py (annealing, read the working copy), monte_carlo.py, scorer.py, utils.py,
   app.py (Matrix CSS + rain ~lines 72-300, background thread + Stop pattern).
   Ignore the copy in projects\Coding\Investment-Optimizer.
2. Create the skeleton from brief section 3: empty engine/ modules (one-line docstrings),
   app/, data/questions.json = {"core": [], "optional": {}}, data/recipes/.gitkeep,
   .gitignore, requirements.txt (streamlit, numpy, scipy, pytest pinned to installed
   versions; pip install scipy if missing), short README.md, CLAUDE.md pointing to the brief.
3. app/theme.py (Matrix look, local fonts only, no http) + app/runner.py (background
   thread, thread-safe progress, stop flag) + app/main.py placeholder: title
   SIMULATION WORLD, RUN button that fakes ~10s of progress with a live terminal log
   ">> try 412 | temp 0.031 | best 0.71 | P(win) 64% | P(disaster) 3.1%", progress bar, STOP.

TESTS
tests/test_smoke.py: all engine modules import; no "streamlit" in engine/; no "http" in app/ or engine/.
tests/test_runner.py: fake job reports progress, stops on request, result readable after.

GIT: git init, switch to branch stage-1-setup. Do NOT commit or push.
DO NOT: write engine logic, touch other folders, load anything from the internet, use emojis.

DONE WHEN: pytest passes; `python -m streamlit run app/main.py` shows the Matrix look,
RUN streams the log, STOP halts within ~1s, clicking other widgets doesn't restart the run.

REPORT (short): audit table; anything wrong in the brief; files created; pytest summary line;
package versions; anything not done.
```

---

## Stage 2 — Recipe, distributions, futures, World

```text
You are building stage 2 of SimulationWorld in this folder (branch stage-2-world; do NOT commit).
Read docs/MASTER_BRIEF.md sections 2, 3, 4 (R1–R9, R12), 5, 9, and docs/reuse-audit.md.

GOAL
- engine/distributions.py: fixed, beta, lognormal, PERT; each from (low, high, sureness)
  and from mean; inverse-CDF sampling from given uniforms. No clipped normals (R3).
- engine/recipe.py: dataclasses Recipe, Input (distribution + is_guess + source),
  Lever (current, min, max, step or options), Win, Disaster; to/from JSON (utf-8, atomic write).
- engine/futures.py: Futures.draw(recipe, n=1000, seed) -> all randomness pre-drawn,
  shapes depend on recipe only, never on the plan (R1, R2).
- engine/world.py: simulate(recipe, plan, futures) -> arrays (futures, months): cash,
  revenue, costs, sales, customers, profit; plus per-future flags (R8). Vectorised over
  futures, loop over months (R5). Blocks from brief section 5: money, customers/funnel with
  finite pool (R6) and delays (R7), capacity/people, stock, risks. Win/disaster checks (R9).
- data/recipes/hotel_outreach.json: test case from section 9. Unknown numbers are marked
  is_guess with wide sensible ranges. List every guess you made in the report.

TESTS (tests/test_world.py, test_distributions.py, test_futures.py)
- All-fixed recipe matches a hand calculation written in the test as a month-by-month table.
- One test per delay (contact-to-sale, payment, stock lead time), checking the exact month.
- Finite pool runs out; capacity caps sales; cash<0 triggers disaster on the path, not just at the end.
- Same seed + plan -> identical output; two plans see identical futures.
- With randomness, the simulated mean is within 2% of the analytic expected value.
- Distributions never produce negative money or rates outside 0-1.

DO NOT: write Judge/Explorer/UI, import streamlit in engine/, touch other projects.
DONE WHEN: all tests pass; a fixed case matches the hand calculation.
REPORT (short): files; pytest summary; time for 1 plan x 1000 futures x 12 and x 60 months;
hotel recipe guesses; anything in the brief that was wrong.
```

---

## Stage 3 — Judge, Explorer, finalists

```text
You are building stage 3 of SimulationWorld in this folder (branch stage-3-search; do NOT commit).
Read docs/MASTER_BRIEF.md section 4 (R10–R15) and section 8. Read engine/ code from stage 2.

GOAL
- engine/judge.py: judge(recipe, plan, futures) -> score (R11 formula), P(win), P(disaster),
  closeness, upside, most common failure flag. Search mode uses the penalty (R10).
- engine/explorer.py: grid of plans (R12). Exhaustive if <= 3000 plans, else annealing (R13):
  one-lever moves, automatic start temperature, stop after 300 no-improvement tries, a max
  number of tries, a time limit or a stop flag. Score cache by plan. Archive of all tried plans.
  progress_callback(dict) every N tries, for the live log.
- engine/finalists.py: top 10 distinct plans retested on fresh futures (new seed, 10,000),
  hard disaster limit applied after retest, +/- shown, doing-nothing always included,
  surprises (R15, max 3), "no plan meets your limit" case (R10).
- engine/run.py: run(recipe, seed, progress_callback, stop_check) -> RunResult (JSON-able).

TESTS
- Small grid with a known best plan (verified by brute force): annealing finds it in >= 9 of 10 seeds.
- The same plan scores identically twice; the cache hits.
- Stop flag ends the run within 1s.
- All plans fail the limit -> result says so, with the least-bad plans; no crash.
- Doing-nothing is always in the result.
- Retest numbers, not search numbers, decide the ranking.

DO NOT: change world.py behaviour (report bugs instead), build UI.
DONE WHEN: tests pass and timing is measured.
REPORT (short): pytest summary; timings (evals/sec, full hotel run time, futures x months used);
the score weights you settled on and why; risks found.
```

---

## Stage 4 — Questionnaire

```text
You are building stage 4 of SimulationWorld in this folder (branch stage-4-questions; do NOT commit).
Read docs/MASTER_BRIEF.md sections 4 (R3, R4), 6, 7. Read engine/recipe.py and engine/run.py.

GOAL
- data/questions.json: the 5 core questions + optional groups (money, customers, people,
  risks and luck). Each guess question has a 1-10 slider description table (text changes
  per value), a value mapping (log scale where sensible), a default range and a unit.
- engine/questionnaire.py: answers (dict) -> Recipe. Skipped -> default + is_guess (R4).
  "How sure" slider -> range width. Core question 1 becomes levers (from what to what, step).
- app/pages for the form, using app/theme.py. Live slider description. Save/load answers as JSON.
- A "template only partly fits" warning when an answer needs something the template lacks.

TESTS
- Only the 5 core answers -> valid Recipe -> engine.run completes.
- Slider 1 and 10 map to the table's ends; sureness changes width, not the centre.
- Every skipped input is flagged is_guess.
- Answers survive a JSON round trip.

DO NOT: change the engine maths; build the results screen.
DONE WHEN: a run works from only the 5 core answers, on localhost.
REPORT (short): pytest summary; screenshot paths or a description; any question that felt unclear.
```

---

## Stage 5 — Results screen and live run view

```text
You are building stage 5 of SimulationWorld in this folder (branch stage-5-results; do NOT commit).
Read docs/MASTER_BRIEF.md sections 1, 7 and 4 (R10, R14-R16). Read engine/run.py RunResult and app/runner.py.

GOAL
- Live run view: the engine runs in a background thread via app/runner.py. A Matrix terminal log
  from progress_callback (try, temp, best, P(win), P(disaster)). Progress bar. STOP button.
- Results screen, in plain English, no jargon:
  1. Top plans: lever values, P(win) and P(disaster) with +/-, compared with doing nothing.
  2. How each plan usually goes wrong (from the failure flags).
  3. Surprising plans to test small (a separate list).
  4. Which inputs were guesses.
  5. Which unknown matters most (engine/sensitivity.py, R16; build it here).
  6. "No plan meets your limit" message when that happens.
- Colours: green good, amber warning, red disaster. No emojis. No internet.

TESTS
- sensitivity ranking on a recipe where one input obviously dominates -> it ranks first.
- Results rendering helpers work on a saved RunResult fixture (no Streamlit needed).

DONE WHEN: on localhost, the owner can explain a result without help.
REPORT (short): pytest summary; how to run; what each section shows; known gaps.
```

---

## Stage 6 — Learning

```text
You are building stage 6 of SimulationWorld in this folder (branch stage-6-learning; do NOT commit).
Read docs/MASTER_BRIEF.md section 4 (R17) and section 9. Read engine/recipe.py and engine/distributions.py.

GOAL
- engine/learning.py: store raw observations (what, count, out of, period, lever settings).
  Posterior = prior + all observations, always recomputed (R17): Beta-Binomial for rates,
  Gamma-Poisson for counts, log-normal for money. An observation applies only to matching
  lever settings. Undo = delete the observation.
- UI: enter results, show each range before and after (width shrinks), "rerun" button.
- Hotel case: enter "600 sent, 0 replies" and show how the reply-rate range changes.

TESTS
- Adding data narrows the range; deleting it restores the prior exactly.
- 0 successes from 600 gives a sensible posterior (not 0%, not the prior mean).
- Observations under other lever settings don't change this plan's range.
- Saved observations survive a JSON round trip.

DONE WHEN: entering new numbers visibly tightens the ranges, and a rerun uses them.
REPORT (short): pytest summary; before/after numbers for the hotel reply rate; known gaps.
```
