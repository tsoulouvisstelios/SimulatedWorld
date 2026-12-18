# SimulationWorld - Handoff (written 2026-12-18, moving from Windows to Linux Mint)

Read this first, then `docs/MASTER_BRIEF.md` (source of truth, rules R1-R17), then
`docs/PROMPTS.md` (the stage prompts, pasted one per new Claude Code session).

## What the project is

Local app that compares business decisions: each candidate plan is played through
1,000 possible futures, the best plans are searched for, retested on fresh futures,
and compared with doing nothing. First test case: website cold outreach to hotels
(`data/recipes/hotel_outreach.json`). Python 3.12, numpy, scipy, streamlit, pytest.
No internet at runtime.

## Status by stage

| Stage | Build | Status |
|---|---|---|
| 1 | Reuse audit, skeleton, Matrix theme shell, background runner | Done. `docs/reuse-audit.md`, `app/theme.py`, `app/runner.py`, `app/main.py` (placeholder that fakes a run) |
| 2 | Distributions, recipe, futures, world | Done. `engine/distributions.py`, `recipe.py`, `futures.py`, `world.py`, hotel recipe, tests |
| 3 | Judge, explorer, finalists, run | Code and tests written (`judge.py`, `explorer.py`, `finalists.py`, `run.py`). Not yet reviewed by the owner against the stage 3 "done when" list (see below) |
| 4 | Questionnaire | NOT started. `data/questions.json` is still `{"core": [], "optional": {}}` |
| 5 | Results screen, live run view, `engine/sensitivity.py` | NOT started. `sensitivity.py` is a one-line stub. `app/main.py` is still the stage 1 fake-run placeholder |
| 6 | Learning (`engine/learning.py`) | NOT started, one-line stub |

Test state when this was written: `python -m pytest -q` -> **135 passed in 237 s**
(about 4 minutes; the stage 3 search tests are slow).

## What was NOT verified (do these first on the Linux machine)

- The stage 3 report (timings, evals/sec, final score weights, risks found) was
  delivered in the old chat and is lost. Re-measure: time one full hotel run with
  `engine.run.run(Recipe.load("data/recipes/hotel_outreach.json"), seed=0)`.
  Score weights in `engine/judge.py` are the brief's 0.60 / 0.20 / 0.20, penalty slope 10.
- Check stage 3 "done when" from the brief: annealing finds the brute-force best plan in
  >= 9 of 10 seeds on a small grid (look in `tests/test_explorer.py`).
- `streamlit run app/main.py` was not re-run after stage 3.
- The app was only ever run on Windows. `.claude/launch.json` uses `python` and port 8511;
  on Linux you may need `python3`.

## Decisions and facts that are not obvious from the code

- Work happens on stage branches, never `main`. The lead (the planning session) did the
  git work. Before this handoff there were **no commits at all**; everything was untracked
  on branch `stage-3-search`. The first commit made at handoff contains stages 1-3.
- `data/recipes/*.json` is gitignored (saved user runs), EXCEPT `hotel_outreach.json`,
  which tests need (`tests/test_recipe.py`, `tests/test_run.py`). The ignore file has an
  exception for it.
- Rules for agents (also in `CLAUDE.md`): engine never imports streamlit; no http or
  internet in `app/` or `engine/`; no emojis; do not commit/push/merge unless the owner asks.
- The Matrix look references the owner's old app at
  `C:\Users\Owner\OneDrive\Desktop\Investment-Optimizer\investment_optimizer\app.py`
  (Windows only, not in this repo). Everything needed from it is summarised in
  `docs/reuse-audit.md`; Matrix CSS and rain are already ported into `app/theme.py`.
- Use local fonts only (Consolas / Courier New / monospace). On Linux Mint use a fallback
  stack such as `'DejaVu Sans Mono', monospace`, still with no web fonts.
- Brief section 1 and 2 say "Windows 11". The code is plain Python and should run on
  Linux; update the wording in the brief if you want it to say so.
- `docs/plan.pdf` (product plan) and `docs/flow.png` (flow picture) are the owner's
  agreed reference; they are in the repo.

## How to continue

1. Clone the repo, `python3 -m venv .venv && source .venv/bin/activate`,
   `pip install -r requirements.txt`, `python -m pytest -q` (expect 135 passed).
2. Do the verification list above.
3. Run stage 4 next: open a new Claude Code session in the repo folder, paste the
   "Stage 4" block from `docs/PROMPTS.md`. Create branch `stage-4-questions` from the
   stage 3 branch first. Then stages 5 and 6 the same way.
4. Review each agent's report against the stage's "done when" before moving on.

## Pinned package versions (requirements.txt)

streamlit 1.64.0, numpy 2.5.3, scipy 1.18.1, pytest 9.1.1.

## Open questions for the owner

- Merge strategy: stage branches currently stack (stage 3 contains 1 and 2). Decide when
  to merge into `main`.
- Whether the brief should be updated to drop "Windows only".
