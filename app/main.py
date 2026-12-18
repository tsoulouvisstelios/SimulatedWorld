"""SimulationWorld entry point: python -m streamlit run app/main.py

Stage 1 shell: a fake ~10 s run with a live terminal log. No engine work at script level;
the job lives in st.session_state so other widgets never restart it.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import runner, theme  # noqa: E402

st.set_page_config(page_title="SIMULATION WORLD", layout="wide", initial_sidebar_state="collapsed")
theme.apply()

st.title("SIMULATION WORLD")
st.caption("Compare choices through 1,000 possible futures. Stage 1 shell: the run below is fake.")

job: "runner.Job | None" = st.session_state.get("job")
running = job is not None and job.running

col_run, col_stop, _ = st.columns([1, 1, 4])
if col_run.button("RUN", disabled=running, key="run_btn"):
    job = runner.Job(runner.fake_job(seconds=10.0))
    st.session_state["job"] = job
    job.start()
    st.rerun()
if col_stop.button("STOP", disabled=not running, key="stop_btn") and job is not None:
    job.request_stop()

# Proof that clicking other widgets does not restart the run.
st.checkbox("Unrelated widget (clicking it must not restart the run)", key="demo_check")


@st.fragment(run_every=0.3 if running else None)
def live_view() -> None:
    j = st.session_state.get("job")
    if j is None:
        st.markdown(theme.terminal_html([]), unsafe_allow_html=True)
        return
    snap = j.snapshot()
    st.markdown(theme.progress_html(snap.fraction, f"tries {snap.tries}"), unsafe_allow_html=True)
    st.markdown(theme.terminal_html(snap.log), unsafe_allow_html=True)
    if snap.state == "error":
        st.error(snap.error)
    if snap.state != "running" and running:
        st.rerun()  # full rerun once, so RUN/STOP enable states refresh


live_view()

if job is not None and not running:
    snap = job.snapshot()
    if snap.state == "done":
        st.success(f"Run finished after {snap.result['tries']} tries.")
    elif snap.state == "stopped":
        st.warning(f"Run stopped after {snap.result['tries']} tries.")
