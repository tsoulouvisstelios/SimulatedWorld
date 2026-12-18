# SimulationWorld

Local Windows app that compares business decisions by playing each candidate plan
through 1,000 possible futures. It does not predict; it compares choices.
No internet, no API keys at runtime.

## Run

    pip install -r requirements.txt
    python -m streamlit run app/main.py
    python -m pytest

Stage 1 is a shell only: the RUN button fakes a run. Engine logic comes in later stages.
See docs/MASTER_BRIEF.md.
