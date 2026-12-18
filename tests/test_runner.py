"""Runner tests: progress, stop, result."""

import time

from app.runner import Job, fake_job


def test_fake_job_reports_progress_and_result():
    job = Job(fake_job(seconds=0.5, tick=0.01))
    job.start()
    time.sleep(0.2)
    mid = job.snapshot()
    assert mid.state == "running"
    assert 0.0 < mid.fraction < 1.0
    assert any(line.startswith(">> try") for line in mid.log)
    job.join(5)
    end = job.snapshot()
    assert end.state == "done"
    assert end.fraction == 1.0
    assert end.result["stopped"] is False


def test_stop_halts_quickly_and_result_readable():
    job = Job(fake_job(seconds=30, tick=0.01))
    job.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    job.request_stop()
    job.join(5)
    assert time.monotonic() - t0 < 1.0
    snap = job.snapshot()
    assert snap.state == "stopped"
    assert snap.result["stopped"] is True
    assert snap.fraction < 1.0
    assert snap.log[-1] == ">> stopped by user"


def test_error_is_reported_not_raised():
    def boom(progress, should_stop):
        raise ValueError("bad")

    job = Job(boom)
    job.start()
    job.join(5)
    snap = job.snapshot()
    assert snap.state == "error"
    assert "ValueError" in snap.error
