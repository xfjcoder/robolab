"""End to end: real detached supervisors running tests/fake_train.py."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from robolab import runs

HERE = Path(__file__).parent
FAKE = [sys.executable, str(HERE / "fake_train.py")]
SCORE = f"{sys.executable} -c \"print('SCORE:', open('{{ckpt}}').read())\""


@pytest.fixture(autouse=True)
def fast(monkeypatch, tmp_path):
    monkeypatch.setenv("ROBOLAB_POLL", "0.2")
    monkeypatch.setenv("ROBOLAB_INDEX", str(tmp_path / "index"))


def watch(**kw):
    return dict(ckpt="ck/*.txt", score=SCORE, every=0.2, **kw)


def test_done_and_exit_code(tmp_path):
    runs.launch("ok", FAKE + ["ck", "0.1,0.2", "0.1"], root=tmp_path)
    runs.launch("bad", FAKE + ["ck2", "0.1", "0.1", "3"], root=tmp_path)
    S = runs.wait(["ok", "bad"], root=tmp_path, poll=0.2, timeout=60)
    assert S["ok"]["state"] == "done" and S["ok"]["exit_code"] == 0
    assert S["bad"]["state"] == "failed" and S["bad"]["exit_code"] == 3
    log = Path(runs.read_json(runs.run_dir("ok", tmp_path) / "spec.json")["log"]).read_text()
    assert "step 2000 score 0.2" in log


def test_scores_every_checkpoint_including_last(tmp_path):
    runs.launch("w", FAKE + ["ck", "0.3,0.9,0.5", "0.3"], root=tmp_path, watch=watch())
    st = runs.wait(["w"], root=tmp_path, poll=0.2, timeout=60)["w"]
    assert st["state"] == "done"
    rows = [json.loads(l) for l in (runs.run_dir("w", tmp_path) / "scores.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1000, 2000, 3000]
    assert st["best"]["score"] == 0.9 and st["best"]["step"] == 2000


def test_no_progress_stops_early(tmp_path):
    runs.launch("np", FAKE + ["ck", ",".join(["0.5", "0.9"] + ["0.4"] * 30), "0.3"], root=tmp_path,
                watch=watch(no_progress=3))
    st = runs.wait(["np"], root=tmp_path, poll=0.2, timeout=60)["np"]
    assert st["state"] == "stopped" and st["reason"].startswith("no_progress")
    assert st["hours"] * 3600 < 30                    # long before the 32 checkpoints were written
    assert not runs.alive(st["pid"])


def test_stall_and_user_stop(tmp_path):
    runs.launch("stall", FAKE + ["ck", "0.1,0.2,0.3", "0.1", "0", "1"], root=tmp_path, watch=dict(stall_min=0.05))
    runs.launch("user", FAKE + ["ck2", ",".join(["0.1"] * 100), "1"], root=tmp_path)
    time.sleep(1)
    runs.request_stop("user", tmp_path)
    S = runs.wait(["stall", "user"], root=tmp_path, poll=0.2, timeout=60)
    assert S["stall"]["state"] == "stopped" and S["stall"]["reason"].startswith("stall")
    assert S["user"]["state"] == "stopped" and S["user"]["reason"] == "stopped: user"


def test_kills_worker_processes(tmp_path):
    """A run's worker processes (multiprocessing pools, shells) die with it."""
    script = "import subprocess, time; subprocess.Popen(['sleep', '300']); time.sleep(300)"
    runs.launch("tree", [sys.executable, "-c", script], root=tmp_path)
    time.sleep(1)
    pid = runs.status("tree", tmp_path)["pid"]
    kids = subprocess.run(["pgrep", "-g", str(pid)], capture_output=True, text=True).stdout.split()
    assert len(kids) >= 2
    runs.request_stop("tree", tmp_path)
    runs.wait(["tree"], root=tmp_path, poll=0.2, timeout=60)
    time.sleep(0.5)
    assert not any(runs.alive(int(k)) for k in kids)


def test_lost_supervisor_and_refuse_duplicates(tmp_path):
    runs.launch("long", FAKE + ["ck", ",".join(["0.1"] * 100), "1"], root=tmp_path)
    with pytest.raises(RuntimeError):
        runs.launch("long", FAKE, root=tmp_path)
    st = runs.status("long", tmp_path)
    os.kill(st["supervisor"], 9)                      # supervisor dies hard (OOM, reboot...)
    time.sleep(0.5)
    assert runs.status("long", tmp_path)["state"] == "lost"
    os.killpg(st["pid"], 9)
    with pytest.raises(RuntimeError):
        runs.launch("long", FAKE, root=tmp_path)      # finished runs are not overwritten silently
    runs.launch("long", FAKE + ["ck", "0.1", "0.1"], root=tmp_path, replace=True)
    assert runs.wait(["long"], root=tmp_path, poll=0.2, timeout=60)["long"]["state"] == "done"


def test_sweep_respects_par_and_ranks(tmp_path):
    env = dict(os.environ, ROBOLAB_POLL="0.2")
    cmd = [sys.executable, "-m", "robolab.cli", "sweep", "pilot", "--grid", "s=0.2,0.9,0.5", "--grid", "k=1,2",
           "--par", "2", "--log-dir", "logs", "--ckpt", "ck_{name}/*.txt", "--score", SCORE, "--every", "0.2",
           "--", *FAKE, "ck_{name}", "{s},{s}", "0.3"]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    st = runs.wait(["pilot"], root=tmp_path, poll=0.3, timeout=120)["pilot"]
    assert st["state"] == "done"
    kids = [n for n in runs.list_runs(tmp_path) if n.startswith("pilot.")]
    assert len(kids) == 6
    spans = [(runs.status(n, tmp_path)["start"], runs.status(n, tmp_path)["end"]) for n in kids]
    for t, _ in spans:                                # never more than 2 at once
        assert sum(a <= t + 1e-6 and t < b for a, b in spans) <= 2
    log = Path(runs.read_json(runs.run_dir("pilot", tmp_path) / "spec.json")["log"]).read_text()
    ranking = log.split("ranking:")[1].split()
    assert ranking[0].startswith("pilot.s=0.9")
    assert (tmp_path / "logs" / "pilot.s=0.2.k=1.out").exists()


def test_cli_status_and_rate(tmp_path):
    env = dict(os.environ, ROBOLAB_POLL="0.2")
    lab = [sys.executable, "-m", "robolab.cli"]
    subprocess.run(lab + ["run", "a", "--", *FAKE, "ck", "0.1", "0.1"], cwd=tmp_path, env=env, check=True)
    r = subprocess.run(lab + ["wait", "a", "--poll", "0.2"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "done" in r.stdout and "step 1000" in r.stdout
    r = subprocess.run(lab + ["status", "--json"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert json.loads(r.stdout)["a"]["state"] == "done"
    r = subprocess.run(lab + ["rate", "93", "120", "80", "120"], capture_output=True, text=True)
    assert "could be zero" in r.stdout


def test_find_root_and_global(tmp_path):
    env = dict(os.environ, ROBOLAB_POLL="0.2")
    lab = [sys.executable, "-m", "robolab.cli"]
    proj = tmp_path / "proj"
    (proj / "sub" / "deep").mkdir(parents=True)
    subprocess.run(lab + ["run", "r1", "--", *FAKE, "ck", "0.1", "0.1"], cwd=proj, env=env, check=True)
    r = subprocess.run(lab + ["wait", "r1", "--poll", "0.2"], cwd=proj / "sub" / "deep", env=env, capture_output=True,
                       text=True)
    assert r.returncode == 0 and "r1" in r.stdout          # found from a subdirectory
    r = subprocess.run(lab + ["status", "--global"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "proj/r1" in r.stdout
    r = subprocess.run(lab + ["stop", "nope"], cwd=proj, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and r.stderr.strip() == "lab: no run nope"
