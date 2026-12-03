"""The [responder] receiver: REINVENT's records in, platform metrics and checkpoints out."""

import json
import re
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reinvent_tracking as rtk

NAME_OK = re.compile(r"^[A-Za-z0-9_./:-]{1,100}$")


def post(url, record):
    request = urllib.request.Request(url, data=json.dumps(record).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=10).status


def rl(step, stage, score):
    return {"step": step, "stage": stage, "timestamp": 0.0,
            "components": {"total_score": score, "Tanimoto similarity:Tanimoto similarity": 0.3, "QED:QED": 0.5,
                           "QED:QED (raw)": 0.5, "x:y (raw)": "value_mapped"},
            "learning": {"prior NLL": 30.0, "agent NLL": 29.0}, "fraction_valid_smiles": 0.95}


def tl(epoch, validation, path):
    return {"epoch": epoch, "model_path": path,
            "learning_mean": {"training": 40.0 - epoch, "validation": validation, "sampled": 33.0}}


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("TAMARIND_OBJECTIVE", raising=False)
    (tmp_path / "work").mkdir()
    return tmp_path


def records(tmp_path):
    path = tmp_path / "run" / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def test_rl_steps_continue_across_stages_and_tl_epochs_follow(run_dir):
    tracker = rtk.Tracker(run_dir / "work", {"modelType": "reinvent"}, total_rl_steps=6)
    with rtk.Responder(tracker) as responder:
        for stage in (1, 2):
            for step in (1, 2, 3):
                assert post(responder.url, rl(step, stage, 0.1 * step)) == 200
        for epoch in (1, 2):
            (run_dir / "work" / f"m.{epoch}.chkpt").write_text("w")
            post(responder.url, tl(epoch, 30.0 + epoch, f"m.{epoch}.chkpt"))
    stepped = [r for r in records(run_dir) if "step" in r]
    steps = [r["step"] for r in stepped]
    assert steps == sorted(steps) and len(set(steps)) == len(steps), "one increasing step axis, no repeats"
    names = {k for r in stepped for k in r if k not in ("step", "time")}
    assert all(NAME_OK.match(n) for n in names)
    assert {"rl/score", "rl/nll_agent", "rl/valid_fraction", "val/nll", "train/nll", "epoch"} <= names
    assert "rl/score/Tanimoto_similarity:Tanimoto_similarity" in names
    assert not any("(raw)" in n or "raw" in n for n in names), "raw component values are not logged"
    assert max(r["step"] for r in stepped if "rl/score" in r) < min(r["step"] for r in stepped if "val/nll" in r)


def test_only_an_improving_epoch_is_checkpointed_and_it_holds_the_model(run_dir):
    tracker = rtk.Tracker(run_dir / "work", {"modelType": "reinvent", "priorVariant": "standard"})
    with rtk.Responder(tracker) as responder:
        for epoch, validation in enumerate([40.0, 30.0, 35.0], 1):
            (run_dir / "work" / f"m.{epoch}.chkpt").write_text(f"epoch {epoch}")
            post(responder.url, tl(epoch, validation, f"m.{epoch}.chkpt"))
    assert tracker.best.value == 30.0 and tracker.n_checkpoints == 2
    saved = [json.loads(line) for line in (run_dir / "run" / "checkpoints.jsonl").read_text().splitlines()]
    best = min(saved, key=lambda r: r["metrics"]["val/nll"])
    directory = run_dir / "run" / best["path"]
    assert (directory / rtk.MODEL_FILENAME).read_text() == "epoch 2"
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["modelType"] == "reinvent" and sidecar["epoch"] == 2


def test_a_bad_report_never_breaks_the_reply(run_dir):
    tracker = rtk.Tracker(run_dir / "work", {"modelType": "reinvent"})
    with rtk.Responder(tracker) as responder:
        request = urllib.request.Request(responder.url, data=b"not json", method="POST")
        assert urllib.request.urlopen(request, timeout=10).status == 200
        # a TL record whose chkpt is missing is reported, answered, and simply has no checkpoint
        assert post(responder.url, tl(1, 30.0, "missing.chkpt")) == 200
    assert tracker.n_checkpoints == 0


@pytest.mark.parametrize("mode", ["no model file", "the save raises"])
@pytest.mark.parametrize(
    ("validation", "failing", "best", "saved"),
    [
        pytest.param([40.0, 30.0, 35.0], {2}, (35.0, 3), [1, 3], id="the best epoch fails after an earlier success"),
        pytest.param([40.0, 35.0], {1}, (35.0, 2), [2], id="the first epoch fails"),
        pytest.param([40.0, 30.0], {1, 2}, (None, None), [], id="every epoch fails"),
    ],
)
def test_an_epoch_whose_checkpoint_fails_is_not_the_best(run_dir, monkeypatch, mode, validation, failing, best, saved):
    """`best` is what finish() scores and what later epochs are compared with, so it must only ever hold an epoch that was saved: an
    unavailable epoch neither blocks the later (still better than the saved) epochs nor gets its metrics logged as the final score."""
    real = rtk.tm_track.save_checkpoint

    def save_checkpoint(step, metrics, save_fn, sidecar=None, **kwargs):
        if mode == "the save raises" and step in failing:
            raise OSError("no space left on device")
        return real(step, metrics, save_fn, sidecar, **kwargs)

    monkeypatch.setattr(rtk.tm_track, "save_checkpoint", save_checkpoint)
    tracker = rtk.Tracker(run_dir / "work", {"modelType": "reinvent"})
    for epoch, value in enumerate(validation, 1):
        if not (mode == "no model file" and epoch in failing):
            (run_dir / "work" / f"m.{epoch}.chkpt").write_text(f"epoch {epoch}")
        tracker.handle(tl(epoch, value, f"m.{epoch}.chkpt"))

    assert (tracker.best.value, tracker.best.step) == best
    assert tracker.n_checkpoints == len(saved)
    assert tracker.best_train_nll == (None if not saved else 40.0 - saved[-1])  # the saved best epoch's training NLL, never a failed one's
    path = run_dir / "run" / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    assert [r["step"] for r in records] == saved
