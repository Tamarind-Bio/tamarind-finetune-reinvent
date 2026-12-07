"""The [responder] receiver: REINVENT's records in, platform metrics and checkpoints out."""

import getpass
import importlib.util
import json
import logging
import os
import pwd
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


def _chosen_checkpoint(run_dir):
    """The checkpoint the platform would register: the best recorded directory (by the objective) that still holds a file."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    path = run_dir / "run" / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return checker.chosen_checkpoint(records, ("val/nll", "min"), run_dir / "run")


@pytest.mark.parametrize("mode", ["no model file", "the save raises", "the copy dies part-way", "the sidecar write fails"])
@pytest.mark.parametrize(
    ("validation", "failing", "best", "saved"),
    [
        pytest.param([40.0, 30.0, 35.0], {2}, (35.0, 3), [1, 3], id="the best epoch fails after an earlier success"),
        pytest.param([40.0, 35.0], {1}, (35.0, 2), [2], id="the first epoch fails"),
        pytest.param([40.0, 30.0], {1, 2}, (None, None), [], id="every epoch fails"),
    ],
)
def test_an_epoch_whose_checkpoint_fails_is_not_the_best_and_leaves_nothing_to_register(
    run_dir, monkeypatch, mode, validation, failing, best, saved
):
    """`best` is what finish() scores and what later epochs are compared with, so it must only ever hold an epoch that was saved: an
    unavailable epoch neither blocks the later (still better than the saved) epochs nor gets its metrics logged as the final score.
    And tm.checkpoint has already recorded the failed epoch's directory with its (better) val/nll, so whatever the failed save left in
    it (half a model, or a whole model without its sidecar) would be registered instead of the last good checkpoint: nothing may stay."""
    import errno
    import shutil

    monkeypatch.setenv("TAMARIND_OBJECTIVE", json.dumps({"metric": "val/nll", "mode": "min"}))
    real_save, real_copy, real_sidecar = rtk.tm_track.save_checkpoint, shutil.copyfile, rtk.tm_track.write_sidecar

    def save_checkpoint(step, metrics, save_fn, sidecar=None, **kwargs):
        if mode == "the save raises" and step in failing:
            raise OSError("no space left on device")
        return real_save(step, metrics, save_fn, sidecar, **kwargs)

    def copyfile(src, dst, **kwargs):
        if mode == "the copy dies part-way" and int(Path(src).name.split(".")[1]) in failing:
            Path(dst).write_text("half a mod")  # the bytes that made it before the disk filled
            raise OSError(errno.ENOSPC, "no space left on device")
        return real_copy(src, dst, **kwargs)

    def write_sidecar(directory, payload, *args, **kwargs):
        if mode == "the sidecar write fails" and payload["epoch"] in failing:
            (Path(directory) / "tamarind_sidecar.json").write_text("{")  # the model is whole; the sidecar is not
            raise OSError(errno.EROFS, "read-only file system")
        return real_sidecar(directory, payload, *args, **kwargs)

    monkeypatch.setattr(rtk.tm_track, "save_checkpoint", save_checkpoint)
    monkeypatch.setattr(rtk.shutil, "copyfile", copyfile)
    monkeypatch.setattr(rtk.tm_track, "write_sidecar", write_sidecar)
    tracker = rtk.Tracker(run_dir / "work", {"modelType": "reinvent"})
    for epoch, value in enumerate(validation, 1):
        if not (mode == "no model file" and epoch in failing):
            (run_dir / "work" / f"m.{epoch}.chkpt").write_text(f"epoch {epoch}")
        tracker.handle(tl(epoch, value, f"m.{epoch}.chkpt"))

    assert (tracker.best.value, tracker.best.step) == best
    assert tracker.n_checkpoints == len(saved)
    assert tracker.best_train_nll == (None if not saved else 40.0 - saved[-1])  # the saved best epoch's training NLL, never a failed one's
    chosen = _chosen_checkpoint(run_dir)
    if not saved:
        assert chosen is None, chosen  # nothing registers: finish() ships the last epoch instead
        return
    directory = Path(chosen[0])
    expected = min(saved, key=lambda epoch: validation[epoch - 1])  # the best epoch that was SAVED
    assert (directory / rtk.MODEL_FILENAME).read_text() == f"epoch {expected}"  # a whole model, not a partial one
    assert json.loads((directory / "tamarind_sidecar.json").read_text())["epoch"] == expected  # and its sidecar is there


@pytest.mark.parametrize("present", [{}, {"USER": "someone"}, {"LOGNAME": "someone"}])
def test_reinvent_always_finds_a_user_name_when_the_uid_has_no_passwd_entry(monkeypatch, present):
    """Staging 2026-12-03: the EKS pod runs as uid 1000 with no passwd entry, and REINVENT's start-up getpass.getuser()
    died with KeyError before the predictor read its configuration."""
    for name in rtk.USER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in present.items():
        monkeypatch.setenv(name, value)

    def no_entry(uid):
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr(pwd, "getpwuid", no_entry)
    env = rtk.reinvent_env()
    monkeypatch.setattr(os, "environ", env)  # what the child process sees; getpass reads os.environ
    assert getpass.getuser() == next(iter(present.values()), "tamarind")
    assert env["NO_PROXY"] == "127.0.0.1,localhost" and env["no_proxy"] == "127.0.0.1,localhost"


def load_quiet_hook():
    """rdkit_quiet/sitecustomize.py as a module. Importing it runs the hook, which does nothing without RDKit (CI has none)."""
    path = rtk.QUIET_RDKIT_DIR / "sitecustomize.py"
    spec = importlib.util.spec_from_file_location("rdkit_quiet_sitecustomize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("message", "kept"),
    [
        ("[00:22:12] DEPRECATION WARNING: please use MorganGenerator", False),  # what a staging run's log was full of
        ("DEPRECATION WARNING: please use MorganGenerator", False),
        ("[00:22:12] SMILES Parse Error: syntax error while parsing: c1ccccc1C(", True),
        ("[00:22:12] DEPRECATION WARNING: another function is deprecated", True),  # only the Morgan one is dropped
        ("[00:22:12] WARNING: not removing hydrogen atom without neighbors", True),
        ("", True),
    ],
)
def test_the_rdkit_filter_drops_only_the_morgan_deprecation_warning(message, kept):
    record = logging.LogRecord("rdkit", logging.WARNING, __file__, 0, message, None, None)
    assert load_quiet_hook().DropMorganDeprecation().filter(record) is kept


@pytest.mark.parametrize("pythonpath", [None, "", "/opt/extra", f"/opt/a{os.pathsep}/opt/b"])
def test_reinvent_processes_start_with_the_rdkit_filter_ahead_of_any_existing_pythonpath(monkeypatch, pythonpath):
    """Python imports `sitecustomize` from the first PYTHONPATH entry that has one, so ours leads and the caller's entries follow."""
    if pythonpath is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", pythonpath)
    quiet = str(rtk.QUIET_RDKIT_DIR)
    assert (rtk.QUIET_RDKIT_DIR / "sitecustomize.py").is_file()
    assert rtk.reinvent_env()["PYTHONPATH"] == os.pathsep.join(p for p in (quiet, pythonpath) if p)
