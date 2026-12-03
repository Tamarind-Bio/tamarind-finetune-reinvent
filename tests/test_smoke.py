"""CPU smoke: the REAL train.py and predictor.py, then the conformance checker, against either

  * `fake`: tests/fake_reinvent.py standing in for the `reinvent` CLI (always runs, needs no torch), or
  * `real`: the installed REINVENT4 on CPU with the baked prior (runs when `reinvent` is on PATH and
    $REINVENT_PRIOR_DIR/reinvent.prior exists; slow, a few minutes).

Everything the code reads is generated here; no data file is committed.
"""

import csv
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_reinvent.py"

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CC(=O)Nc1ccc(O)cc1", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1", "CC(C)NCC(O)COc1cccc2ccccc12", "OC(=O)c1ccccc1O", "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "NC(=O)c1ccccc1", "c1ccc2c(c1)[nH]c1ccccc12", "CN1CCC[C@H]1c1cccnc1", "OC1=CC=CC=C1", "CCOC(=O)c1ccc(N)cc1",
    "NC(=O)c1ccc(cc1)S(N)(=O)=O", "CC(N)Cc1ccccc1", "Cn1cnc2c1c(=O)[nH]c(=O)n2C", "CC(C)CC(N)C(O)=O",
    "Nc1ncnc2[nH]cnc12", "CC(O)C(=O)O", "Cc1ccccc1N",
]
STAGES = [
    {"max_steps": 3, "min_steps": 0, "max_score": 1.0, "termination": "simple",
     "scoringComponents": [{"type": "QED", "enabled": True, "weight": 1.0}]},
    {"max_steps": 3, "min_steps": 0, "max_score": 1.0, "termination": "simple",
     "scoringComponents": [{"type": "QED", "enabled": True, "weight": 0.5},
                           {"type": "MolecularWeight", "enabled": True, "weight": 0.5,
                            "transform": "double_sigmoid", "low": 250, "high": 450}]},
]


def _run(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, **kwargs)


def _real_available() -> bool:
    prior = Path(os.environ.get("REINVENT_PRIOR_DIR", "/opt/reinvent/priors")) / "reinvent.prior"
    return shutil.which("reinvent") is not None and prior.is_file() and os.environ.get("FAKE_ONLY") != "1"


@pytest.fixture(params=["fake", pytest.param("real", marks=pytest.mark.skipif(
    not _real_available(), reason="REINVENT4 and its prior are not installed"))])
def backend(request, tmp_path):
    env = dict(os.environ)
    if request.param == "fake":
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        exe = bin_dir / "reinvent"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
        env["REINVENT_DEVICE"] = "cpu"
    else:
        env["REINVENT_DEVICE"] = "cpu"
    env.pop("TAMARIND_MODE", None)
    return request.param, env


def _inputs(tmp_path: Path, **extra) -> dict:
    data = tmp_path / "train.csv"
    with open(data, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["SMILES", "name"])
        writer.writerows([[smi, f"m{i}"] for i, smi in enumerate(SMILES)])
    stages = tmp_path / "stages.json"
    stages.write_text(json.dumps(STAGES))
    return {"data": str(data), "smilesCol": "SMILES", "stages": str(stages), "batch_size": "10", "num_epochs": "3",
            **{k: str(v) for k, v in extra.items()}}


def _train(tmp_path: Path, env: dict, **inputs) -> subprocess.CompletedProcess:
    run_dir = tmp_path / "run"
    run_env = {**env, "TAMARIND_RUN_DIR": str(run_dir), "TAMARIND_HYPERPARAMETERS": "", **_inputs(tmp_path, **inputs)}
    return _run([sys.executable, "train.py"], cwd=ROOT, env=run_env)


def _registered_dir(run_dir: Path, objective: str = "val/nll", mode: str = "min") -> Path:
    """The directory the worker registers: the best checkpoint by the objective, else the latest."""
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    records = [r for r in records if (run_dir / r["path"]).is_dir() and any((run_dir / r["path"]).iterdir())]
    scored = [r for r in records if isinstance((r.get("metrics") or {}).get(objective), (int, float))]
    pick = (min if mode == "min" else max)
    chosen = pick(scored, key=lambda r: r["metrics"][objective]) if scored else records[-1]
    return run_dir / chosen["path"]


def _predict(weights: Path, env: dict, out: Path, **inputs) -> subprocess.CompletedProcess:
    args = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:ReinventPredictor",
            "--weights", str(weights), "--out", str(out)]
    for key, value in inputs.items():
        args += ["--input", f"{key}={value}"]
    return _run(args, cwd=ROOT, env={**env, "TAMARIND_RUN_DIR": str(out.parent / "predrun")})


def test_denovo_training_reports_what_the_platform_reads_and_the_predictor_serves_it(tmp_path, backend):
    _, env = backend
    done = _train(tmp_path, env)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    run_dir = tmp_path / "run"

    check = _run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/nll:min",
         "--require-file", "tamarind_sidecar.json", "--require-file", "reinvent.model",
         "--source", "train.py", "predictor.py"],
        cwd=ROOT)
    assert check.returncode == 0, check.stdout + check.stderr

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {key for record in metrics for key in record}
    assert {"rl/score", "rl/nll_agent", "val/nll", "train/nll"} <= names
    assert (run_dir / "datasets.jsonl").is_file(), "the transfer-learning split was not recorded"
    roles = {json.loads(line)["role"] for line in (run_dir / "datasets.jsonl").read_text().splitlines() if line}
    assert roles == {"train", "validation"}

    weights = _registered_dir(run_dir)
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["modelType"] == "reinvent" and sidecar["priorVariant"] == "standard"
    assert sidecar["stage"] == "transfer_learning" and (weights / "reinvent.model").is_file()

    out = tmp_path / "preds.csv"
    served = _predict(weights, env, out, numDesigns=5)
    assert served.returncode == 0, served.stdout[-2000:] + served.stderr[-3000:]
    with open(out) as handle:
        rows = list(csv.DictReader(handle))
    assert rows and {"SMILES", "SMILES_state", "NLL"} <= set(rows[0])
    verdict = _run([sys.executable, "dev/check_conformance.py", str(run_dir), "--predictions", str(out),
                              "--columns", "SMILES,SMILES_state,NLL"], cwd=ROOT)
    assert verdict.returncode == 0, verdict.stdout


def test_a_best_epoch_is_registered_not_the_last_one(tmp_path, backend):
    name, env = backend
    if name != "fake":
        pytest.skip("the fake's validation curve is scripted: it falls to epoch 2, then rises")
    done = _train(tmp_path, env, num_epochs=5)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    run_dir = tmp_path / "run"
    sidecar = json.loads((_registered_dir(run_dir) / "tamarind_sidecar.json").read_text())
    assert sidecar["epoch"] == 2
    final = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert any(record.get("final/best_step") for record in final)


def test_conditioned_model_type_has_no_validation_and_registers_the_last_rl_checkpoint(tmp_path, backend):
    name, env = backend
    if name != "fake":
        pytest.skip("a real mol2mol run needs the 80 MB mol2mol prior")
    smi = tmp_path / "rl.smi"
    smi.write_text("\n".join(SMILES[:3]) + "\n")
    done = _train(tmp_path, env, modelType="mol2mol", rlSmilesFile=smi)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    run_dir = tmp_path / "run"
    weights = _registered_dir(run_dir)
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["modelType"] == "mol2mol" and sidecar["stage"] == "rl"
    assert not (run_dir / "datasets.jsonl").exists()

    # a conditioned model refuses to sample without an input SMILES file ...
    refused = _predict(weights, env, tmp_path / "p.csv", numDesigns=3)
    assert refused.returncode != 0 and "requires an input SMILES file" in refused.stderr
    # ... and samples with one
    served = _predict(weights, env, tmp_path / "p.csv", numDesigns=3, inferenceSmilesFile=smi)
    assert served.returncode == 0, served.stderr[-3000:]


def test_a_missing_training_csv_is_an_input_error_not_a_traceback(tmp_path, backend):
    _, env = backend
    run_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "run"), "TAMARIND_HYPERPARAMETERS": "", "modelType": "reinvent"}
    done = _run([sys.executable, "train.py"], cwd=ROOT, env=run_env)
    assert done.returncode == 2 and "needs the training data CSV" in done.stderr
