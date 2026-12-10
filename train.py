"""REINVENT4 finetuning (reinforcement learning, then transfer learning) as a Tamarind training tool.

A port of the built-in `reinvent-finetune` tool (tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8,
tool_scripts/run-reinvent-finetune.sh and inputs_utils/reinvent_finetune.py). Same order as the built-in tool:

  1. staged-learning RL against the prior (or the parent model), driven by the user's scoring stages;
  2. for model type `reinvent` only, transfer learning on the user's SMILES, starting from the last RL checkpoint.

REINVENT4 itself (v4.9.34, upstream tag v4.9) does the training; this file prepares its TOML configuration, starts a
local HTTP receiver for REINVENT's native [responder] reports (reinvent_tracking.py) and runs the `reinvent` CLI.

The model registered is the transfer-learning epoch with the lowest validation NLL (the built-in tool shipped the
last epoch). With a model type that has no transfer learning (mol2mol, libinvent, linkinvent, pepinvent) there is no
validation data and the model is the last RL stage checkpoint.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm

import reinvent_toml as rt
import tm_track
from reinvent_tracking import MODEL_FILENAME, Responder, Tracker, reinvent_env

TOOL = "reinvent-finetune"


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=3,
    timeout_hours=16,
    hyperparameters={
        "sigma": tm.Int(
            128,
            description="How strongly the scoring signal pulls the model toward high-reward molecules vs. staying "
            "close to the prior. Higher = more aggressive optimization but less chemical diversity.",
            display_name="RL reward strength (sigma)",
        ),
        "rate": tm.Float(
            0.0001,
            description="Learning rate for the RL updates. Not applied to the transfer-learning stage.",
            display_name="Learning rate",
        ),
        "batch_size": tm.Int(
            100,
            1,
            description="Batch size of the RL stage and of the transfer-learning stage.",
            display_name="Batch size",
        ),
        "max_steps": tm.Int(
            300,
            description="Max RL steps. Only used when no RL stages file is given; with stages, each stage's own "
            "max_steps applies.",
            display_name="Max RL steps (legacy)",
        ),
        "num_epochs": tm.Int(
            50,
            description="Passes through your training CSV in the supervised transfer-learning stage. Applies to "
            "model type reinvent only.",
            display_name="Fine-tuning epochs",
            conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "reinvent"}],
        ),
        "standardize_smiles": tm.Bool(
            True,
            description="Rewrite input SMILES to their canonical form before fine-tuning. Applies to model type "
            "reinvent only.",
            display_name="Canonicalize SMILES",
            conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "reinvent"}],
        ),
        "randomize_smiles": tm.Bool(
            True,
            description="Augment training data with randomized SMILES orderings for each molecule. Applies to "
            "model type reinvent only.",
            display_name="Randomize SMILES (augment)",
            conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "reinvent"}],
        ),
        "internal_diversity": tm.Bool(
            False,
            description="Computes the internal diversity of the molecules sampled at each reported epoch. It does "
            "NOT deduplicate the training set (REINVENT always removes duplicates). Model type reinvent only.",
            display_name="Report internal diversity",
            conditionals=[{"otherSettingName": "modelType", "checkType": "equals", "otherSettingValue": "reinvent"}],
        ),
    },
    objective=("val/nll", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/nll"},
        {"type": "curve", "metric": "train/nll"},
        {"type": "curve", "metric": "rl/score"},
        {"type": "curve", "metric": "rl/nll_agent"},
        {"type": "curve", "metric": "rl/valid_fraction"},
        {"type": "distribution", "metric": "val/nll"},
        {"type": "scatter", "metric": "val/nll", "x": "num_epochs"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    try:
        run(hp)
    except rt.TamarindInputError as exc:
        # A user input problem: say it once, plainly, instead of a traceback.
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None


# ------------------------------------------------------------------------------------------------ inputs


def _env(name: str, default: str = "") -> str:
    """A declared input. The platform exports every declared input (empty when the job left it out)."""
    value = os.environ.get(name, default)
    return default if value is None else str(value).strip()


def _json_input(name: str):
    path = _env(name)
    if not path:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise rt.TamarindInputError(f"Cannot read the {name} file: {exc}") from None
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        raise rt.TamarindInputError(f"The {name} file is not valid JSON: {exc}") from None


def build_config(hp: dict) -> dict:
    """The `config_dict` the vendored TOML generator reads: the built-in tool's Sequence, minus job plumbing."""
    model_type = _env("modelType", "reinvent") or "reinvent"
    cfg = {
        "modelType": model_type,
        "priorVariant": _env("priorVariant", "standard") or "standard",
        "smilesCol": _env("smilesCol", "SMILES") or "SMILES",
        "sigma": hp.get("sigma", 128),
        "rate": hp.get("rate", 0.0001),
        "batch_size": hp.get("batch_size", 100),
        "max_steps": hp.get("max_steps", 300),
        "num_epochs": hp.get("num_epochs", 50),
        "standardize_smiles": hp.get("standardize_smiles", True),
        "randomize_smiles": hp.get("randomize_smiles", True),
        "internal_diversity": hp.get("internal_diversity", False),
        "stages": _json_input("stages"),
        "diversityFilter": _json_input("diversityFilter"),
        "inception": _json_input("inception"),
    }
    if model_type not in rt.PRIOR_MAP:
        raise rt.TamarindInputError(f"REINVENT: unsupported model type {model_type!r}.")
    return cfg


def total_rl_steps(cfg: dict) -> int:
    """Upper bound of RL steps, to size the log decimation. Never raises."""
    try:
        stages = cfg.get("stages")
        if stages:
            return sum(int(stage.get("max_steps", 300)) for stage in stages if isinstance(stage, dict))
        return int(cfg.get("max_steps", 300))
    except (TypeError, ValueError, AttributeError):
        return 0


def stage_inputs(cfg: dict, input_dir: Path) -> Path | None:
    """Copy the user's files to fixed local paths and point the config at them (the built-in tool's
    get_inputs.reinvent_finetune + _stage_reinvent_rl_inputs). Returns the parent model path, if any."""
    input_dir.mkdir(parents=True, exist_ok=True)
    model_type = cfg["modelType"]

    data = _env("data")
    if model_type == "reinvent":
        if not data:
            raise rt.TamarindInputError("Model type reinvent needs the training data CSV (input 'data').")
        shutil.copyfile(data, input_dir / "input.csv")
    elif data:
        print("note: the training CSV is not used by model type "
              f"{model_type!r}; only 'reinvent' runs transfer learning on it (as in the built-in tool).",
              flush=True)

    rl_smiles = _env("rlSmilesFile")
    if model_type in rt.SMILES_REQUIRED_MODELS:
        if not rl_smiles:
            raise rt.TamarindInputError(
                f"Model type {model_type} needs the RL input SMILES file (input 'rlSmilesFile').")
        dest = input_dir / "rl_input.smi"
        shutil.copyfile(rl_smiles, dest)
        if model_type == "linkinvent":
            rt.normalize_linkinvent_warhead_file(str(dest))
        cfg["rlSmilesFile"] = str(dest)

    inception = cfg.get("inception")
    if isinstance(inception, dict) and inception.get("enabled"):
        seed = _env("inceptionSmilesFile")
        if seed:
            dest = input_dir / "inception_seed.smi"
            shutil.copyfile(seed, dest)
            inception["smiles_file"] = str(dest)
        elif inception.get("smiles_file"):
            raise rt.TamarindInputError(
                "The inception JSON names a smiles_file; give the seed molecules as the 'inceptionSmilesFile' "
                "input instead (a file path in the JSON cannot be read on the platform).")
        cfg["inception"] = inception

    parent = _env("modelFile")
    if parent:
        dest = input_dir / "TL_reinvent.model"
        shutil.copyfile(parent, dest)
        return dest
    return None


# ------------------------------------------------------------------------------------------------ running


def _natural_key(name: str) -> list:
    return [int(token) if token.isdigit() else token for token in re.split(r"(\d+)", name)]


def last_stage_checkpoint(out_dir: Path) -> str | None:
    """The newest stage*.chkpt that exists (`ls -1 stage*.chkpt | sort -V | tail -1` in the built-in wrapper):
    REINVENT stops every stage when one reaches max_steps, so the last configured stage may never have run."""
    names = sorted((p.name for p in out_dir.glob("stage*.chkpt")), key=_natural_key)
    return names[-1] if names else None


def run_reinvent(out_dir: Path, toml_name: str, log_name: str, label: str) -> None:
    exe = shutil.which("reinvent") or str(Path(sys.executable).with_name("reinvent"))
    proc = subprocess.run([exe, "-l", log_name, toml_name], cwd=out_dir, env=reinvent_env(), check=False)
    log = out_dir / log_name
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    print(f"=== {log_name} ===\n{text}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"REINVENT {label} stage failed (exit code {proc.returncode}); see {log_name} above.")


def reinvent_version() -> str:
    try:
        from reinvent.version import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def write_artifact(src: Path, directory: Path, sidecar: dict) -> None:
    """The complete loadable artifact: the weights and the sidecar the predictor reads."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, directory / MODEL_FILENAME)
    tm_track.write_sidecar(directory, {**sidecar, "modelFile": MODEL_FILENAME})


def run(hp: dict) -> None:
    job = Path(tm.run_dir()) / "reinvent"
    config_dir, input_dir, out_dir = job / "config", job / "input", job / "out"
    for directory in (config_dir, input_dir, out_dir):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
    os.environ["TAMARIND_JOB_DIR"] = str(job)  # read by reinvent_toml._work_dir()

    cfg = build_config(hp)
    model_type = cfg["modelType"]
    parent = stage_inputs(cfg, input_dir)
    do_tl = model_type == "reinvent"

    sidecar = {
        "tool": TOOL,
        "format": 1,
        "modelType": model_type,
        "priorVariant": cfg["priorVariant"],
        "reinventVersion": reinvent_version(),
    }
    # The baked prior the RL stage starts from and stays anchored to, named as REINVENT4 publishes the file. A parent
    # model (modelFile) only replaces the agent: the prior_file in stage1.toml is this one either way.
    tm.base_model(Path(rt.resolve_prior(model_type, cfg["priorVariant"])).name)
    tracker = Tracker(out_dir, sidecar, total_rl_steps=total_rl_steps(cfg), checkpoint_tl=do_tl)

    with Responder(tracker) as responder:
        last_chkpt = rt.generate_staged_learning_toml(
            cfg,
            output_path=str(config_dir / "stage1.toml"),
            agent_file_override=str(parent) if parent else None,
            responder_endpoint=responder.url,
        )
        if do_tl:
            rt.generate_tl_toml(
                cfg,
                output_path=str(config_dir / "transfer_learning.toml"),
                last_chkpt=last_chkpt,
                responder_endpoint=responder.url,
            )
            # The split happens inside generate_tl_toml (unseeded, as in the built-in tool): record what it drew.
            tm_track.log_dataset_safe(str(config_dir / "input_train.smi"), "train", name="transfer-learning train")
            tm_track.log_dataset_safe(
                str(config_dir / "input_validation.smi"), "validation", name="transfer-learning validation")
        for path in config_dir.iterdir():
            shutil.copy(path, out_dir / path.name)

        print("=== RL stage ===", flush=True)
        run_reinvent(out_dir, "stage1.toml", "stage1.log", "RL")

        if do_tl:
            newest = last_stage_checkpoint(out_dir)
            if newest:  # the built-in wrapper's sed on input_model_file
                toml = out_dir / "transfer_learning.toml"
                toml.write_text(
                    re.sub(r"(?m)^input_model_file = .*$", f'input_model_file = "{newest}"', toml.read_text()))
            print("=== transfer learning ===", flush=True)
            run_reinvent(out_dir, "transfer_learning.toml", "transfer_learning.log", "transfer-learning")
            # Per-epoch checkpoints were copied by the responder; the built-in wrapper also deletes them.
            for path in out_dir.glob("TL_reinvent.model.*.chkpt"):
                path.unlink()

    finish(tracker, out_dir, sidecar, do_tl)


def finish(tracker: Tracker, out_dir: Path, sidecar: dict, do_tl: bool) -> None:
    artifact = Path(tm.artifact_dir())
    if do_tl:
        if tracker.best.step is not None and tracker.n_checkpoints:
            tm_track.log_final(
                {"val/nll": tracker.best.value, "train/nll": tracker.best_train_nll}, tracker.best.step)
            print(f"best epoch: val/nll {tracker.best.value:.4f} at step {tracker.best.step}", flush=True)
            return
        # No epoch produced a validation NLL or a checkpoint: ship what the built-in tool shipped, the last epoch.
        final = out_dir / "TL_reinvent.model"
        if not final.is_file():
            raise RuntimeError("transfer learning wrote no model (TL_reinvent.model)")
        print("warning: no validation NLL was reported; the artifact is the last epoch", file=sys.stderr)
        write_artifact(final, artifact, {**sidecar, "stage": "transfer_learning"})
        return
    newest = last_stage_checkpoint(out_dir)
    if not newest:
        raise RuntimeError("the RL stage wrote no checkpoint (stage*.chkpt)")
    step = tracker.last_rl_step or 0
    metrics = {"rl/score": tracker.last_rl_score}
    meta = {**sidecar, "stage": "rl", "checkpoint": newest, "step": step, "modelFile": MODEL_FILENAME}
    tm_track.save_checkpoint(
        step, metrics, lambda path: shutil.copyfile(out_dir / newest, Path(path) / MODEL_FILENAME), meta)
    tm_track.log_final(metrics, step)
    print(f"model: RL checkpoint {newest} (no transfer learning for model type {sidecar['modelType']})", flush=True)


if __name__ == "__main__":
    main()
