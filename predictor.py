"""Sample molecules from a model this tool trained: the built-in `reinvent-inference` tool as a @tm.predictor.

Ported from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8 (tool_scripts/run-reinvent-inference.sh,
get_inputs.py Inputs.reinvent_inference and the `inference` branch of Inputs.reinvent_finetune). The built-in tool
read `modelType` and `priorVariant` from the model's database row; here they come from the sidecar that train.py
writes next to the weights (tamarind_sidecar.json), so the predictor works from the weights directory alone.

One call = one `reinvent sampling` run: `numDesigns` molecules per input SMILES (one run for a de novo model).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm

import reinvent_toml as rt
from reinvent_tracking import MODEL_FILENAME

SIDECAR_NAME = "tamarind_sidecar.json"

_NUMBER_COLUMNS = {"SMILES_state", "NLL", "Tanimoto"}


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    inputs=[
        {
            "name": "numDesigns",
            "type": "number",
            "displayName": "Number of molecules",
            "descr": "Number of molecules to sample per input SMILES from your finetuned model (invalid and "
            "duplicate molecules are removed afterwards).",
            "default": 100,
            "lowerBound": 1,
            "upperBound": 100000,
        },
        {
            "name": "inferenceSmilesFile",
            "type": "file",
            "extension": ["smi"],
            "displayName": "Input SMILES file",
            "descr": "Required for conditioned models (mol2mol, libinvent, linkinvent, pepinvent); ignored by a "
            "de novo (reinvent) model. analog = one reference SMILES per row; decorate = scaffolds with "
            "attachment points; linker = warhead pairs separated by '|'; pepinvent = one masked peptide per row "
            "in CHUCKLES notation, with '?' marking the positions to design.",
        },
        {
            "name": "sampleStrat",
            "type": "dropdown",
            "options": ["multinomial", "beamsearch"],
            "default": "multinomial",
            "displayName": "Sampling strategy",
            "descr": "Only for transformer models (mol2mol, pepinvent, and libinvent/linkinvent trained from the "
            "PubChem prior).",
        },
        {
            "name": "temp",
            "type": "number",
            "default": 1.0,
            "displayName": "Temperature",
            "descr": "Sampling temperature (greater than 0). Only for transformer models.",
        },
    ],
    outputs={"SMILES": "smiles", "SMILES_state": "number", "NLL": "number"},
)
class ReinventPredictor:
    def load(self, artifact_dir) -> None:
        directory = Path(artifact_dir)
        sidecar_path = directory / SIDECAR_NAME
        if not sidecar_path.is_file():
            raise FileNotFoundError(
                f"{sidecar_path} is missing: this directory was not written by tamarind-finetune-reinvent")
        sidecar = json.loads(sidecar_path.read_text())
        self.model_type = str(sidecar.get("modelType") or "reinvent")
        self.prior_variant = str(sidecar.get("priorVariant") or "standard")
        self.model_file = directory / str(sidecar.get("modelFile") or MODEL_FILENAME)
        if not self.model_file.is_file():
            raise FileNotFoundError(f"the model file {self.model_file} is missing from the artifact")
        if self.model_type not in rt.PRIOR_MAP:
            raise ValueError(f"unsupported model type {self.model_type!r} in {sidecar_path}")

    def predict(self, inputs: dict) -> list[dict]:
        model_type = self.model_type
        num_designs = _input(inputs, "numDesigns", 100)
        smiles_in = _input(inputs, "inferenceSmilesFile", "")
        strategy = _input(inputs, "sampleStrat", "multinomial") or "multinomial"
        temperature = _input(inputs, "temp", 1.0)

        # Conditioned models generate FROM input molecules; without a SMILES file they cannot run.
        if model_type != "reinvent" and not smiles_in:
            raise rt.TamarindInputError(f"A {model_type} model requires an input SMILES file for inference.")

        work = Path(tm.run_dir()) / "reinvent"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)

        smiles_file = None
        if model_type != "reinvent" and smiles_in:
            smiles_file = work / "inference_input.smi"
            shutil.copyfile(smiles_in, smiles_file)
            if model_type == "linkinvent":
                rt.normalize_linkinvent_warhead_file(str(smiles_file))

        toml = work / "sampling.toml"
        if rt.uses_transformer_sampling(model_type, self.prior_variant):
            rt.write_sampling_toml(toml, self.model_file, num_designs, smiles_file=smiles_file,
                                   sample_strategy=strategy, temperature=temperature)
        elif model_type in ("libinvent", "linkinvent"):
            rt.write_sampling_toml(toml, self.model_file, num_designs, smiles_file=smiles_file)
        else:
            rt.write_sampling_toml(toml, self.model_file, num_designs)

        exe = shutil.which("reinvent") or str(Path(sys.executable).with_name("reinvent"))
        env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
        proc = subprocess.run([exe, "-l", "sampling.log", "sampling.toml"], cwd=work, env=env, check=False)
        log = work / "sampling.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        print(f"=== sampling.log ===\n{text}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"REINVENT sampling failed (exit code {proc.returncode}); see sampling.log above.")

        with open(work / "sampling.csv", newline="") as handle:
            rows = [_typed(row) for row in csv.DictReader(handle)]
        if not rows:
            raise RuntimeError("REINVENT sampled no valid, unique molecules; try a larger numDesigns.")
        return rows


def _input(inputs: dict, name: str, default):
    """A declared input: the inputs.json value, else the environment variable of the same name, else the default
    (non-file inputs can arrive only in the environment, tamarind-cli #56)."""
    value = inputs.get(name)
    if value is None or value == "":
        value = os.environ.get(name)
    return default if value is None or str(value).strip() == "" else value


def _typed(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if key in _NUMBER_COLUMNS and value not in (None, ""):
            try:
                number = float(value)
                out[key] = int(number) if key == "SMILES_state" else number
                continue
            except ValueError:
                pass
        out[key] = value
    return out
