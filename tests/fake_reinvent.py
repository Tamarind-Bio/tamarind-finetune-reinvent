"""A stand-in for the `reinvent` CLI, for CI machines that have no REINVENT4 (and no torch).

It reads the TOML train.py and predictor.py wrote and does what REINVENT4 does that the tool depends on:
  staged_learning  writes stage<N>.chkpt and POSTs one record per step to [responder] endpoint (RL/reports/remote.py)
  transfer_learning writes TL_reinvent.model.<epoch>.chkpt and TL_reinvent.model, and POSTs one record per epoch
                    (TL/reports/remote.py), the chkpt BEFORE the report, as REINVENT does
  sampling          reads model_file and writes sampling.csv with the header of the model type

Record shapes are copied from REINVENT4 v4.9.34 (reinvent/runmodes/{RL,TL}/reports/remote.py). The real thing is
exercised by tests/test_real_reinvent.py wherever `reinvent` is installed.
"""

import json
import sys
import tomllib
import urllib.request
from pathlib import Path


def post(url: str, record: dict) -> None:
    request = urllib.request.Request(
        url, data=json.dumps(record).encode(), headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(request, timeout=10).read()


def staged_learning(config: dict) -> None:
    endpoint = config.get("responder", {}).get("endpoint")
    for number, stage in enumerate(config["stage"], 1):
        steps = min(int(stage["max_steps"]), 4)
        for step in range(1, steps + 1):
            if endpoint:
                post(endpoint, {
                    "step": step, "stage": number, "timestamp": 0.0,
                    "components": {"total_score": 0.1 * step * number, "QED:QED": 0.2 * step,
                                   "QED:QED (raw)": 0.5, "custom_alerts:Alerts": 1.0},
                    "learning": {"prior NLL": 30.0, "agent NLL": 30.0 - step},
                    "time_estimation": {"elapsed": 1.0, "max left": 1.0},
                    "fraction_valid_smiles": 0.9,
                    "smiles_report": {"smarts_pattern": "", "smiles_legend_pairs": []},
                    "collected smiles in memory": 0,
                })
        Path(stage["chkpt_file"]).write_text(f"agent after stage {number}")


def transfer_learning(config: dict) -> None:
    parameters = config["parameters"]
    endpoint = config.get("responder", {}).get("endpoint")
    start = Path(parameters["input_model_file"]).read_text()
    # validation falls for two epochs, then rises: the best epoch is 2, the last is not
    validation = [40.0, 30.0, 33.0, 36.0, 39.0, 42.0, 45.0, 48.0]
    for epoch in range(1, int(parameters["num_epochs"]) + 1):
        path = f"{parameters['output_model_file']}.{epoch}.chkpt"
        Path(path).write_text(f"{start} + TL epoch {epoch}")
        if endpoint:
            post(endpoint, {
                "epoch": epoch, "model_path": path,
                "learning_mean": {"training": 50.0 - epoch, "validation": validation[(epoch - 1) % len(validation)],
                                  "sampled": 35.0},
                "smiles_report": [],
            })
        Path(parameters["output_model_file"]).write_text(f"{start} + TL epoch {epoch}")


def sampling(config: dict) -> None:
    parameters = config["parameters"]
    Path(parameters["model_file"]).read_text()  # the model must exist and be readable
    lines = ["SMILES,SMILES_state,NLL"]
    for index in range(int(parameters["num_smiles"])):
        lines.append(f"{'C' * (index + 1)},1,{10 + index}.5")
    Path(parameters["output_file"]).write_text("\n".join(lines) + "\n")


def main(argv: list[str]) -> int:
    if "--help" in argv:
        print("fake reinvent")
        return 0
    toml_path = argv[-1]
    with open(toml_path, "rb") as handle:
        config = tomllib.load(handle)
    {"staged_learning": staged_learning, "transfer_learning": transfer_learning, "sampling": sampling}[
        config["run_type"]](config)
    if "-l" in argv:
        Path(argv[argv.index("-l") + 1]).write_text(f"fake reinvent ran {config['run_type']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
