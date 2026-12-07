"""Turn REINVENT4's native [responder] POSTs into Tamarind metrics, datasets and checkpoints.

REINVENT4 posts one JSON record per reinforcement-learning step (RL/reports/remote.py) and one per reported
transfer-learning epoch (TL/reports/remote.py) to the `[responder] endpoint` of its TOML. train.py starts the small
HTTP server below on 127.0.0.1 before it launches the `reinvent` CLI and writes that endpoint into both TOMLs, so
no upstream code is patched and no log is parsed.

  RL record  -> rl/score, rl/nll_agent, rl/nll_prior, rl/valid_fraction, rl/stage, rl/score/<component>
  TL record  -> train/nll, val/nll, tl/nll_sampled, epoch; a checkpoint whenever val/nll improves

The request is synchronous: REINVENT waits for the 200 reply, and it has already written the epoch's
`TL_reinvent.model.<epoch>.chkpt` before it reports, so the checkpoint is copied inside the request. Nothing
here may raise into the HTTP thread (a failed reply makes REINVENT log an error; a refused connection would stop
the run), so every handler failure is printed and the request is still answered.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import tm_track

MODEL_FILENAME = "reinvent.model"  # the weights file inside every registered artifact directory
SIDECAR_FORMAT = 1
USER_VARIABLES = ("LOGNAME", "USER", "LNAME", "USERNAME")  # the variables getpass.getuser() reads before it asks pwd
QUIET_RDKIT_DIR = Path(__file__).resolve().parent / "rdkit_quiet"  # holds the sitecustomize that filters one RDKit warning


def reinvent_env() -> dict[str, str]:
    """The environment of every `reinvent` process (training and sampling).

    NO_PROXY keeps the [responder] POSTs to 127.0.0.1 off any proxy. A user name is set when none is: REINVENT logs
    getpass.getuser() at start, which falls back to pwd.getpwuid(os.getuid()) and raises KeyError when the container's
    uid has no passwd entry, as on the platform's EKS pods (uid 1000). Measured on staging: the predictor job died with
    `KeyError: 'getpwuid(): uid not found: 1000'` before it read its configuration.

    PYTHONPATH starts with rdkit_quiet/, whose sitecustomize drops RDKit's "please use MorganGenerator" warning, which
    REINVENT4's own fingerprint calls print once per molecule per step (see rdkit_quiet/sitecustomize.py)."""
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    if not any(env.get(name) for name in USER_VARIABLES):
        env["USER"] = "tamarind"
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(QUIET_RDKIT_DIR), env.get("PYTHONPATH", "")) if p)
    return env


def _warn(message: str) -> None:
    tm_track._warn(message)


def rl_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    """Metrics of one RL step record. Raw (untransformed) component values are not logged: they would double
    the series count against the UI's cap of 64 series and are in the stage CSV."""
    components = record.get("components") or {}
    learning = record.get("learning") or {}
    out: dict[str, Any] = {
        "rl/score": components.get("total_score"),
        "rl/nll_agent": learning.get("agent NLL"),
        "rl/nll_prior": learning.get("prior NLL"),
        "rl/valid_fraction": record.get("fraction_valid_smiles"),
        "rl/stage": record.get("stage"),
    }
    for name, value in components.items():
        if name == "total_score" or str(name).endswith(" (raw)"):
            continue
        out[f"rl/score/{name}"] = value
    return out


def tl_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    mean = record.get("learning_mean") or {}
    return {
        "train/nll": mean.get("training"),
        "val/nll": mean.get("validation"),
        "tl/nll_sampled": mean.get("sampled"),
        "epoch": record.get("epoch"),
    }


def _discard(directory: Path) -> None:
    """Empty a checkpoint directory whose save failed.

    tm.checkpoint recorded the directory, with this epoch's (better) val/nll, before the save ran, and the platform registers the best
    recorded directory that still holds a file. A half-copied reinvent.model, or a whole model whose sidecar write failed, would
    therefore be registered instead of the last good checkpoint; an empty directory is not a candidate (the SDK prunes it too).
    """
    try:
        for child in directory.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    except OSError as exc:
        _warn(f"could not clear the failed checkpoint {directory}: {exc}")


class Tracker:
    """The state behind the endpoint: one step clock over the RL stages and then the TL epochs."""

    def __init__(self, work_dir: str | Path, sidecar: Mapping[str, Any], total_rl_steps: int | None = None,
                 checkpoint_tl: bool = True) -> None:
        self.work_dir = Path(work_dir)
        self.sidecar = dict(sidecar)
        self.clock = tm_track.StepClock()
        self.stride = tm_track.Stride(total_rl_steps, max_points=2000)
        self.best = tm_track.Best("val/nll", "min")
        self.checkpoint_tl = checkpoint_tl
        self.lock = threading.Lock()
        self.rl_stage: int | None = None
        self.in_tl = False
        self.last_rl_score: float | None = None
        self.last_rl_step: int | None = None
        self.best_train_nll: float | None = None
        self.tl_epochs = 0
        self.rl_records = 0
        self.n_checkpoints = 0

    # -- records -------------------------------------------------------------------------------------------

    def handle(self, record: Mapping[str, Any]) -> None:
        with self.lock:
            if "learning_mean" in record:
                self._tl(record)
            elif "components" in record:
                self._rl(record)

    def _rl(self, record: Mapping[str, Any]) -> None:
        stage = record.get("stage")
        if stage != self.rl_stage:
            if self.rl_stage is not None:
                self.clock.next_segment()
            self.rl_stage = stage
        step = self.clock.step(int(record.get("step") or 0))
        self.rl_records += 1
        metrics = rl_metrics(record)
        score = tm_track.numeric({"s": metrics.get("rl/score")}).get("s")
        if score is not None:
            self.last_rl_score = score
            self.last_rl_step = step
        if self.stride(step):
            tm_track.log(metrics, step=step)

    def _tl(self, record: Mapping[str, Any]) -> None:
        if not self.in_tl:
            self.in_tl = True
            self.clock.next_segment()
        epoch = int(record.get("epoch") or 0)
        step = self.clock.step(epoch)
        self.tl_epochs += 1
        metrics = tl_metrics(record)
        tm_track.log(metrics, step=step)
        clean = tm_track.numeric(metrics)
        if "val/nll" not in clean:
            return
        # `best` (what finish() reports as the final score) must describe a checkpoint that exists: an epoch whose model file is
        # missing or whose save fails is not the best, so it neither blocks later epochs nor is scored. Best.update commits as it
        # compares, so take it back when the checkpoint fails.
        previous = (self.best.value, self.best.step)
        if self.best.update(clean, step) and self.checkpoint_tl:
            if self._checkpoint(step, epoch, clean, record.get("model_path")):
                self.best_train_nll = clean.get("train/nll")
            else:
                self.best.value, self.best.step = previous

    def _checkpoint(self, step: int, epoch: int, metrics: Mapping[str, float], model_path: Any) -> bool:
        """Record this epoch's model as a checkpoint; True when it was saved, False (with a warning) when it was not."""
        source = self.work_dir / str(model_path or "")
        if not model_path or not source.is_file():
            _warn(f"epoch {epoch}: REINVENT reported model_path={model_path!r} but no such file; no checkpoint")
            return False
        sidecar = {**self.sidecar, "stage": "transfer_learning", "epoch": epoch, "step": step,
                   "modelFile": MODEL_FILENAME}
        made: list[Path] = []

        def save(path: Path) -> None:
            made.append(Path(path))  # noted before the copy, so a copy that dies part-way is cleaned up too
            shutil.copyfile(source, Path(path) / MODEL_FILENAME)

        try:
            tm_track.save_checkpoint(step, metrics, save, sidecar)
            self.n_checkpoints += 1
        except Exception as exc:  # noqa: BLE001 - a failed checkpoint must not stop REINVENT
            _warn(f"epoch {epoch}: checkpoint failed: {exc}")
            for directory in made:
                _discard(directory)
            return False
        return True


class _Handler(BaseHTTPRequestHandler):
    tracker: Tracker  # set on the subclass made by Responder

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            record = json.loads(self.rfile.read(length) or b"{}")
            if isinstance(record, dict):
                self.tracker.handle(record)
        except Exception as exc:  # noqa: BLE001
            _warn(f"could not process a REINVENT report: {exc}")
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class Responder:
    """`with Responder(tracker) as r:` then put r.url in the TOMLs. Bound before REINVENT starts."""

    def __init__(self, tracker: Tracker, host: str = "127.0.0.1", port: int = 0) -> None:
        handler = type("Handler", (_Handler,), {"tracker": tracker})
        self._server = ThreadingHTTPServer((host, port), handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="reinvent-responder", daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
