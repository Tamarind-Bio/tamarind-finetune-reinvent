"""Python start-up hook for the `reinvent` processes: drop RDKit's per-call "please use MorganGenerator" warning.

REINVENT4 (the pinned v4.9.34, and upstream main today) fingerprints molecules with the deprecated
`AllChem.GetMorganFingerprint` (reinvent/chemistry/conversions.py) and `rdMolDescriptors.GetMorganFingerprint`
(reinvent_plugins/components/SAScore/sascorer.py). RDKit prints `DEPRECATION WARNING: please use MorganGenerator` on
EVERY call, so a run's log is that line once per molecule per scoring step. A newer RDKit does not help (2026.09.3
still has the function and still warns), and upstream has no fix to pin, so the line is filtered instead of the
numerics being touched.

`reinvent_tracking.reinvent_env()` puts this directory first on the PYTHONPATH of every `reinvent` process, and
Python imports a `sitecustomize` module at start-up, in every process that inherits it (scoring workers included).
`rdBase.LogToPythonLogger()` routes RDKit's log through the `rdkit` Python logger, which keeps its own stderr handler
and does not propagate to REINVENT's logging; the filter on that logger drops only this message. Every other RDKit
warning and error still prints. (`RDLogger.DisableLog("rdApp.warning")` would hide all of them.)

Nothing here may stop a run: with no RDKit, or one without `LogToPythonLogger`, the hook does nothing.
"""

import contextlib
import logging

MESSAGE = "please use MorganGenerator"


class DropMorganDeprecation(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return MESSAGE not in record.getMessage()


def install() -> None:
    from rdkit import rdBase

    rdBase.LogToPythonLogger()
    logging.getLogger("rdkit").addFilter(DropMorganDeprecation())


with contextlib.suppress(Exception):  # a log filter must never be the reason a run does not start
    install()
