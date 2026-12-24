"""Reproduce the original frozen forecasts and record only calibration slopes."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
RUNNER_SHA = "76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957"
ARCHIVE_SHA = "3c4d7572ddc2acc3ca85a4a5febac2f766c61a8cc531c391aa266612f195ec65"
VERSIONS = {
    "python": "3.12.16", "numpy": "2.3.5", "pandas": "2.2.3",
    "scikit-learn": "1.8.0", "scipy": "1.17.0",
}
MODES = ("all_questions", "heldout_q4")
ARMS = ("text", "voice", "text_voice", "nuisance_only")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(blind_dir):
    import platform
    import numpy
    import pandas
    import sklearn
    import scipy
    versions = {
        "python": platform.python_version(), "numpy": numpy.__version__,
        "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
    }
    if versions != VERSIONS:
        raise ValueError(f"historical dependency mismatch: {versions}")
    archive = ROOT / "report.aggregate.json"
    runner_path = ROOT / "run_frozen.py"
    if sha(archive) != ARCHIVE_SHA or sha(runner_path) != RUNNER_SHA:
        raise ValueError("historical archive/runner digest mismatch")
    report = json.loads(archive.read_text())
    if report["audit"] != json.loads((blind_dir / "audit.json").read_text()):
        raise ValueError("prepared audit does not match historical report")
    spec = importlib.util.spec_from_file_location("i3d_frozen_cal_audit", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    if tuple(runner.ARMS) != ARMS:
        raise ValueError("historical arm sequence differs")
    base_class = runner.LogisticRegression
    slopes = []

    class InstrumentedLR(base_class):
        def fit(self, X, y, *args, **kwargs):
            result = super().fit(X, y, *args, **kwargs)
            # All primary arms have >1 columns; the calibration fit alone receives
            # one column of held-out calibration logits.
            if X.shape[1] == 1:
                slope = float(self.coef_[0, 0])
                if not math.isfinite(slope):
                    raise ValueError("nonfinite historical calibration slope")
                slopes.append(slope)
            return result

    runner.LogisticRegression = InstrumentedLR
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp) / "forecast.json"
        with contextlib.redirect_stdout(io.StringIO()):
            runner.infer(blind_dir, dest)
        if sha(dest) != report["predictions_sha256"]:
            raise ValueError("instrumented forecasts do not match frozen prediction hash")
    if len(slopes) != len(MODES) * len(ARMS):
        raise ValueError("unexpected historical calibration fit count")
    return {
        "schema_version": 1,
        "scope": "owner-local historical replay and aggregate slope observation; no test key or model selection",
        "archive_report_sha256": ARCHIVE_SHA,
        "historical_runner_sha256": RUNNER_SHA,
        "blind_sha256": report["audit"]["blind_sha256"],
        "reproduced_predictions_sha256": report["predictions_sha256"],
        "dependency_versions": versions,
        "calibration_slopes": {
            mode: dict(zip(ARMS, slopes[i * len(ARMS):(i + 1) * len(ARMS)]))
            for i, mode in enumerate(MODES)
        },
        "negative_slopes": sum(s < 0 for s in slopes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blind_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.blind_dir), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
