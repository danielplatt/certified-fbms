"""Run all four certificate stages for the selected exact candidate."""

from pathlib import Path
import sys

from flint import ctx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certificate.bounds import residual, linear, nonlinear
from certificate import contraction
from certificate.util.input import FOLDER


if __name__ == "__main__":
    case = "b61"

    ctx.threads = 4
    (FOLDER / "results").mkdir(exist_ok=True)
    for stage in (residual, linear, nonlinear, contraction):
        print(f"{case}: {stage.__name__.split('.')[-1]}", flush=True)
        stage.run_certificate(case)
