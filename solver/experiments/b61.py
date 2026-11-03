"""Compute the asymmetric b=61 example from a fixed seed, through degree 64."""

import os
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parents[1] / "results" / "b61"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(FOLDER / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(FOLDER / ".cache"))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flint import ctx
import jax
import numpy as np

from preprocessing import fibonacci_points, arrange_points, compute_radii
from solver import solve_stages
from refinement import load_state, refine, save_state, export_candidate
from render_surface import save_surface


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    ctx.threads = 4
    FOLDER.mkdir(parents=True, exist_ok=True)
    points = fibonacci_points(61, seed=20261020, perturbation=.04)
    points = arrange_points(points, optimizer_options=dict(gtol=1e-7, maxiter=500))
    alpha, beta, frames = compute_radii(points, exponent=1.25, power=-7.274367662056633,
                                       root_options=dict(xtol=1e-14))
    # Correction degree, stored degree, DtN degree, samples, steps/iterations.
    state = solve_stages(points, alpha, beta, frames, stages=(
        (4, 8, 6, 64, (1.,) * 6), (8, 16, 10, 128, (1.,) * 4)))
    np.savez(FOLDER / "solution_float64.npz", **dict(zip(
        ("points", "alpha", "frames", "coefficients"), map(np.asarray, state))))
    ctx.prec = 192
    state = load_state(FOLDER / "solution_float64.npz", initial_degree=12)
    state = refine(state, beta, stages=((12, 32, 18, 192, 4), (22, 40, 28, 256, 4)))
    save_state(FOLDER / "degree40.npz", state)
    ctx.prec = 384
    state = load_state(FOLDER / "degree40.npz")
    state = refine(state, beta, stages=((36, 64, 40, 384, 4), (44, 64, 48, 512, 12)),
                   jacobian_degree=36, jacobian_dtn_degree=20, tolerance="1e-50")
    save_state(FOLDER / "solution_arb.npz", state)
    export_candidate(FOLDER / "b61_candidate.json", state)
    save_surface(state, FOLDER / "surface.png")
