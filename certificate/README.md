Place INTLAB V14.1 in `certificate/INTLAB/Intlab_V14.1/` and make `matlab` available on `PATH`.

Run `python certificate/certify.py` from the repository root.
The runtime is around 5 days.

Here is the suggested order to review the code in this directory:

1. `certificate/certify.py` and `certificate/contraction.py` — overall execution and final contraction check.
2. `certificate/util/arithmetic.py` — interval arithmetic and exact endpoint export.
3. `certificate/util/fourier.py` — finite Fourier arithmetic.
4. `certificate/util/input.py` — loading inputs and settings.
5. `certificate/util/geometry.py` — cap geometry and configuration velocities.
6. `certificate/util/mfs.py` — MFS Fourier coefficients and tail bounds.
7. `certificate/util/appendix_bounds.py` — estimates shared by the certificate stages.
8. `certificate/util/boundary.py` — bounds for the normalised boundary and tangent frame.
9. `certificate/bounds/residual.py` — residual estimate.
10. `certificate/util/configuration.py` — uniform configuration bounds.
11. `certificate/bounds/nonlinear.py` — nonlinear estimate.
12. `certificate/util/frame.py` — certified Fourier approximation of the tangent frame.
13. `certificate/util/fit_mfs.py` — construction of MFS approximations.
14. `certificate/bounds/linear.py` — assembly of the linear estimate.
15. `certificate/util/intlab.py` — Python–MATLAB interface and outward interval transfer.
16. `certificate/bounds/inverse_A.m` — verified inverse and eigenvalue bounds using INTLAB.
