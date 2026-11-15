Run `python solver/experiments/b61.py` from the repository root.

Here is an overview over the files in this directory:

1. `solver/experiments/b61.py` — entry point for the 61-boundary example.
   Specifies the random seed, numerical settings and successive Fourier
   degrees. Runs preparation, Fourier polishing, higher-precision refinement
   and rendering. Saves results under `solver/results/b61/`.

2. `solver/preprocessing.py` — constructs the initial circular configuration.
   First generates approximately uniform points on the sphere using a
   Fibonacci spiral. Adds Gaussian perturbations using a fixed
   random seed, then projects the points back onto the sphere.

   Next performs a local Thomson optimisation: minimises the sum of inverse
   pairwise Euclidean distances, keeping the points on the sphere through
   spherical coordinates. Uses derivatives computed by JAX.

   Finally initialises angular radii using heuristic formulae fitted to known
   examples. A scalar root-finding problem involving the pairwise distances
   predicts the total image-boundary length. This length is distributed
   among the circles using weights derived from each point's Riesz potential.
   Each image radius beta is obtained from length = 2*pi*sin(beta).
   The domain radii alpha are proportional to these beta values, with a
   common scale determined by the same prediction. Also constructs tangent
   frames at the centres. These are initial guesses for Fourier polishing.
   The initial guess is not very sophisticated and may not give a valid
   configuration, e.g. removed caps can overlap.

3. `solver/util/DtN.py` — numerical Dirichlet-to-Neumann operator used by
   both polishing and refinement. Given the domain geometry and sampled
   boundary values, approximates the normal derivative of their harmonic
   extension. Combines the Fourier multiplier |D| on each circle with a
   finite-dimensional correction accounting for interactions between
   circles. Supports both ordinary floating-point and Arb arithmetic;
   also supplies the Fourier basis and harmonic multipole computations.

4. `solver/solver.py` — Fourier polishing.
   Starts from the predicted round image circles and represents the evolving
   boundary curves by normalised Fourier polynomials. Applies Newton
   corrections simultaneously to the boundary curves and the domain
   centres and radii, solving the free-boundary and conformal-moduli
   criticality equations. Fixes the conformal-domain and rotation freedoms.
   Uses JAX derivatives and double precision, increasing the Fourier
   resolution through successive stages (degrees 8->16).

5. `solver/refinement.py` — higher-precision Fourier polishing.
   Continues from the double-precision solution, evaluating residuals and
   updating the configuration in Arb arithmetic. Computes corrections using
   a double-precision Jacobian factorisation, reused across iterations.
   The driver increases precision and stores boundary polynomials through
   degree 64 (degrees 32 -> 40 -> 64 -> 64). This file also loads and saves 
   states and exports the candidate JSON for the certificate. Its stopping 
   criterion concerns the finite numerical equations; rigorous 
   certification happens separately.

6. `solver/render_surface.py` — visualisation.
   Approximates the harmonic extension of the final boundary curves,
   triangulates the spherical domain outside its holes, and maps that mesh
   into the ball. Saves an image of the resulting surface.