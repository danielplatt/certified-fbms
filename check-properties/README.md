Run the following commands from the repository root.

```sh
python check-properties/area.py
python check-properties/bound_spectral_index.py
python check-properties/asymmetry.py
python check-properties/bound_morse_index.py
```

Here is the suggested order to review the code in this directory:

1. `check-properties/area.py` — compute a rigorous area enclosure for the exact FBMS
2. `check-properties/bound_spectral_index.py` — certify the spectral index and nullity using an UPPER bound on their sum
3. `check-properties/util/spectral_weight.py` — approximate the boundary speed and bound its error and the coupling between low and high modes
4. `check-properties/util/scalar_dtn.py` — assemble the low-mode scalar Dirichlet-to-Neumann matrix with an error bound
5. `check-properties/util/spectral_eigenvalue.py` — bound the fifth-smallest eigenvalue of a symmetric interval matrix from below using Arb
6. `check-properties/asymmetry.py` — compute the asymmetry certificate for the exact FBMS
7. `check-properties/bound_morse_index.py` — certify a LOWER bound on the Morse index of the true FBMS
