"""Solve the Dirichlet problem for saved Fourier data and display its image.

The boundary values are P/|P|, where P is the stored Fourier polynomial.
Harmonic extension uses the same multipoles as util/DtN.py. A triangulation
of the punctured parameter sphere is constructed only for displaying its
image; no triangulation is needed as input. Drag the figure to rotate it.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.linalg import solve
from scipy.spatial import ConvexHull

from util.DtN import _assemble_dtn, fourier_basis


def solve_dirichlet(points, alpha, frames, coefficients, *, degree, samples):
    """Fit harmonic multipoles to the Fourier projection of P/|P|.

    Return coefficients of the harmonic basis, indexed by hole, mode and
    spatial component. These differ from the saved boundary coefficients.
    """
    with jax.enable_x64(True):
        theta = 2 * np.pi * np.arange(samples) / samples
        storage_basis = np.asarray(fourier_basis(theta, coefficients.shape[1] // 2))
        polynomial = np.einsum("nm,bmc->bnc", storage_basis, coefficients)
        values = polynomial / np.linalg.norm(polynomial, axis=-1, keepdims=True)
        basis = np.asarray(fourier_basis(theta, degree))
        rhs = (2 * np.pi / samples) * np.einsum("nm,bnc->bmc", basis, values)
        trace, _ = _assemble_dtn(*map(jnp.asarray, (points, alpha, frames)), degree,
                                 include_flux=False)
        return solve(np.asarray(trace), rhs.reshape(-1, 3)).reshape(rhs.shape)


def evaluate_harmonic(vertices, points, alpha, frames, coefficients, *, chunk_size):
    """Evaluate the harmonic extension on the punctured unit sphere.

    The basis comprises a constant, differences of logarithmic potentials,
    and real and imaginary parts of stereographic multipoles. Small batches
    keep the temporary arrays independent of the display mesh size.
    """
    degree = coefficients.shape[1] // 2
    image = np.empty_like(vertices)
    for start in range(0, len(vertices), chunk_size):
        block = vertices[start:start + chunk_size]
        denominator = 1 - block @ points.T
        logs = -np.log(denominator)
        constant = (logs - logs[:, :1]) / np.sqrt(2 * np.pi)
        constant[:, 0] = 1 / np.sqrt(2 * np.pi)
        zeta = np.tan(alpha / 2) * (block @ (frames[:, 0] + 1j * frames[:, 1]).T)
        zeta /= denominator
        powers = zeta[:, :, None] ** np.arange(1, degree + 1) / np.sqrt(np.pi)
        oscillations = np.stack((powers.real, powers.imag), axis=-1)
        oscillations = oscillations.reshape(len(block), len(points), 2 * degree)
        basis = np.concatenate((constant[:, :, None], oscillations), axis=-1)
        image[start:start + chunk_size] = np.einsum("nbm,bmc->nc", basis, coefficients)
    return image


def domain_mesh(points, alpha, frames, *, bulk_count, circle_samples, collar_factors):
    """Triangulate the sphere outside its circular holes for display.

    Concentric rings resolve each boundary and its steep collar. The first
    collar factor is 1. A spherical convex hull joins the rings and Fibonacci
    points; deleting the flat faces spanning each hole opens its boundary.
    """
    k = np.arange(bulk_count) + 0.5
    z = 1 - 2 * k / bulk_count
    theta = np.pi * (3 - np.sqrt(5)) * k
    bulk = np.column_stack((np.sqrt(1 - z * z) * np.cos(theta),
                            np.sqrt(1 - z * z) * np.sin(theta), z))
    bulk = bulk[np.all(bulk @ points.T < np.cos(collar_factors[-1] * alpha), axis=1)]
    theta = 2 * np.pi * np.arange(circle_samples) / circle_samples
    radial = (np.cos(theta)[None, :, None] * frames[:, None, 0]
              + np.sin(theta)[None, :, None] * frames[:, None, 1])
    rings = [np.cos(factor * alpha)[:, None, None] * points[:, None]
             + np.sin(factor * alpha)[:, None, None] * radial
             for factor in collar_factors]
    vertices = np.concatenate([ring.reshape(-1, 3) for ring in rings] + [bulk])
    owners = np.full(len(vertices), -1)
    owners[:len(points) * circle_samples] = np.repeat(np.arange(len(points)), circle_samples)
    faces = ConvexHull(vertices).simplices
    caps = ((owners[faces[:, 0]] >= 0)
            & np.all(owners[faces] == owners[faces[:, 0], None], axis=1))
    faces = faces[~caps]
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    inward = np.sum(normals * triangles[:, 0], axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    return vertices, faces


def render_surface(vertices, faces, *, sphere_count, elevation, azimuth):
    """Display the reconstructed surface in a faint, transparent unit sphere.

    Both surfaces share one collection so individual triangles are sorted
    together as the view rotates. The red surface is lit and 20% transparent; the grey
    sphere is transparent so it does not hide the surface or its boundaries.
    """
    k = np.arange(sphere_count) + 0.5
    z = 1 - 2 * k / sphere_count
    theta = np.pi * (3 - np.sqrt(5)) * k
    sphere = np.column_stack((np.sqrt(1 - z * z) * np.cos(theta),
                              np.sqrt(1 - z * z) * np.sin(theta), z))
    ambient = sphere[ConvexHull(sphere).simplices]
    normals = np.cross(ambient[:, 1] - ambient[:, 0], ambient[:, 2] - ambient[:, 0])
    inward = np.sum(normals * ambient[:, 0], axis=1) < 0
    ambient[inward] = ambient[inward, ::-1]
    triangles = np.concatenate((vertices[faces], ambient))
    colors = np.concatenate((np.tile((0.94, 0.42, 0.42, 0.8), (len(faces), 1)),
                             np.tile((0.85, 0.85, 0.85, 0.06), (len(ambient), 1))))

    fig = plt.figure(figsize=(8, 8), facecolor="white")
    ax = fig.add_subplot(projection="3d")
    # Disable antialiasing to avoid pale seams between adjacent triangles.
    ax.add_collection3d(Poly3DCollection(
        triangles, facecolors=colors, linewidths=0, antialiased=False,
        shade=True, lightsource=LightSource(azdeg=315, altdeg=45)))
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-1.05, 1.05))
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return fig, ax


def save_surface(state, output, *, degree=16, samples=256, bulk_count=12000,
                 circle_samples=64, collar_factors=None, chunk_size=256,
                 sphere_count=4000, elevation=20, azimuth=-60, dpi=300):
    """Fit, evaluate and save the harmonic image of a supplied boundary state."""
    points, alpha, frames, coefficients = (np.asarray(x, dtype=float) for x in state)
    if collar_factors is None:
        collar_factors = np.geomspace(1, 5.4, 12)
    harmonic = solve_dirichlet(points, alpha, frames, coefficients, degree=degree, samples=samples)
    domain, faces = domain_mesh(points, alpha, frames, bulk_count=bulk_count,
                               circle_samples=circle_samples, collar_factors=collar_factors)
    vertices = evaluate_harmonic(domain, points, alpha, frames, harmonic, chunk_size=chunk_size)
    figure, _ = render_surface(vertices, faces, sphere_count=sphere_count,
                               elevation=elevation, azimuth=azimuth)
    figure.savefig(output, dpi=dpi)
    plt.close(figure)
