#!/usr/bin/env python3
#
# --- Exact-solution test of the effective potential Poisson solver with the dressing on
# --- the z derivative only (warpx.effective_potential_along_z).
# ---
# --- A callback replaces the deposited charge density and the dielectric by prescribed
# --- functions for which
# ---     Laplacian_perp(phi) + d/dz (sigma d phi/dz) = -rho/epsilon_0
# --- has a known solution, on two meshes. The error must be small and fall as the square
# --- of the cell size; the isotropic solver must not give this solution.

import argparse
import sys

import numpy as np
from scipy.constants import epsilon_0
from scipy.special import j0, jn_zeros

from pywarpx import callbacks, picmi
from pywarpx.LoadThirdParty import load_cupy

parser = argparse.ArgumentParser()
parser.add_argument("--geometry", choices=("rz", "3d"), default="rz")
parser.add_argument("--cells", type=int, default=64, help="cells in z (twice as many in r, as many in x and y)")
parser.add_argument("--chi", type=float, default=10.0, help="peak of sigma - 1")
parser.add_argument("--isotropic", action="store_true", help="negative control")
parser.add_argument("--max-grid-size", type=int, default=512)
parser.add_argument("--max-error", type=float, default=None)
parser.add_argument("--verbosity", type=int, default=2)
args, left = parser.parse_known_args()
sys.argv = sys.argv[:1] + left

rz = args.geometry == "rz"
R, H = 0.05, 0.0063  # radius (or half width) and half height [m]
nz = args.cells
common = dict(warpx_max_grid_size=args.max_grid_size, warpx_blocking_factor=8)
if rz:
    grid = picmi.CylindricalGrid(
        number_of_cells=[2 * nz, nz], lower_bound=[0, -H], upper_bound=[R, H], n_azimuthal_modes=1,
        lower_boundary_conditions=["none", "dirichlet"], upper_boundary_conditions=["dirichlet"] * 2,
        lower_boundary_conditions_particles=["none", "absorbing"],
        upper_boundary_conditions_particles=["absorbing"] * 2, **common)
else:
    grid = picmi.Cartesian3DGrid(
        number_of_cells=[nz] * 3, lower_bound=[-R, -R, -H], upper_bound=[R, R, H],
        lower_boundary_conditions=["dirichlet"] * 3, upper_boundary_conditions=["dirichlet"] * 3,
        lower_boundary_conditions_particles=["absorbing"] * 3,
        upper_boundary_conditions_particles=["absorbing"] * 3, **common)
solver = picmi.ElectrostaticSolver(
    grid=grid, method="Multigrid", required_precision=1e-9, warpx_self_fields_verbosity=args.verbosity,
    warpx_effective_potential=True, warpx_effective_potential_along_z=not args.isotropic)
sim = picmi.Simulation(solver=solver, time_step_size=1e-12, max_steps=1, verbose=0)
sim.add_species(picmi.Species(particle_type="electron", name="electrons"), layout=None)
sim.initialize_inputs()
sim.initialize_warpx()
xp, _ = load_cupy()  # CuPy if the fields are in GPU memory, else NumPy

q = np.pi / (2 * H)
width = (0.012 if rz else 0.02, 0.0018)  # of the dielectric, across and along z


def across(coordinates):
    """Transverse factor of phi and its (negative) Laplacian eigenvalue."""
    if rz:
        k = jn_zeros(0, 1)[0] / R
        return j0(k * coordinates[0]), k**2
    k = np.pi / (2 * R)
    return np.cos(k * coordinates[0]) * np.cos(k * coordinates[1]), 2 * k**2


def sigma(coordinates, z):
    s2 = sum(c**2 for c in coordinates)
    return 1 + args.chi * np.exp(-s2 / width[0] ** 2 - z**2 / width[1] ** 2)


def exact(coordinates, z):
    return 100 * across(coordinates)[0] * np.cos(q * z)


def rho(coordinates, z):
    f, k2 = across(coordinates)
    s = sigma(coordinates, z)
    ds = -2 * z / width[1] ** 2 * (s - 1)
    return epsilon_0 * 100 * f * (k2 * np.cos(q * z) + s * q**2 * np.cos(q * z) + ds * q * np.sin(q * z))


def positions(index_box, nodal):
    """Coordinates of the points of a box (nodal or cell-centered), shaped for broadcasting."""
    shift = 0 if nodal else 0.5
    n = [2 * nz, nz] if rz else [nz] * 3
    lower, upper = ([0, -H], [R, H]) if rz else ([-R, -R, -H], [R, R, H])
    axes = [lo + (np.arange(index_box.small_end[d], index_box.big_end[d] + 1) + shift) * (up - lo) / n[d]
            for d, (lo, up) in enumerate(zip(lower, upper))]
    grids = np.meshgrid(*axes, indexing="ij")
    return grids[:-1], grids[-1]


def field(name):
    return sim.fields.get(name, level=0)


def prescribe():
    for name, function, nodal in (("rho_fp", rho, True), ("effective_potential_sigma", sigma, False)):
        multifab = field(name)
        for mfi in multifab:
            box = mfi.validbox()
            values = function(*positions(box, nodal))
            array = multifab.array(mfi).to_xp(copy=False)
            ng = multifab.n_grow_vect
            inner = tuple(slice(ng[d], ng[d] + values.shape[d]) for d in range(values.ndim))
            array[inner] = xp.asarray(values.reshape(array[inner].shape))
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()  # before the solver reads the fields


callbacks.installcallback("afterdeposition", prescribe)
sim.step(1)

error = 0.0
phi = field("phi_fp")
for mfi in phi:
    reference = exact(*positions(mfi.validbox(), True))
    array = phi.array(mfi).to_numpy(copy=True)
    ng = phi.n_grow_vect
    inner = tuple(slice(ng[d], ng[d] + reference.shape[d]) for d in range(reference.ndim))
    error = max(error, np.abs(array[inner].reshape(reference.shape) - reference).max() / 100)
print(f"{args.geometry} cells {nz} chi {args.chi:g} {'isotropic' if args.isotropic else 'along z'}: "
      f"largest error {error:.3e} of the peak potential", flush=True)
if args.max_error is not None:
    assert error < args.max_error, f"error {error} is above {args.max_error}"
