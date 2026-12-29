#!/usr/bin/env python3

# This file is part of WarpX.
#
# License: BSD-3-Clause-LBNL

"""
Test the blended particle pusher with a time step longer than the gyration
period (omega_c*dt = 20). All tests except "columns" follow single particles.

columns: two columns of electrons that orbit each other because of their space
         charge, in 2D. Their rms size is constant in E x B motion. It decreases
         if the electric field at the midpoint of the push is not centered in time.
grid:    circular field lines, |B| ~ 1/r, with B on a grid that has many boxes.
         The exact motion is a drift along z,
         with speed gamma*m*(v_par^2 + v_perp^2/2)/(q*B*R), at constant radius.
grid_mirror: vacuum mirror, |B| = B0*(1 + z^2/L^2) on the axis, with B on a grid
         that has many boxes, and with the momentum push split in two halves.
         The magnetic moment is conserved: the turning point is z = L/tan(pitch angle).
         The gyroradius is wrong in these two tests if B is not gathered from the
         grid at the midpoint of the position push.
mirror_efield: vacuum mirror with an electrostatic field along and across B.
         The sum of the kinetic and potential energies is constant. It changes if
         the mirror force is applied only after the Boris push, or without the
         change of the perpendicular energy due to the E x B drift across grad|B|.
uniform: crossed E and B, with the momentum push split in two halves.
         The guiding center drifts at E/B and the gyroradius is u/(omega_c).
neutral: a particle without charge must move in a straight line.
species: as uniform, with a second electron that uses the Boris pusher
         (<species>.particle_pusher). Its gyroradius is larger by the factor
         sqrt(1 + (omega_c*dt/2)^2), and its E x B drift is the same.
"""

import sys

import numpy as np
from scipy.constants import c, e, m_e

B0 = 1.0
U = 0.655 * c  # gamma*v
gamma0 = np.sqrt(1 + (U / c) ** 2)
v0 = U / gamma0

failures = []


def check(label, error, tolerance):
    ok = bool(np.isfinite(error) and abs(error) <= tolerance)
    print(f"{'pass' if ok else 'FAIL'}  {label}: {error:.3e} (tolerance {tolerance})")
    if not ok:
        failures.append(label)


def load(species):
    """Return time, x, y, z and gamma of the only particle of the species"""
    filename = f"diags/reducedfiles/{species}.txt"
    with open(filename) as f:
        header = f.readline()
    names = [name.split("]")[1].split("(")[0] for name in header.split()]
    data = np.loadtxt(filename)
    return [data[:, names.index(n)] for n in ("time", "xmin", "ymin", "zmin", "gmin")]


def check_energy(species, gamma, gamma0=gamma0):
    check(
        f"{species}: relative energy change",
        np.max(np.abs(gamma - gamma0)) / (gamma0 - 1),
        1e-6,
    )


def grid():
    R0 = 0.14
    U = 0.3 * c
    gamma0 = np.sqrt(1 + (U / c) ** 2)
    v0 = U / gamma0
    for species, pitch in (("parallel", 0.0), ("oblique", 45.0)):
        t, x, y, z, gamma = load(species)
        v_par2 = (v0 * np.cos(np.radians(pitch))) ** 2
        v_perp2 = (v0 * np.sin(np.radians(pitch))) ** 2
        drift = -gamma0 * m_e * (v_par2 + v_perp2 / 2) / (e * B0 * R0)
        v_z = np.polyfit(t, z, 1)[0]
        v_r = np.polyfit(t, np.hypot(x, y), 1)[0]
        check(f"{species}: drift speed", v_z / drift - 1, 0.02)
        check(f"{species}: motion across the field lines", v_r / drift, 0.02)
        check_energy(species, gamma, gamma0)
        if pitch > 0:
            rho = gamma0 * np.sqrt(v_perp2) * m_e / (e * B0)
            size = np.ptp(z - np.polyval(np.polyfit(t, z, 1), t)) / 2
            check(f"{species}: gyroradius along z", size / rho - 1, 0.1)


def grid_mirror():
    L = 0.5
    t, x, y, z, gamma = load("trapped")
    z_turn = L / np.tan(np.radians(50.0))
    n = len(z) // 5
    check("first turning points", np.max(np.abs(z[:n])) / z_turn - 1, 0.02)
    check("last turning points", np.max(np.abs(z[-n:])) / z_turn - 1, 0.02)
    check_energy("trapped", gamma)
    # The guiding center stays at the same distance from the axis, or closer
    rho = U * np.sin(np.radians(50.0)) * m_e / (e * B0)
    r = np.hypot(x, y)
    check(
        "distance from the axis above r0 + 2*rho",
        max(np.max(r) / (r[0] + 2 * rho) - 1, 0),
        0.05,
    )


def mirror_efield():
    E2, E0 = 1.0e5, 2.0e4
    t, x, y, z, gamma = load("trapped")
    potential = -E2 * (x**2 + y**2 - 2 * z**2) / 2 - E0 * x
    energy = (gamma - 1) * m_e * c**2 / e - potential  # in eV
    # Averages over many bounces, since the energy oscillates along the orbit
    mean = [np.mean(part) for part in np.array_split(energy, 10)]
    check("trapped: change of the total energy (eV)", np.ptp(mean), 2.0)


def uniform():
    E0 = 1.0e6
    t, x, y, z, gamma = load("electron")
    drift = -E0 / B0
    slope, intercept = np.polyfit(t, y, 1)
    rho = U * m_e / (e * B0)
    check("electron: E x B drift speed", slope / drift - 1, 0.02)
    check("electron: gyroradius along x", np.ptp(x) / 2 / rho - 1, 0.02)
    check(
        "electron: gyroradius along y",
        np.ptp(y - slope * t - intercept) / 2 / rho - 1,
        0.02,
    )


def species():
    uniform()
    t, x, y, z, gamma = load("electron_boris")
    slope, intercept = np.polyfit(t, y, 1)
    # omega_c*dt = 20/gamma0
    rho = U * m_e / (e * B0) * np.sqrt(1 + (10 / gamma0) ** 2)
    check("electron_boris: E x B drift speed", slope / (-1.0e6 / B0) - 1, 0.02)
    check("electron_boris: gyroradius along x", np.ptp(x) / 2 / rho - 1, 0.02)
    check(
        "electron_boris: gyroradius along y",
        np.ptp(y - slope * t - intercept) / 2 / rho - 1,
        0.02,
    )


def columns():
    # Column numbers: see the header of the file (BeamRelevant in 2D)
    data = np.loadtxt("diags/reducedfiles/beam.txt")
    size = np.hypot(data[:, 8], data[:, 9])
    # Averages, since the walls make the size oscillate by a few percent
    n = len(size) // 4
    change = np.mean(size[-n:]) / np.mean(size[:n]) - 1
    check("change of the rms size of the pair of columns", change, 0.02)
    check("lost charge", 1 - data[-1, 18] / data[0, 18], 0.001)


def neutral():
    t, x, y, z, gamma = load("neutral")
    v = np.array([0.001, 0.002, 0.003]) * c / np.sqrt(1 + 1.4e-5)
    error = max(np.max(np.abs(p - vi * t)) for p, vi in zip((x, y, z), v))
    check("neutral: distance from a straight line (m)", error, 1e-9)


tests = {
    "columns": columns,
    "grid": grid,
    "grid_mirror": grid_mirror,
    "mirror_efield": mirror_efield,
    "neutral": neutral,
    "species": species,
    "uniform": uniform,
}
tests[sys.argv[1]]()
assert not failures, f"failed: {failures}"
