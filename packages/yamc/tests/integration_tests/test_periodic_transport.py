"""Transport through material in a lattice cell with periodic sides.

A cell that is symmetric about its faces, with its source at the centre,
stands for an infinite lattice whether its sides are periodic or mirrors:
both must give the same flux, within statistics.
"""

import numpy as np
import yamc

N_PARTICLES = 100_000
Z_MAX = 4.0


def _material(name, nuclide, density):
    m = yamc.Material(composition={nuclide: 1.0}, density=density, name=name, temperature=294)
    m.read_nuclear_data({nuclide: f"tests/{nuclide}.arrow"})
    return m


def _run(boundary, pin_mat, matrix_mat):
    walls = None
    for axis, h, b in (("x", 5.0, boundary), ("y", 5.0, boundary), ("z", 20.0, "vacuum")):
        slab = yamc.Plane(axis=axis, offset=-h, boundary=b).above & yamc.Plane(axis=axis, offset=h, boundary=b).below
        walls = slab if walls is None else walls & slab
    pin = yamc.Sphere(radius=3.0)
    cells = [
        yamc.Cell(region=pin.below, material=pin_mat, name="pin"),
        yamc.Cell(region=pin.above & walls, material=matrix_mat, name="matrix"),
    ]
    tallies = [yamc.Tally(scores=["flux"], name=c.name, cells=c) for c in cells]
    source = yamc.NeutronSource(position=[0.0, 0.0, 0.0], energy=yamc.sources.Discrete([14.06e6], [1.0]))
    model = yamc.Model(geometry=yamc.Geometry(cells), tallies=tallies, source=source)
    results = model.simulate_transport(total_particles=N_PARTICLES, seed=7)
    return {t.name: (float(results[t].aggregate_mean), float(results[t].aggregate_std_dev)) for t in tallies}


def test_a_periodic_lattice_cell_matches_a_mirrored_one():
    pin_mat, matrix_mat = _material("pin", "Fe56", 7.874), _material("matrix", "Be9", 1.85)
    periodic = _run("periodic", pin_mat, matrix_mat)
    mirrored = _run("reflective", pin_mat, matrix_mat)
    for name, (mean, std) in periodic.items():
        other, other_std = mirrored[name]
        z = abs(mean - other) / np.hypot(std, other_std)
        assert z < Z_MAX, f"{name}: periodic {mean} +/- {std} vs mirrored {other} +/- {other_std}"
