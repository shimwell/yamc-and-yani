"""Periodic planes: Plane(boundary="periodic").

Void geometry, so no nuclear data: a particle's path is set by its source
direction alone, so a short bar with periodic ends and a very long bar give
the same track lengths. Transport through material is checked against
mirrors in ``integration_tests/test_periodic_transport.py``.
"""

import numpy as np
import pytest
import yamc


def _box(half, x_boundary, yz_boundary="vacuum"):
    region = None
    for axis, h, boundary in (("x", half[0], x_boundary), ("y", half[1], yz_boundary), ("z", half[2], yz_boundary)):
        slab = (
            yamc.Plane(axis=axis, offset=-h, boundary=boundary).above
            & yamc.Plane(axis=axis, offset=h, boundary=boundary).below
        )
        region = slab if region is None else region & slab
    return region


def _run(cell, tallies=(), particles=4000, **kwargs):
    model = yamc.Model(
        geometry=yamc.Geometry([cell]),
        tallies=list(tallies),
        source=yamc.NeutronSource(position=(1.0, 2.0, 0.5), energy=14.1e6),
        **kwargs,
    )
    return model.simulate_transport(total_particles=particles, seed=1)


def test_boundary_is_set_read_and_shown():
    plane = yamc.Plane(axis="x", offset=0.0, boundary="periodic")
    assert plane.boundary == "periodic"
    assert "boundary='periodic'" in repr(plane)


def test_a_periodic_bar_has_the_track_length_of_an_endless_one():
    """Leaving one end of the bar, a particle comes back in at the other, so
    its path is the straight path along an endless bar."""
    short = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic"))
    long = yamc.Cell(region=_box((1e5, 5.0, 5.0), "vacuum"))
    tally_short = yamc.Tally(scores=["flux"], cells=short)
    tally_long = yamc.Tally(scores=["flux"], cells=long)
    a = _run(short, [tally_short])[tally_short].mean
    b = _run(long, [tally_long])[tally_long].mean
    assert a == pytest.approx(b, rel=1e-6)


def test_a_particle_leaving_one_plane_comes_in_through_the_other():
    """A particle leaving through x = -5 (towards -x) comes in through
    x = +5 still heading for -x, and one leaving through x = +5 comes in
    through x = -5: each plane's crossings one way match the other's."""
    lo = yamc.Plane(axis="x", offset=-5.0, boundary="periodic")
    hi = yamc.Plane(axis="x", offset=5.0, boundary="periodic")
    region = lo.above & hi.below & _box((1e9, 5.0, 5.0), "vacuum")
    cell = yamc.Cell(region=region)
    tally = yamc.Tally(scores=["current-above", "current-below"], surfaces=[lo, hi])
    (above_lo, above_hi), (below_lo, below_hi) = np.reshape(_run(cell, [tally])[tally].mean, (2, 2))
    assert below_lo > 0.1 and above_hi > 0.1
    assert below_lo == pytest.approx(below_hi, rel=1e-12)
    assert above_hi == pytest.approx(above_lo, rel=1e-12)


def test_a_periodic_plane_needs_a_parallel_partner():
    lo = yamc.Plane(axis="x", offset=-5.0, boundary="periodic")
    hi = yamc.Plane(axis="x", offset=5.0, boundary="vacuum")
    with pytest.raises(ValueError, match="exactly one parallel"):
        yamc.Geometry([yamc.Cell(region=lo.above & hi.below & _box((9.0, 5.0, 5.0), "vacuum"))])
    ball = yamc.Sphere(radius=5.0, boundary="periodic")
    with pytest.raises(ValueError, match="only planes"):
        yamc.Geometry([yamc.Cell(region=ball.below)])


def test_a_void_closed_by_periodic_planes_loses_its_particles():
    cell = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic", "periodic"))
    model = yamc.Model(
        geometry=yamc.Geometry([cell]),
        source=yamc.NeutronSource(position=(1.0, 2.0, 0.5), energy=14.1e6),
        max_lost_particles=100,
    )
    model.simulate_transport(total_particles=20, seed=1)
    assert len(model.lost_particles) == 20


def test_delta_tracking_refuses_periodic_surfaces():
    cell = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic"))
    for mode in ("woodcock", "hybrid"):
        with pytest.raises(ValueError, match="periodic"):
            _run(cell, tracking_mode=mode)
