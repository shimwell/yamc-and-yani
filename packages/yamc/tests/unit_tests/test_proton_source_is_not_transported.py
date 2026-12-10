"""A ``ProtonSource`` irradiates a material and is never transported.

Protons are folded against a material's proton cross sections by
``Material.transmute`` and ``yamc.transmute``, from the flux each ``Pulse``
states. Nothing here tracks a proton through a geometry, so every entry point
that would have to is refused by name, where the mistake is made, and not at
the first unrelated error downstream.
"""

import os

import pytest

yamc = pytest.importorskip("yamc")

TESTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "crates", "yamc", "tests"
)
FE56 = os.path.join(TESTS_DIR, "Fe56.arrow")


def _beam():
    return yamc.ProtonSource(energy=16e6)


def _geometry():
    material = yamc.Material(
        composition={"Fe56": 1.0}, density=7.874, temperature=294, name="iron"
    )
    material.read_nuclear_data({"Fe56": FE56})
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    return yamc.Geometry([yamc.Cell(name="core", region=sphere.below, material=material)])


def _proton_schedule():
    return yamc.PulseSchedule(
        [
            yamc.Pulse(rate=1e12, duration=(1, "h"), source=_beam()),
            yamc.Cooldown(duration=(1, "h")),
        ]
    )


@pytest.mark.parametrize("as_list", [False, True])
def test_a_model_refuses_a_proton_source(as_list):
    source = [_beam()] if as_list else _beam()
    with pytest.raises(TypeError, match="a ProtonSource is not a transport source"):
        yamc.Model(geometry=_geometry(), source=source, verbose=[])


def test_a_proton_source_beside_a_neutron_source_is_refused():
    neutrons = yamc.NeutronSource(
        position=(0.0, 0.0, 0.0), energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    with pytest.raises(TypeError, match="a ProtonSource is not a transport source"):
        yamc.Model(geometry=_geometry(), source=[neutrons, _beam()], verbose=[])


@pytest.mark.parametrize("method", ["coupled", "independent"])
def test_simulate_transmutation_refuses_a_proton_schedule(method):
    neutrons = yamc.NeutronSource(
        position=(0.0, 0.0, 0.0), energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    model = yamc.Model(geometry=_geometry(), source=neutrons, verbose=[])
    with pytest.raises(ValueError, match="simulate_transmutation does not take a schedule"):
        model.simulate_transmutation(
            method=method, schedule=_proton_schedule(), total_particles=100, seed=1
        )


def test_time_correct_tally_refuses_a_proton_schedule():
    # The refusal comes before the results are looked at, so none are needed.
    with pytest.raises(ValueError, match="time_correct_tally does not take a schedule"):
        _proton_schedule().time_correct_tally(object())
