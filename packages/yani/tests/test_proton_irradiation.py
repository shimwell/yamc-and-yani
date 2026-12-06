"""A proton irradiation through ``Material.transmute``.

A ``Pulse`` carrying a ``ProtonSource`` irradiates with protons: the rates are
the proton cross sections folded against the beam, the products are the
proton's (``(p,2n)``, not ``(n,2n)``), and the inventory is solved as a
neutron's is. The case is the route to the medical isotope Tc99m, Mo100(p,2n),
at the 16 MeV of a hospital cyclotron, from the TENDL-2025 evaluation.

Every reference number here is worked out apart from the code under test: the
cross section is read from the evaluation's text by the few lines of
``_mf3`` below, the inventory is the Bateman solution, and the thick-target
rate is Simpson's rule on sigma over the stopping power.
"""

import lzma
import math
import re
from pathlib import Path

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")

CRATES = Path(__file__).resolve().parents[3] / "crates"
PROTON = CRATES / "yani-convert" / "tests" / "fixtures" / "p-042_Mo_100_tendl-2025_trimmed.endf.xz"
NEUTRON = CRATES / "yani-convert" / "tests" / "fixtures" / "n-041_Nb_093_tendl-2025_trimmed.endf.xz"
DECAY = [
    CRATES / "endf" / "fixtures" / name
    for name in (
        "dec-042_Mo_100.endf.xz",
        "dec-043_Tc_099.endf.xz",
        "dec-043_Tc_099m1.endf.xz",
    )
]

ENERGY = 16.0e6  # eV
FLUX = 1.0e13  # protons/cm2/s
BEAM_ON = 3600.0  # s
TC99M_HALF_LIFE = 21624.12  # s, ENDF/B-VIII.1


def _plain(source, into):
    """Decompress one fixture into *into*, returning the written path."""
    assert source.is_file(), f"missing fixture {source}"
    target = into / source.name.removesuffix(".xz")
    target.write_bytes(lzma.decompress(source.read_bytes()))
    return str(target)


def _number(field):
    """An ENDF real, which writes 1.6E+7 as ``1.600000+7``."""
    field = field.strip()
    if not field:
        return 0.0
    return float(re.sub(r"(?<=[\d.])([+-])", r"e\1", field))


def _mf3(path, mt):
    """The MF=3 cross section of *mt* as (energies in eV, barns), read from the
    evaluation's text. Linear interpolation is checked, not assumed."""
    lines = [
        line
        for line in Path(path).read_text().splitlines()
        if line[70:72] == " 3" and int(line[72:75]) == mt
    ]
    head = lines[1]
    ranges, points = int(head[44:55]), int(head[55:66])
    fields = [line[i : i + 11] for line in lines[2:] for i in range(0, 66, 11)]
    interpolation = [int(f) for f in fields[: 2 * ranges]]
    assert set(interpolation[1::2]) == {2}, "the fixture's MF=3 is linear-linear"
    start = 6 * math.ceil(2 * ranges / 6)
    values = [_number(f) for f in fields[start : start + 2 * points]]
    return values[0::2], values[1::2]


def _at(table, energy):
    """Linear interpolation in a (energies, values) table."""
    energies, values = table
    for i in range(len(energies) - 1):
        if energies[i] <= energy <= energies[i + 1] and energies[i + 1] > energies[i]:
            share = (energy - energies[i]) / (energies[i + 1] - energies[i])
            return values[i] + share * (values[i + 1] - values[i])
    return 0.0


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """The proton evaluation converted once: its cross sections, its
    reactions and its isomeric branching, beside the decay data."""
    root = tmp_path_factory.mktemp("proton")
    endf = root / "endf"
    endf.mkdir()
    proton = _plain(PROTON, endf)
    decay = [_plain(path, endf) for path in DECAY]
    cross_sections = root / "proton"
    written = yani.convert_proton_xs(proton, str(cross_sections), library="tendl-2025")
    chain = root / "chain"
    yani.convert_transmutation(
        decay_files=decay,
        fpy_files=[],
        neutron_files=[],
        proton_files=[proton],
        output_path=str(chain),
        library="tendl-2025",
        subsections=["decay", "proton_reactions"],
    )
    yani.convert_branching(
        neutron_files=[],
        proton_files=[proton],
        decay_files=decay,
        output_path=str(chain),
        library="tendl-2025",
    )
    return {
        "endf": proton,
        "decay": decay,
        "cross_sections": cross_sections,
        "nuclide": Path(written),
        "chain": chain,
    }


@pytest.fixture
def proton_data(converted):
    """The settings a proton irradiation reads, pointed at the conversion."""
    yani.proton_cross_section_data = str(converted["cross_sections"])
    yani.transmutation_decay_data = str(converted["chain"])
    yani.transmutation_proton_reactions = str(converted["chain"])
    yani.transmutation_proton_branch_ratios = str(converted["chain"])
    return converted


def _molybdenum(volume=None):
    material = yani.Material(composition={"Mo100": 1.0}, density=10.22, volume=volume)
    return material


def _schedule(source, cooling=7200.0):
    return yani.PulseSchedule(
        [
            yani.Pulse(rate=FLUX, duration=BEAM_ON, source=source),
            yani.Cooldown(duration=cooling),
        ]
    )


def _rate(results, material, reaction="(p,2n)"):
    """The edges of one reaction of Mo100 in the first step, by target."""
    return dict(results.get_reaction_rates(material.id, 0)["Mo100"][reaction])


def test_the_converter_writes_a_protons_data_under_its_own_names(converted):
    assert converted["nuclide"].name == "Mo100.arrow"
    assert (converted["nuclide"] / "reactions.arrow").is_file()
    chain = converted["chain"]
    assert (chain / "proton_reactions" / "reactions.arrow").is_file()
    assert (chain / "proton_branching" / "branching.arrow").is_file()
    # Nothing is written where a neutron's reactions are read from.
    assert not (chain / "reactions").exists()
    assert not (chain / "branching").exists()


def test_a_thin_target_reacts_at_the_evaluations_rate(proton_data):
    material = _molybdenum()
    results = material.transmute(schedule=_schedule(yani.ProtonSource(energy=ENERGY)))

    sigma = _at(_mf3(proton_data["endf"], 16), ENERGY)
    assert sigma > 0.1, f"Mo100(p,2n) at 16 MeV is {sigma} b"
    edges = _rate(results, material)
    total = sum(edges.values())
    assert total == pytest.approx(sigma * 1e-24 * FLUX, rel=1e-3)
    # Both states of Tc99 are made, and nothing is named for a neutron.
    assert set(edges) == {"Tc99", "Tc99_m1"}
    kinds = results.get_reaction_rates(material.id, 0)["Mo100"]
    assert all(kind.startswith("(p,") for kind in kinds), sorted(kinds)

    # Tc99m after the beam and after two hours' decay: the Bateman solution
    # of a constant production and one decay constant. The Mo100 burned in an
    # hour is parts in 1e8, so its density is the start's.
    decay = math.log(2.0) / TC99M_HALF_LIFE
    start = results.get_nuclide_density(material.id, "Mo100", 0)
    made = start * edges["Tc99_m1"] / decay * (1.0 - math.exp(-decay * BEAM_ON))
    after_beam = results.get_nuclide_density(material.id, "Tc99_m1", 1)
    after_decay = results.get_nuclide_density(material.id, "Tc99_m1", 2)
    assert after_beam == pytest.approx(made, rel=2e-3)
    assert after_decay == pytest.approx(made * math.exp(-decay * 7200.0), rel=2e-3)


def test_a_thick_target_reacts_at_the_integral_of_sigma_over_stopping_power(proton_data):
    material = _molybdenum()
    # The molybdenum that takes the beam from 16 MeV to 10.
    exit_energy = 10.0e6
    thickness = material.proton_range(ENERGY) - material.proton_range(exit_energy)
    assert 0.01 < thickness < 0.05
    beam = yani.ProtonSource(energy=ENERGY, thickness=thickness)
    assert beam.thickness == thickness
    results = material.transmute(schedule=_schedule(beam))

    table = _mf3(proton_data["endf"], 16)
    panels = 4000
    width = (ENERGY - exit_energy) / panels
    integral = 0.0
    for i in range(panels + 1):
        energy = exit_energy + width * i
        weight = 1 if i in (0, panels) else (4 if i % 2 else 2)
        integral += weight * _at(table, energy) * 1e-24 / material.proton_stopping_power(energy)
    integral *= width / 3.0
    total = sum(_rate(results, material).values())
    assert total == pytest.approx(FLUX / thickness * integral, rel=1e-3)


def test_a_beam_that_stops_makes_the_same_activity_in_any_thicker_slab(proton_data):
    """A slab thicker than the range adds atoms the beam never reaches: the
    rate per atom, averaged over the slab, falls as the thickness rises, and
    the reactions per second do not change."""
    reactions = []
    for thickness in (0.2, 0.4):
        material = _molybdenum(volume=thickness)  # 1 cm2 of beam
        assert material.proton_range(ENERGY) < thickness
        results = material.transmute(
            schedule=_schedule(yani.ProtonSource(energy=ENERGY, thickness=thickness))
        )
        per_atom = sum(_rate(results, material).values())
        atoms_per_cm3 = results.get_nuclide_density(material.id, "Mo100", 0) * 1e24
        reactions.append(per_atom * atoms_per_cm3 * thickness)
    assert reactions[0] == pytest.approx(reactions[1], rel=1e-9)
    # A 16 MeV proton makes Tc99 in about one stop in 2000.
    assert 1e-4 < reactions[0] / FLUX < 2e-3


def test_a_histogram_is_the_spectrum_as_given(proton_data):
    material = _molybdenum()
    spectrum = yani.sources.Histogram([14.0e6, 15.0e6, 16.0e6], [1.0, 3.0])
    results = material.transmute(schedule=_schedule(yani.ProtonSource(energy=spectrum)))
    table = _mf3(proton_data["endf"], 16)

    def mean(low, high, panels=2000):
        width = (high - low) / panels
        return sum(_at(table, low + width * (i + 0.5)) for i in range(panels)) / panels

    expected = (0.25 * mean(14.0e6, 15.0e6) + 0.75 * mean(15.0e6, 16.0e6)) * 1e-24 * FLUX
    assert sum(_rate(results, material).values()) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "setting, value",
    [
        ("proton_cross_section_data", "tendl-2025"),
        ("proton_cross_section_data", None),
        ("transmutation_proton_reactions", "tendl-2025"),
        ("transmutation_proton_reactions", False),
        ("transmutation_proton_reactions", None),
        ("transmutation_proton_branch_ratios", "tendl-2025"),
        ("transmutation_proton_branch_ratios", ["jendl-5", "tendl-2025"]),
        ("transmutation_proton_branch_ratios", None),
    ],
)
def test_the_proton_settings_read_back_as_assigned(setting, value):
    setattr(yani, setting, value)
    assert getattr(yani, setting) == value


def test_proton_cross_sections_can_be_named_per_nuclide(converted):
    by_nuclide = {"Mo100": str(converted["nuclide"])}
    yani.proton_cross_section_data = by_nuclide
    assert yani.proton_cross_section_data == by_nuclide
    with pytest.raises(ValueError, match="proton_cross_section_data"):
        yani.proton_cross_section_data = {"Mo100": "/no/such/Mo100.arrow"}


def test_neutron_settings_do_not_supply_a_protons_data(converted):
    """The same MT is a different reaction to each projectile, so a proton
    irradiation never falls back on what a neutron's reads."""
    yani.transmutation_decay_data = str(converted["chain"])
    yani.neutron_cross_section_data = str(converted["cross_sections"])
    yani.transmutation_reactions = str(converted["chain"])
    schedule = _schedule(yani.ProtonSource(energy=ENERGY))
    with pytest.raises(ValueError, match="transmutation_proton_reactions"):
        _molybdenum().transmute(schedule=schedule)
    yani.transmutation_proton_reactions = str(converted["chain"])
    with pytest.raises(ValueError, match="proton_cross_section_data"):
        _molybdenum().transmute(schedule=schedule)


def test_a_protons_folder_is_not_read_as_a_neutrons(converted):
    yani.neutron_cross_section_data = str(converted["cross_sections"])
    material = _molybdenum()
    with pytest.raises(Exception, match="proton"):
        material.read_nuclear_data()


def test_what_a_proton_irradiation_does_not_do_is_refused(proton_data):
    beam = yani.ProtonSource(energy=ENERGY)
    schedule = _schedule(beam)
    with pytest.raises(ValueError, match="not supported for a proton irradiation"):
        _molybdenum().transmute(schedule=schedule, data_uncertainty=yani.DataUncertainty())
    with pytest.raises(ValueError, match="not supported for a proton irradiation"):
        _molybdenum().transmute(schedule=schedule, self_shielding_chord=1.0)
    with pytest.raises(ValueError, match="not supported for a proton irradiation"):
        _molybdenum().transmute(schedule=schedule, displacement_damage=True)
    # A flux error belongs to an uncertainty run, which there is none of.
    with pytest.raises(ValueError, match="flux error is not supported for a ProtonSource"):
        yani.Pulse(rate=FLUX, duration=1.0, source=beam, flux_std_dev=[0.1])
    # One schedule, one particle.
    neutrons = yani.NeutronSource(energy=yani.sources.Histogram([1.0, 2.0e7], [1.0]))
    with pytest.raises(ValueError, match="one particle"):
        yani.PulseSchedule(
            [
                yani.Pulse(rate=FLUX, duration=1.0, source=beam),
                yani.Pulse(rate=FLUX, duration=1.0, source=neutrons),
            ]
        )
    # Above the evaluation there is no cross section, and no rate is made up.
    with pytest.raises(ValueError, match="lies above"):
        _molybdenum().transmute(schedule=_schedule(yani.ProtonSource(energy=2.5e8)))


@pytest.fixture(scope="module")
def beryllium(tmp_path_factory):
    """ENDF/B-VIII.1's Be9, evaluated to 113 MeV, and the tritium it gives
    off, evaluated to 20 MeV: a target and one of its own products whose
    evaluations end at different energies."""
    fixtures = CRATES / "yani-convert" / "tests" / "fixtures"
    root = tmp_path_factory.mktemp("beryllium")
    endf = root / "endf"
    endf.mkdir()
    protons = [
        _plain(fixtures / name, endf)
        for name in ("p-004_Be_009_endfb81.endf.xz", "p-001_H_003_endfb81.endf.xz")
    ]
    decay = [
        _plain(fixtures / name, endf)
        for name in ("dec-004_Be_009.endf.xz", "dec-001_H_003.endf.xz")
    ]
    for proton in protons:
        yani.convert_proton_xs(proton, str(root / "proton"), library="endf-b8.1")
    yani.convert_transmutation(
        decay_files=decay,
        fpy_files=[],
        neutron_files=[],
        proton_files=protons,
        output_path=str(root / "chain"),
        library="endf-b8.1",
        subsections=["decay", "proton_reactions"],
    )
    return root


@pytest.fixture
def beryllium_data(beryllium):
    yani.proton_cross_section_data = str(beryllium / "proton")
    yani.transmutation_decay_data = str(beryllium / "chain")
    yani.transmutation_proton_reactions = str(beryllium / "chain")
    return beryllium


def _one_pulse(energy):
    return yani.PulseSchedule(
        [yani.Pulse(rate=FLUX, duration=BEAM_ON, source=yani.ProtonSource(energy=energy))]
    )


def test_a_product_evaluated_short_of_the_beam_is_a_gap_and_not_a_refusal(beryllium_data):
    """Be9 at 30 MeV gives off tritium, and ENDF/B-VIII.1's p+H3 ends at 20 MeV.
    A library with no p+H3 at all would leave the tritium unreacted and run,
    so one whose p+H3 stops short runs too, and says what it did not count."""
    material = yani.Material(composition={"Be9": 1.0}, density=1.85)
    said = r"the evaluation of 1 nuclide this run produces \(H3\) ends below the top of the spectrum"
    with pytest.warns(UserWarning, match=said):
        results = material.transmute(schedule=_one_pulse(30.0e6))
    above = results.data_gaps[material.id]["above_evaluation"]
    assert above == {"H3": {"top_energy": 2.0e7, "flux_share": 1.0}}
    # The tritium is made, and counted.
    assert results.get_nuclide_density(material.id, "H3", 1) > 0.0

    # Under 20 MeV nothing is short, and nothing is said.
    material = yani.Material(composition={"Be9": 1.0}, density=1.85)
    results = material.transmute(schedule=_one_pulse(16.0e6))
    assert results.data_gaps[material.id]["above_evaluation"] == {}


def test_a_nuclide_in_the_beam_evaluated_short_of_it_is_refused(beryllium_data):
    """What the material starts with is what the answer is about: every rate
    on it would be understated, so that stays a refusal."""
    for composition in ({"H3": 1.0}, {"Be9": 1.0, "H3": 1.0e-6}):
        material = yani.Material(composition=composition, density=1.0)
        with pytest.raises(ValueError, match="lies above 2.0000e7 eV.*H3's evaluation"):
            material.transmute(schedule=_one_pulse(30.0e6))


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        ({"energy": 0.0}, ValueError, "positive number of eV"),
        ({"energy": float("nan")}, ValueError, "positive number of eV"),
        ({"energy": "16 MeV"}, TypeError, "number of eV"),
        ({"energy": True}, TypeError, "number of eV"),
        ({"energy": 16e6, "thickness": 0.0}, ValueError, "positive number of cm"),
        ({"energy": 16e6, "thickness": -0.1}, ValueError, "positive number of cm"),
        ({"energy": 3e8, "thickness": 0.1}, ValueError, "stopping power"),
    ],
)
def test_a_beam_that_is_not_one_is_refused(arguments, error, message):
    with pytest.raises(error, match=message):
        yani.ProtonSource(**arguments)


def test_a_thickness_needs_one_energy():
    spectrum = yani.sources.Histogram([14.0e6, 16.0e6], [1.0])
    with pytest.raises(ValueError, match="a beam of one energy"):
        yani.ProtonSource(energy=spectrum, thickness=0.1)


def test_a_beam_says_what_it_is():
    beam = yani.ProtonSource(energy=16e6, thickness=0.03)
    assert beam.energy == 16e6
    assert beam.thickness == 0.03
    assert repr(beam) == "ProtonSource(energy=16000000.0, thickness=0.03)"
    assert yani.ProtonSource(energy=16e6).thickness is None
    spectrum = yani.sources.Histogram([14.0e6, 16.0e6], [1.0])
    assert yani.ProtonSource(energy=spectrum).energy.boundaries == [14.0e6, 16.0e6]


def test_a_file_under_the_wrong_keyword_is_refused(converted, tmp_path):
    neutron = _plain(NEUTRON, tmp_path)
    # A neutron evaluation is not a proton's cross sections,
    with pytest.raises(RuntimeError, match="NSUB"):
        yani.convert_proton_xs(neutron, str(tmp_path / "xs"))
    # nor its reactions, nor its branching,
    with pytest.raises(RuntimeError, match="incident neutron"):
        yani.convert_transmutation(
            decay_files=converted["decay"],
            fpy_files=[],
            neutron_files=[],
            proton_files=[neutron],
            output_path=str(tmp_path / "chain"),
            subsections=["proton_reactions"],
        )
    with pytest.raises(RuntimeError, match="incident neutron evaluation among an incident proton"):
        yani.convert_branching(
            neutron_files=[],
            proton_files=[neutron],
            decay_files=converted["decay"],
            output_path=str(tmp_path / "chain"),
        )
    # and a proton evaluation is not a neutron's.
    with pytest.raises(RuntimeError, match="incident proton"):
        yani.convert_transmutation(
            decay_files=converted["decay"],
            fpy_files=[],
            neutron_files=[converted["endf"]],
            output_path=str(tmp_path / "chain"),
            subsections=["reactions"],
        )
    with pytest.raises(ValueError, match="not both"):
        yani.convert_branching(
            neutron_files=[neutron],
            proton_files=[converted["endf"]],
            decay_files=converted["decay"],
            output_path=str(tmp_path / "chain"),
        )
