"""Benchmark cases for weight-window studies.

Each case is a concrete shield between a point source and a detector cell,
with or without a duct through it, small enough that an analog reference is
affordable. The cases rebuild the suite issue #27 judged entry splitting on:
solid shields at several window voxel sizes, straight, offset and dogleg
ducts, for neutrons, photons and a coupled neutron-photon run.

``build(name)`` returns a :class:`Case`: a function making the model for a
list of weight windows, the detector tally, the window mesh and the particles
to generate windows for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

HALF_WIDTH = 60.0  # cm, x and y extent of the world either side of 0
DUCT_RADIUS = 5.0  # cm
OFFSET = 25.0  # cm, x of an offset duct or of a dogleg's second leg


@dataclass
class Case:
    """One benchmark case."""

    name: str
    make_model: Callable[[list], yamc.Model]
    tally: str
    window_mesh: yamc.RegularRectangularMesh
    particles: list[str]
    description: str
    detector_particle: str
    extra: dict = field(default_factory=dict)


def _concrete():
    return yamc.materials.pnnl.material("Concrete, Ordinary (NBS 04)", name="concrete")


def _slab(z0, z1):
    return yamc.Plane(axis="z", offset=z0).above & yamc.Plane(axis="z", offset=z1).below


def _box(x0, x1, y0, y1, z0, z1):
    return (
        yamc.Plane(axis="x", offset=x0).above
        & yamc.Plane(axis="x", offset=x1).below
        & yamc.Plane(axis="y", offset=y0).above
        & yamc.Plane(axis="y", offset=y1).below
        & _slab(z0, z1)
    )


def _shield_case(
    name,
    *,
    particle,
    thickness,
    duct,
    voxel,
    energy,
    coupled=False,
    description="",
):
    """A shield ``thickness`` cm thick between a point source 20 cm in front
    of it and a 20 cm detector cube 10 cm behind it.

    ``duct`` is ``None``, ``"straight"`` (on the source axis), ``"offset"``
    (parallel to it, ``OFFSET`` cm away, so no line of sight) or ``"dogleg"``
    (on axis for the first half, then ``OFFSET`` cm away).
    """
    L = thickness
    z_lo, z_hi = -40.0, L + 40.0
    r = DUCT_RADIUS
    concrete = _concrete()

    if duct is None:
        duct_region = None
        det_x = 0.0
    elif duct == "straight":
        duct_region = yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=r).below & _slab(0.0, L)
        det_x = 0.0
    elif duct == "offset":
        duct_region = yamc.Cylinder(axis="z", x0=OFFSET, y0=0.0, radius=r).below & _slab(0.0, L)
        det_x = OFFSET
    elif duct == "dogleg":
        leg1 = yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=r).below & _slab(0.0, L / 2 + r)
        leg2 = yamc.Cylinder(axis="z", x0=OFFSET, y0=0.0, radius=r).below & _slab(L / 2 - r, L)
        link = _box(0.0, OFFSET, -r, r, L / 2 - r, L / 2 + r)
        duct_region = leg1 | leg2 | link
        det_x = OFFSET
    else:
        raise ValueError(duct)

    detector = _box(det_x - 10.0, det_x + 10.0, -10.0, 10.0, L + 10.0, L + 30.0)

    def make_model(windows):
        # Every cell is bounded by the vacuum box, so a particle leaving through
        # a side wall leaves the geometry instead of staying in an unbounded slab.
        outer = (
            yamc.Plane(axis="x", offset=-HALF_WIDTH, boundary="vacuum").above
            & yamc.Plane(axis="x", offset=HALF_WIDTH, boundary="vacuum").below
            & yamc.Plane(axis="y", offset=-HALF_WIDTH, boundary="vacuum").above
            & yamc.Plane(axis="y", offset=HALF_WIDTH, boundary="vacuum").below
            & yamc.Plane(axis="z", offset=z_lo, boundary="vacuum").above
            & yamc.Plane(axis="z", offset=z_hi, boundary="vacuum").below
        )
        slab = outer & _slab(0.0, L)
        shield = slab if duct_region is None else slab & ~duct_region
        cells = [
            yamc.Cell(region=shield, material=concrete, name="shield"),
            yamc.Cell(region=detector, name="detector"),
            yamc.Cell(region=outer & ~_slab(0.0, L) & ~detector, name="void"),
        ]
        if duct_region is not None:
            cells.append(yamc.Cell(region=duct_region, name="duct"))
        geometry = yamc.Geometry(cells)
        det_cell = cells[1]
        tallies = [
            yamc.Tally(scores=["flux"], cells=det_cell, particle=p, name=f"detector_{p}")
            for p in (["neutron", "photon"] if coupled else [particle])
        ]
        if particle == "photon":
            source = yamc.PhotonSource(
                position=(0.0, 0.0, -20.0), energy=yamc.sources.Discrete([energy], [1.0])
            )
        else:
            source = yamc.NeutronSource(
                position=(0.0, 0.0, -20.0), energy=yamc.sources.Discrete([energy], [1.0])
            )
        return yamc.Model(
            geometry=geometry,
            source=source,
            tallies=tallies,
            variance_reduction=list(windows),
            transport_secondary_photons=coupled,
            verbose=[],
        )

    nx = int(round(2 * HALF_WIDTH / voxel))
    nz = int(round((z_hi - z_lo) / voxel))
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-HALF_WIDTH, -HALF_WIDTH, z_lo],
        upper_right=[HALF_WIDTH, HALF_WIDTH, z_lo + nz * voxel],
        shape=[nx, nx, nz],
    )
    particles = ["neutron", "photon"] if coupled else [particle]
    tally = f"detector_{'photon' if coupled else particle}"
    return Case(
        name=name,
        make_model=make_model,
        tally=tally,
        window_mesh=mesh,
        particles=particles,
        description=description,
        detector_particle="photon" if coupled else particle,
        extra={"thickness": L, "duct": duct, "voxel": voxel},
    )


# Model B of issue #26: a tokamak whose blanket, vessel and bioshield put about
# eighteen decades of neutron attenuation between the plasma and a detector
# outside the bioshield, where the photons' dose is about 170 times the
# neutrons'. Lengths in cm.
TOKAMAK_SHAPE = dict(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)
BIOSHIELD_INNER = 1600.0  # radius of the hall
BIOSHIELD_THICKNESS = 300.0
HALL_HALF_HEIGHT = 900.0  # floor and roof inner faces at -/+ this


def _tokamak_case(name, *, density_factor=1.0, description=""):
    """Model B of issue #26: a parametric tokamak plasma source, a 2 cm steel
    first wall, 1 m of Li4SiO4 blanket and a 20 cm steel vessel following the
    plasma's shape, an air hall, and a 3 m concrete bioshield (wall, floor and
    roof) with a 1 m detector cube outside the wall at the midplane. Neutron
    and photon dose (ICRP-116, AP) in the detector, from a coupled run.

    ``density_factor`` scales every material's density: at 0.25 the shielding
    is shallow enough for an analog reference, which is how #26 checked the
    local method where no reference exists at full density."""
    shape = yamc.sources.TokamakShape(**TOKAMAK_SHAPE)
    plasma = yamc.FluxSurface(shape, rho=1.0)
    first_wall_front = yamc.OffsetSurface(plasma, 15.0)
    first_wall_back = yamc.OffsetSurface(plasma, 17.0)
    blanket_back = yamc.OffsetSurface(plasma, 117.0)
    vessel_back = yamc.OffsetSurface(plasma, 137.0)
    f = density_factor
    steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
    steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel", density=steel.density * f)
    concrete = _concrete()
    concrete = yamc.materials.pnnl.material(
        "Concrete, Ordinary (NBS 04)", name="concrete", density=concrete.density * f
    )
    breeder = yamc.Material(composition={"Li4SiO4": 1.0}, density=1.5 * f, name="breeder")
    air = yamc.Material(composition={"N": 0.7847, "O": 0.2105}, density=0.001225 * f, name="air")

    r_in, r_out = BIOSHIELD_INNER, BIOSHIELD_INNER + BIOSHIELD_THICKNESS
    h_in, h_out = HALL_HALF_HEIGHT, HALL_HALF_HEIGHT + BIOSHIELD_THICKNESS
    world_r, world_h = r_out + 200.0, h_out + 100.0
    hall_wall = yamc.Cylinder(axis="z", radius=r_in)
    outer_wall = yamc.Cylinder(axis="z", radius=r_out)
    world_wall = yamc.Cylinder(axis="z", radius=world_r, boundary="vacuum")
    roof_in, roof_out = yamc.Plane(axis="z", offset=h_in), yamc.Plane(axis="z", offset=h_out)
    floor_in, floor_out = yamc.Plane(axis="z", offset=-h_in), yamc.Plane(axis="z", offset=-h_out)
    world_top = yamc.Plane(axis="z", offset=world_h, boundary="vacuum")
    world_bottom = yamc.Plane(axis="z", offset=-world_h, boundary="vacuum")
    hall = hall_wall.below & floor_in.above & roof_in.below
    shield = outer_wall.below & floor_out.above & roof_out.below & ~hall
    world = world_wall.below & world_bottom.above & world_top.below
    detector = _box(r_out + 50.0, r_out + 150.0, -50.0, 50.0, -50.0, 50.0)

    def make_model(windows):
        cells = [
            yamc.Cell(region=plasma.below, name="plasma"),
            yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape_off_layer"),
            yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=steel, name="first_wall"),
            yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder, name="blanket"),
            yamc.Cell(region=blanket_back.above & vessel_back.below, material=steel, name="vessel"),
            yamc.Cell(region=hall & vessel_back.above, material=air, name="hall"),
            yamc.Cell(region=shield, material=concrete, name="bioshield"),
            yamc.Cell(region=detector, name="detector"),
            yamc.Cell(region=world & ~hall & ~shield & ~detector, name="outside"),
        ]
        geometry = yamc.Geometry(cells)
        det_cell = cells[7]
        tallies = [
            yamc.Tally(scores=["flux"], cells=det_cell, dose_coefficients=(p, "AP"), name=f"detector_{p}")
            for p in ("neutron", "photon")
        ]
        sources = yamc.sources.tokamak_source(
            shape=shape,
            mode="H",
            ion_density_centre=1.09e20,
            ion_density_peaking_factor=1,
            ion_density_pedestal=1.09e20,
            ion_density_separatrix=3e19,
            ion_temperature_centre=45.9e3,
            ion_temperature_peaking_factor=8.06,
            ion_temperature_beta=6.0,
            ion_temperature_pedestal=6.09e3,
            ion_temperature_separatrix=0.1e3,
            pedestal_radius=0.8 * shape.minor_radius,
        )
        return yamc.Model(
            geometry=geometry,
            source=sources,
            tallies=tallies,
            variance_reduction=list(windows),
            transport_secondary_photons=True,
            verbose=[],
        )

    voxel = 50.0
    n_xy = int(round(2 * world_r / voxel))
    n_z = int(round(2 * world_h / voxel))
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-world_r, -world_r, -world_h],
        upper_right=[-world_r + n_xy * voxel, -world_r + n_xy * voxel, -world_h + n_z * voxel],
        shape=[n_xy, n_xy, n_z],
    )
    return Case(
        name=name,
        make_model=make_model,
        tally="detector_photon",
        window_mesh=mesh,
        particles=["neutron", "photon"],
        description=description,
        detector_particle="photon",
        extra={"density_factor": density_factor, "voxel": voxel},
    )


def _registry():
    n = dict(particle="neutron", energy=14.1e6)
    g = dict(particle="photon", energy=1.25e6)
    return {
        # Neutron shields, at three window voxel sizes.
        "n_solid_v10": dict(thickness=150.0, duct=None, voxel=10.0, **n),
        "n_solid_v20": dict(thickness=150.0, duct=None, voxel=20.0, **n),
        "n_solid_v40": dict(thickness=150.0, duct=None, voxel=40.0, **n),
        # Neutron ducts.
        "n_straight": dict(thickness=150.0, duct="straight", voxel=10.0, **n),
        "n_offset": dict(thickness=150.0, duct="offset", voxel=10.0, **n),
        "n_dogleg": dict(thickness=150.0, duct="dogleg", voxel=10.0, **n),
        # Photons, a 1.25 MeV point source.
        "g_solid": dict(thickness=90.0, duct=None, voxel=10.0, **g),
        "g_offset": dict(thickness=90.0, duct="offset", voxel=10.0, **g),
        "g_dogleg": dict(thickness=90.0, duct="dogleg", voxel=10.0, **g),
        # Coupled: a 14.1 MeV neutron source, prompt photons at the detector.
        "c_offset": dict(thickness=150.0, duct="offset", voxel=10.0, coupled=True, **n),
    }


TOKAMAKS = {
    # Model B of #26 at full density, and at 25% density, where an analog
    # run reaches the detector and gives a reference (at 40%, 3e6 analog
    # histories scored the photon dose once and the neutron dose never).
    "t_tokamak": dict(density_factor=1.0),
    "t_tokamak_d25": dict(density_factor=0.25),
}


CASES = list(_registry()) + list(TOKAMAKS)


def build(name: str) -> Case:
    """The case called ``name`` (one of :data:`CASES`)."""
    if name in TOKAMAKS:
        return _tokamak_case(name, **TOKAMAKS[name])
    spec = _registry()[name]
    return _shield_case(name, **spec)
