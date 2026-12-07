# When can a first-wall tile be picked up by hand?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

A tungsten tile taken off the first wall of a fusion machine is intensely
radioactive. Whether a person can handle it, rather than a remote manipulator,
comes down to its contact dose rate: the dose rate with a hand on its surface.
This example irradiates a tungsten tile in a first-wall spectrum, follows its
contact dose rate from shutdown out to a thousand years, and finds when it
falls below a hands-on limit, and which nuclides decide that.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum

The neutron spectrum at the first wall is a 14 MeV peak from the plasma above a
tail of neutrons that have scattered back from the blanket. A coarse histogram
of that shape is assumed here. For a real machine the spectrum comes from a
transport calculation of its geometry, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does: its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra)
gives one per cell, and its group values can be passed straight in as the
`probabilities` below. See [Spectra](../usage.md#spectra).

```python
import math

import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

# A first-wall spectrum: a 14 MeV peak from the plasma above a broad
# scattered tail. Replace it with your own, such as a yamc tally.
first_wall = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.02, 0.05, 0.08, 0.08, 0.15, 0.20, 0.10, 0.32],
    )
)
```

## Irradiate the tile

Two full-power years at a total flux of 5e14 n/cm²/s, then cooling steps from
an hour to a thousand years, log-spaced by
[`cooldown_steps`](../usage.md#schedules):

```python
# Contact dose is the dose rate at the surface of a thick slab of the material,
# so it needs no volume: a bigger tile of the same material reads the same.
tile = yani.Material(composition={"W": 1.0}, density=19.3)

# Two full-power years at 5e14 n/cm2/s, then cooling from an hour to 1000 years.
cooling = yani.cooldown_steps((1, "h"), (1000, "a"), 70)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(2, "a"), source=first_wall)] + cooling
)
results = tile.transmute(schedule=schedule)
cooled = results.step_materials(material_id=tile.id)[1:]   # drop the irradiation step
```

## When does it fall below the limit?

The effective dose rate is the one handling limits are written in. 10 µSv/h is
used here as the hands-on limit; set it to the one that applies to you. The
crossing is interpolated between cooling steps:

```python
years = []
elapsed = 0.0
for step in cooling:
    elapsed += step.duration
    years.append(elapsed / (365.25 * 86400))
dose = [m.contact_dose(dose_quantity="effective", units="uSv/h") for m in cooled]

def first_below(limit: float) -> float | None:
    """The cooling time in years at which the dose first falls below `limit`,
    interpolated log-log between steps, or None if it never does."""
    for i in range(1, len(dose)):
        if dose[i] < limit <= dose[i - 1]:
            f = math.log(limit / dose[i - 1]) / math.log(dose[i] / dose[i - 1])
            return years[i - 1] * (years[i] / years[i - 1]) ** f
    return None

print(f"at shutdown: {dose[0] / 1e6:.3g} Sv/h")
t = first_below(10.0)
print("below 10 uSv/h:", "never" if t is None else f"after {t:.3g} years")
print(f"after 1000 years: {dose[-1]:.3g} uSv/h")
```

```text
at shutdown: 1.47e+05 Sv/h
below 10 uSv/h: never
after 1000 years: 14.8 uSv/h
```

It never does. To see why, plot the total with the nuclides behind it.
[`largest_contributors`](../usage.md#results) picks the ones with the largest
share of the dose at any time, so the long-lived ones that carry the tail are
kept beside the short-lived ones that dominate at shutdown, and everything else
is summed into "other":

```python
import matplotlib.pyplot as plt

# The nine nuclides with the largest share of the total at any time, so the
# long-lived ones that carry the tail are kept along with the short-lived ones.
series = yani.largest_contributors(cooled, units="uSv/h", count=9)

fig, ax = plt.subplots()
ax.plot(years, dose, color="black", linewidth=2, label="total")
for name, values in series.items():
    other = name == "other"
    ax.plot(years, values, label=name, color="black" if other else None, linestyle=":" if other else "-")
ax.axhline(10, color="red", linestyle="--", label="10 µSv/h")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-2, dose[0] * 4)
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("contact dose rate [µSv/h]")
ax.legend(fontsize="small", ncol=2)
fig.savefig("first_wall_contact_dose.png", dpi=150)
```

![Contact dose rate of the tungsten tile against time after shutdown](../images/first_wall_contact_dose.png)

At shutdown the tile reads about 1.5×10⁵ Sv/h, nearly all of it W187 (24 hour
half-life) from capture on W186. Once that has gone, within weeks, Ta182 (114
days) carries the dose for years, with Re184 beside it. By ten years the dose
has fallen by seven decades. Ta179 takes over for a while, and then Hf178m2,
with its 31 year half-life, carries the dose for the next two centuries.

What sets the floor is Re186m, made by capture on Re185, which W184 makes in
turn. Its half-life is about 200,000 years, and it decays to Re186, whose
photons give the dose. That is why the Re186 line falls and then turns flat:
the Re186 made directly during the irradiation decays with its own 3.7 day
half-life over the first few months, until what is left is the Re186 that
Re186m keeps making, in equilibrium with it and decaying only as slowly as
Re186m does. The pair holds the tile at about 15 µSv/h indefinitely,
just above the limit, so under this irradiation a tungsten tile is never
hands-on material. Whether it gets there depends on the fluence: a shorter
irradiation or a softer spectrum makes less Re186m. That is the question to
put to this calculation with your own spectrum and lifetime.
