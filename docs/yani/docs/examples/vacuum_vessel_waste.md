# How long until a DEMO vacuum vessel is low level waste?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

The vacuum vessel of a power plant stays in the machine for its whole life, so
it takes the largest fluence of any component that is not replaced, and it is
a large mass of steel to dispose of at the end. In the UK, solid radioactive
waste is intermediate level (ILW) above 12 GBq per tonne of beta and gamma
activity (or 4 GBq/t alpha), low level (LLW) below that, and very low level
(VLLW) below 4 MBq/t; below the clearance limits of the Environmental
Permitting Regulations 2016 it is out of scope altogether. This example
irradiates a vessel steel for a DEMO-scale lifetime and finds how long it has
to cool before it crosses each of those lines.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the steel

The vessel sits behind the breeding blanket, which softens the spectrum: a
little of the 14 MeV peak survives above a large slowed-down population. A
coarse histogram of that shape is assumed here. For a real machine the spectrum
comes from a transport calculation of its geometry, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does: its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra) gives one per cell, and its group values can be
passed straight in as the `probabilities` below. See
[Spectra](../usage.md#spectra).

The steel is 316L(N)-IG, the ITER vessel grade, with its impurities at their
specified maxima. They are a few hundred parts per million at most, and they
decide the long-lived waste:

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

# Behind the breeding blanket the vessel sees a softened spectrum: a little
# of the 14 MeV peak survives above a large slowed-down population.
vessel_spectrum = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.5e7],
        probabilities=[0.20, 0.12, 0.15, 0.13, 0.20, 0.15, 0.05],
    )
)

# 316L(N)-IG, the ITER vacuum vessel steel, by mass with iron the balance. The
# impurities are at their specified maxima, since they decide the long-lived
# waste: Co makes Co60, Nb and Mo make Nb94 and Mo93, Ni makes Ni59 and Ni63,
# and N makes C14.
def vessel_steel(name: str) -> yani.Material:
    return yani.Material(
        composition={
            "Fe": 0.6485, "Cr": 0.175, "Ni": 0.1225, "Mo": 0.025, "Mn": 0.018,
            "Si": 0.005, "Cu": 0.003, "Ti": 0.001, "N": 0.0007, "C": 0.0003,
            "P": 0.00025, "Co": 0.0005, "Nb": 0.0001, "Ta": 0.0001,
            "S": 0.00005, "B": 0.00002,
        },
        fraction_type="mass",
        density=7.93,
        name=name,
    )
```

## A lifetime of irradiation, at three fluxes

How much flux reaches the vessel depends on how much blanket and shield sit in
front of it, so rather than one assumed value, three are solved together in
[one batch call](../usage.md#several-materials-at-once), each vessel with its
own schedule: six full-power years, then cooling from a day to a thousand
years.

```python
# The flux at the vessel depends on how much blanket and shield sit in front
# of it, so three levels are solved together, one vessel per flux. A DEMO-scale
# lifetime is six full-power years; cooling then runs from a day to 1000 years.
fluxes = [1e10, 1e11, 1e12]
vessels = [vessel_steel(f"{f:.0e}") for f in fluxes]
cooling = yani.cooldown_steps((1, "d"), (1000, "a"), 60)
schedules = [
    yani.PulseSchedule(
        steps=[yani.Pulse(rate=f, duration=(6, "a"), source=vessel_spectrum)] + cooling
    )
    for f in fluxes
]
results = yani.transmute(materials=vessels, schedules=schedules)

years = []
elapsed = 0.0
for step in cooling:
    elapsed += step.duration
    years.append(elapsed / (365.25 * 86400))
```

## When does it change category?

The UK categories are thresholds on activity per tonne, so they are a
comparison with [`activity(units="Bq/g")`](../usage.md#results). The LLW limit
is on beta and gamma activity; the alpha limit, 4 GBq/t, does not come into it
here, since steel makes no alpha emitters. Below VLLW,
[`clearance_index`](../usage.md#clearance-and-disposal-limits) against the
`UK_EPR16_out_of_scope` limits says whether the steel is radioactive waste at
all:

```python
def first(condition: list[bool]) -> str:
    """The first cooling time at which `condition` holds, or "never"."""
    i = next((i for i, c in enumerate(condition) if c), None)
    return "never" if i is None else f"{years[i]:.3g} years"

# The UK categories, per gram: 12 GBq/t is 12,000 Bq/g and 4 MBq/t is 4 Bq/g.
LLW, VLLW = 12e3, 4.0

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for flux, vessel in zip(fluxes, vessels):
    cooled = results.step_materials(material_id=vessel.id)[1:]
    activity = [m.activity(units="Bq/g") for m in cooled]
    index = [m.clearance_index("UK_EPR16_out_of_scope").index for m in cooled]
    print(
        f"{flux:.0e} n/cm2/s: {activity[0]:.3g} Bq/g at shutdown, "
        f"LLW after {first([a <= LLW for a in activity])}, "
        f"VLLW after {first([a <= VLLW for a in activity])}, "
        f"out of scope after {first([x < 1 for x in index])}"
    )
    ax.plot(years, activity, label=f"{flux:.0e} n/cm²/s")

ax.axhline(LLW, color="red", linestyle="--", label="LLW limit, 12 GBq/t")
ax.axhline(VLLW, color="orange", linestyle="--", label="VLLW limit, 4 MBq/t")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("activity [Bq/g]")
ax.legend(fontsize="small")
fig.savefig("vacuum_vessel_waste.png", dpi=150)
```

```text
1e+10 n/cm2/s: 2.95e+06 Bq/g at shutdown, LLW after 73.9 years, VLLW after never, out of scope after never
1e+11 n/cm2/s: 2.95e+07 Bq/g at shutdown, LLW after 521 years, VLLW after never, out of scope after never
1e+12 n/cm2/s: 2.94e+08 Bq/g at shutdown, LLW after never, VLLW after never, out of scope after never
```

![Beta and gamma activity of the vessel steel against time after shutdown, at three fluxes](../images/vacuum_vessel_waste.png)

Every vessel is ILW at shutdown, and none reaches VLLW or clearance within a
thousand years. At 1e10 n/cm²/s it becomes LLW after about 75 years, at 1e11
after about 500, and at 1e12 not at all. The activity scales with the flux, so
the three curves are the same shape shifted by a decade each.

## What keeps it there

The nuclides left once the short-lived products have gone, in the middle case:

```python
# What is left in the middle case once the short-lived products have gone.
middle = results.step_materials(material_id=vessels[1].id)[1:]
late = [m for y, m in zip(years, middle) if y >= 300]
series = yani.largest_contributors(late, units="Bq/g", count=6)
print({k: f"{v[-1]:.3g}" for k, v in series.items()})
```

```text
{'Ni63': '204', 'Ni59': '1.42e+03', 'C14': '305', 'Mo93': '118', 'Nb93_m1': '104', 'Nb91': '71', 'other': '14.4'}
```

Ni63 (half-life 100 years) is what the vessel waits on: its decay sets when
the steel falls through the LLW limit. Below it Ni59 (76,000 years) sets a
floor that does not decay on any timescale that matters, with C14 from the
nitrogen, Mo93 and its daughter Nb93m from the molybdenum, and Nb91. The floor
scales with fluence like everything else, and at 1e12 n/cm²/s Ni59 alone sits
above the LLW limit, which is why that vessel never gets there. Both nickel
products come from the steel's 12% nickel itself, not from an impurity, so a
cleaner specification would not move them: a lower fluence, from more
shielding in front of the vessel, would.

The boundary between ILW and high level waste is thermal, about 2 kW/m³, so it
is a comparison with `decay_heat(units="W/m3")` instead, which matters for a
component nearer the plasma.
