# Which structural alloy activates least?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Reduced-activation alloys were developed for fusion by leaving out the
elements that make long-lived nuclides: nickel, molybdenum, niobium and cobalt
from steel, replaced by tungsten, vanadium and tantalum. This example puts
three candidates for a first wall side by side under the same irradiation: a
conventional austenitic stainless steel, the reduced-activation ferritic
martensitic steel Eurofer97, and the vanadium alloy V-4Cr-4Ti. It compares
their decay heat, how long until each can be recycled by remote handling or by
hand, and their waste category.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the alloys

The first-wall spectrum is the one assumed in
[the contact dose example](first_wall_contact_dose.md). For a real machine it
comes from a transport calculation, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
Each alloy is given by mass with its impurities at their specified maxima,
since they decide the long-lived activity.

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

first_wall = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.02, 0.05, 0.08, 0.08, 0.15, 0.20, 0.10, 0.32],
    )
)

stainless = yani.Material(
    composition={
        "Fe": 0.6485, "Cr": 0.175, "Ni": 0.1225, "Mo": 0.025, "Mn": 0.018,
        "Si": 0.005, "Cu": 0.003, "Ti": 0.001, "N": 0.0007, "C": 0.0003,
        "P": 0.00025, "Co": 0.0005, "Nb": 0.0001, "Ta": 0.0001,
        "S": 0.00005, "B": 0.00002,
    },
    fraction_type="mass", density=7.93, name="316L(N)-IG",
)
eurofer = yani.Material(
    composition={
        "Fe": 0.8882, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002,
        "Ta": 0.0012, "C": 0.0011, "N": 0.0003, "Si": 0.0005, "Ni": 0.00005,
        "Mo": 0.00005, "Cu": 0.00005, "Co": 0.00005, "Nb": 0.00001,
    },
    fraction_type="mass", density=7.75, name="Eurofer97",
)
vanadium = yani.Material(
    composition={
        "V": 0.9183, "Cr": 0.04, "Ti": 0.04, "Si": 0.0004, "O": 0.0003,
        "N": 0.0001, "C": 0.0001, "Al": 0.0001, "Fe": 0.0001, "Mo": 0.00001,
        "Nb": 0.000001,
    },
    fraction_type="mass", density=6.05, name="V-4Cr-4Ti",
)
alloys = [stainless, eurofer, vanadium]
```

## Irradiate all three at once

Five full-power years at 5e14 n/cm²/s, then cooling to 1000 years. The three
share one schedule, so [one call](../usage.md#several-materials-at-once)
solves them together:

```python
cooling = yani.cooldown_steps((1, "d"), (1000, "a"), 60)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(5, "a"), source=first_wall)] + cooling
)
results = yani.transmute(materials=alloys, schedules=schedule)

# times starts at 0, before the first step, so the cooling steps end at times[2:].
times = results.times
years = [(t - times[1]) / (365.25 * 86400) for t in times[2:]]

def cooled(alloy: yani.Material) -> list[yani.Material]:
    """The alloy at the end of each cooling step (step_materials holds the end
    of each step, the irradiation first)."""
    return results.step_materials(material_id=alloy.id)[1:]
```

## Compare them

The limits are the ones used in fusion waste studies: 10 mSv/h for recycling
by remote handling, 10 µSv/h for hands-on recycling, and the UK's 12 GBq/t
(12,000 Bq/g) of beta and gamma activity for low-level waste:

```python
def first(below: list[bool]) -> str:
    """The first cooling time at which `below` holds, or "never"."""
    return next((f"after {years[i]:.3g} years" for i, b in enumerate(below) if b), "never")

dose = {}
for alloy in alloys:
    steps = cooled(alloy)
    dose[alloy.name] = [m.contact_dose(dose_quantity="effective", units="Sv/h") for m in steps]
    activity = [m.activity(units="Bq/g") for m in steps]
    print(f"{alloy.name}: {steps[0].decay_heat(units='W/kg'):.3g} W/kg after a day, "
          f"remote recycling {first([d < 1e-2 for d in dose[alloy.name]])}, "
          f"hands-on {first([d < 1e-5 for d in dose[alloy.name]])}, "
          f"LLW {first([a < 12e3 for a in activity])}")
```

```text
316L(N)-IG: 21.1 W/kg after a day, remote recycling never, hands-on never, LLW never
Eurofer97: 11.8 W/kg after a day, remote recycling after 73.9 years, hands-on never, LLW never
V-4Cr-4Ti: 13.4 W/kg after a day, remote recycling after 6.78 years, hands-on never, LLW never
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for name, values in dose.items():
    ax.plot(years, values, label=name)
ax.axhline(1e-2, color="grey", linestyle="--")
ax.text(years[0], 1.4e-2, "remote recycling", color="grey")
ax.axhline(1e-5, color="grey", linestyle=":")
ax.text(years[0], 1.4e-5, "hands-on", color="grey")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("contact dose rate [Sv/h]")
ax.legend()
fig.savefig("low_activation_materials.png", dpi=150)
```

![Contact dose of three first-wall alloys against time after shutdown](../images/low_activation_materials.png)

The decay heat a day after shutdown differs by less than a factor of two, but
the dose a decade later differs by more than a million. For the first ten
years each alloy's dose is Co60 and Mn54: the stainless steel reads 900 Sv/h
from its 0.05% cobalt, Eurofer 13 Sv/h, and the vanadium alloy, with almost no
iron or cobalt, 0.6 mSv/h. So V-4Cr-4Ti can be recycled by remote handling
after seven years, Eurofer after 74, once its Co60 has gone, and the stainless
steel not within 1000 years.

What is left after a century is set by impurities in every alloy: Nb94, from
niobium and from molybdenum by Mo94(n,p), with Nb91 beside it. Its 20,000-year
half-life holds the stainless steel at 15 mSv/h, just above the remote
recycling limit, and Eurofer at 0.26 mSv/h. The vanadium alloy reaches
0.05 mSv/h, Nb94 and Al26 from its aluminium. None of the three reaches hands-on
recycling at these specified maxima; the vanadium alloy is closest, within a
factor of five.
[`largest_contributors`](../usage.md#results) gives the activity breakdown that
decides the waste category, for one step:

```python
for alloy in alloys:
    at_100 = next(m for m, y in zip(cooled(alloy), years) if y >= 100)
    top = yani.largest_contributors([at_100], units="Bq/g", count=3)
    print(alloy.name, {name: f"{values[0]:.2g}" for name, values in top.items()})
```

```text
316L(N)-IG {'Ni63': '7.5e+07', 'Nb91': '1.6e+07', 'Mo93': '2.1e+06', 'other': '4.2e+06'}
Eurofer97 {'C14': '2.3e+05', 'Ni63': '1.2e+05', 'Mn53': '4.3e+04', 'other': '9.2e+04'}
V-4Cr-4Ti {'C14': '7.8e+04', 'H3': '2.1e+04', 'Nb91': '6.3e+03', 'other': '3e+03'}
```

None of the three is low-level waste within 1000 years, and the reason is
not the alloying elements. In Eurofer and the vanadium alloy the largest
activity after a century is C14, made by N14(n,p) on the nitrogen: 0.03% in
the steel and 0.01% in the vanadium are enough to keep each above
12,000 Bq/g, the steel further still because of Mn53 from its iron, which no
specification can remove. In the stainless steel it is Ni63 from its 12%
nickel. Nitrogen is the impurity a low-level waste target puts the tightest
limit on, as the [impurity limits example](impurity_limits.md) shows for the
dose.
