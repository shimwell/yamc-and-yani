# Weight-window benchmarks

YAMC's automatic weight windows are tuned and checked on a suite of shielding
problems kept in the repository, in
[`tools/vr_suite`](https://github.com/fusion-neutronics/yamc-and-yani/tree/main/tools/vr_suite).
Every change to how windows are generated or applied is run on it against the
current defaults and against analog transport, and a change goes in only if
the suite says it helps. When the [weight windows](weight_windows.md) page
quotes a speed-up "over the benchmark suite", these are the cases.

The suite is only as good as the problems in it. If you have a geometry where
weight windows matter to you, [add it](#add-your-geometry).

## The cases

Most cases are one shield between a point source and a detector: a slab of
the shield material 120 cm wide, the source 20 cm in front of it and a 20 cm
detector cube 10 cm behind it, scoring the flux. Ducts are 5 cm in radius:
straight on the source axis, offset 25 cm from it (no line of sight), or a
dogleg (on axis for the first half, then offset). Neutron sources are
14.1 MeV, photon sources 1.25 MeV.

| Case | Particles | Shield | What it tests |
|---|---|---|---|
| `n_solid_v10`, `_v20`, `_v40` | neutrons | 150 cm concrete | deep penetration, at 10, 20 and 40 cm window voxels |
| `n_straight` | neutrons | 150 cm concrete, straight duct | streaming in line of sight |
| `n_offset` | neutrons | 150 cm concrete, offset duct | streaming the source cannot see |
| `n_dogleg` | neutrons | 150 cm concrete, dogleg duct | streaming round a bend |
| `g_solid` | photons | 90 cm concrete | photon deep penetration |
| `g_offset`, `g_dogleg` | photons | 90 cm concrete with a duct | photon streaming |
| `c_offset` | neutrons and photons | 150 cm concrete, offset duct | the prompt photons behind a duct, from neutrons |
| `n_water` | neutrons | 100 cm water | neutrons that thermalise |
| `g_tungsten` | photons | 10 cm tungsten | high-Z, where photons attenuate fast |
| `c_steel_water` | neutrons and photons | 80 cm of 10 cm steel and water layers | a fusion-like shield and its capture photons |
| `d_steel` | neutrons, then decay photons | 40 cm steel | shutdown dose (D1S) at 10^6 s, when Co58, Co60 and Mn54 all count |
| `d_steel_water` | neutrons, then decay photons | 40 cm of steel and water layers | shutdown dose a year after shutdown, when Co60 leads |
| `n_two_detectors` | neutrons | the offset duct, and a second detector behind solid concrete | windows for two targets, one easy and one hard |
| `n_iron` | neutrons | an iron block the size of SINBAD's ISPRA-Fe mock-up | the flux above 1 MeV at 94 cm, where He et al. (PHYSOR 2020) report a 1049x speed-up over analog |
| `n_labyrinth` | neutrons | the Protvino concrete labyrinth (ICSBEP ALARM-CF-AIR-LAB-001, case 5A) | streaming through three legs, and a global mesh tally |
| `t_tokamak` | neutrons and photons | a parametric tokamak: plasma, first wall, 1 m of blanket, vessel, hall and a 3 m concrete bioshield | dose outside the bioshield, about eighteen decades below the plasma |
| `t_tokamak_d25` | neutrons and photons | the same at 25% of every density | the same path, shallow enough for an analog reference |

The steel is ITER's 316L(N)-IG with its impurities at their limits, including
0.05 wt% cobalt, which makes the Co60 behind much of a fusion machine's
long-term shutdown dose. The suite's
[README](https://github.com/fusion-neutronics/yamc-and-yani/blob/main/tools/vr_suite/README.md)
describes each case in full, with which emitters give the shutdown doses.

## Running it

From `tools/vr_suite`:

```bash
python run.py smoke                                   # every case, briefly, analog
python run.py generate g_offset                       # windows on the case's mesh, saved once
python run.py run g_offset analog --histories 250000000 --seeds 101 102 103 104
python run.py run g_offset ww --histories 100000 --seeds 2 3 4 5
python run.py run g_offset "ww:checks=collision" --histories 100000 --seeds 2 3 4 5
python interleave.py g_offset --arms analog ww --seconds 15 --seeds 21 22 23 24
```

`run.py` writes one JSON line per run to `out/results.jsonl` (or
`$VR_SUITE_OUT`): the detector's mean, relative error, time and figure of
merit. `interleave.py` is the one to use on a shared machine: it builds every
arm once and cycles the seeds over the arms, so a change in load falls on all
of them alike, and scores each run per CPU second. `refs.sh` runs the analog
references.

## How arms are compared

- **Figure of merit per CPU second**, `1 / (R^2 T)` for the detector's
  relative error `R` after `T` CPU seconds, so runs on different numbers of
  threads, and on a loaded machine, compare. `n_iron` and `n_labyrinth` also
  record the global figure of merit of He et al. over their mesh tallies, a
  bin without a score counting as 100%.
- **Several generations.** Window generation is bounded in time, so two
  generations of the same windows differ, and in the hardest cases by more
  than most changes being judged. An arm is generated with at least two
  seeds and run with three or more seeds on each, and its figures of merit
  are pooled.
- **Heavy tails.** Behind the offset ducts a single history can carry most of
  a run's score. Runs record the variance of the variance; where it is high,
  a figure of merit says little, and those cases need many more runs to judge
  anything.

## Results

The default windows, `model.generate_weight_windows()` given only a seed and a
15 minute `max_runtime`, against analog transport, on the main branch of 5
December 2026 (with the window mesh fitted to the importance, see
[Weight windows](weight_windows.md)): figures of merit per CPU second from runs
of 20 s on 16 threads, three or six run seeds on each of two to four
generations. The ranges are over the generations.

| Case | Analog | Default windows | Speed-up |
|---|---|---|---|
| `g_solid` | 0.020 | 44 to 53 | 2200x to 2600x |
| `g_tungsten` | 0.13 | 94 to 111 | 720x to 840x |
| `n_water` | 0.60 | 246 to 256 | 410x to 430x |
| `c_steel_water` | 0.077 | 5.1 to 14 | 66x to 190x |
| `g_dogleg` | 0.41 | 21 to 29 | 51x to 70x |
| `n_dogleg` | 0.74 | 21 to 29 | 28x to 39x |
| `d_steel` | 0.025 | 0.69 to 0.86 | 27x to 34x |
| `g_offset` | 0.32 | 1.5 to 6.7 | 4.6x to 21x |
| `n_offset` | 0.61 | 1.4 to 4.4 | 2.3x to 7x |
| `n_straight` | 32 | 51 to 74 | 1.6x to 2.3x |
| `c_offset` | 0.12 | 0.002 to 0.37 | 0.02x to 3x |
| `n_labyrinth` | no score | 4.1 to 4.4 | |

Generation took most of the time allowed on the hardest cases and a few
minutes on the rest: about 2 minutes for the neutron ducts, 3 for the water
and the photon slab, 4 to 10 for the photon ducts and the coupled cases, 10
for the tungsten shield and the shutdown dose, and 11 to 15 for the labyrinth.
Some generations shared the machine, so these are upper bounds.

A straight duct is the case analog transport already does well: the particles
that matter fly straight down it. The offset ducts are still the weakest
cases. A few of their runs are dominated by single heavy histories, and the
windows' gain swings by three to five times between generations: on
`n_offset` a typical run gives 3 to 5, but one generation's runs include one
at 0.7 with a variance of the variance (VOV) of 0.55.

The coupled offset duct is the weak point:
- Most of its runs have a VOV of 0.2 to 0.9, the sign of heavy tails.
- In one generation's runs, one is dominated by a single history: its mean is
  eight times high, but its relative error (0.88) and VOV (1.0) flag it.
- A typical run gives about 0.3 to 0.5, below the mean-free-path cubes the
  window mesh used to be, which gave about 0.7.

In the labyrinth analog transport scored nothing in 16 CPU minutes. Both
generations of windows score, and they agree. Narrowing the spread between
generations is much of what the suite is now used for.

## Add your geometry

If you have a problem where variance reduction matters to you (a penetration
through a shield, a gap between blanket modules, a port plug, a bioshield
labyrinth, a shutdown dose behind a cryostat), it is welcome in the suite.
Once it is a case, every change to the automatic windows is judged on it, so
they get better at problems like yours, and a change that would make them
worse there does not go in.

[Open an issue](https://github.com/fusion-neutronics/yamc-and-yani/issues/new)
with:

- **The geometry**: a YAMC script, a STEP file (YAMC meshes CAD itself, see
  [CAD geometry](geometry.md#cad-geometry)), a tet mesh, or drawings with
  dimensions we can build it from. A simplified model that keeps the part
  that makes the problem hard (the duct, the gap, the depth) is often better
  than the full one: a case should run in minutes.
- **The materials** and their compositions, or names from the
  [PNNL compendium](pnnl_materials.md).
- **The source**: particle, energy spectrum, position and direction.
- **What you want to know**: the tally (a flux, a dose, a heating, a
  shutdown dose and its cooling time) and where.
- **Any reference you have**: a measurement, an analog run, or the speed-up
  another code or method (FW-CADIS, say) gave you.

Say also whether the model can be public: cases live in the repository, so
only geometry you are free to share can go in. A model that cannot be shared
can often be turned into a generic one with the same difficulty.
