# Shutdown Dose Rate

After irradiation, activated materials keep emitting decay gammas. The dose rate once the neutron source is switched off is the shutdown dose rate. YAMC computes it from a single transport run. This puts it among the single-transport methods, which also include UKAEA's D1S (Direct-1-Step) and N1S (Novel-1-Step), as opposed to R2S (Rigorous-2-Step), which runs a separate activation step. Decay photons are coupled directly into the neutron transport run, replacing the prompt photons. YAMC's method derives from D1S but computes time correction factors (TCFs) automatically for every decay path that reaches a photon emitter and applies them in post-processing, so the irradiation and cooling schedule can change without re-running transport. R2S is available too, through ``yamc.simulate_shutdown_dose(method="r2s")``: see [Rigorous two-step (R2S)](#rigorous-two-step-r2s).

### Overview

1. Bin a photon tally by decay-photon emitter (``parent_nuclides=`` the model's ``radionuclides()``)
2. Run transport with ``use_decay_photons=True``
3. Describe the irradiation/cooling timeline as a ``PulseSchedule``
4. Call ``schedule.time_correct_tally(...)`` to get the dose rate(s)

### Workflow

<!-- doctest: skip -->
```python
import yamc

# A D1S run transports neutrons and photons, so it needs both cross-section settings.
yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

_chain = "transmutation-endf-b8.1-sfr.arrow"
yamc.transmutation_decay_data = _chain
yamc.transmutation_reactions = _chain
yamc.transmutation_fission_yields = _chain

# 1. Bin a photon tally by decay-photon emitter.
#    parent_nuclides=... makes the tally score one bin per emitter, so each
#    emitter's decay photons can be scaled independently in post-processing.
#    The emitters come from the model's materials, so no schedule is needed
#    yet. Any spatial filter works: a mesh here, but
#    cells and materials work too.
mesh = yamc.RegularRectangularMesh.from_domain(geometry, shape=1_000_000)
radionuclides = yamc.Model(geometry=geometry, source=source).radionuclides()
dose_tally = yamc.Tally(
    scores=["flux"],
    particle="photon",
    parent_nuclides=radionuclides,
    mesh=mesh,
)

# 2. Run transport with decay photons
model = yamc.Model(
    geometry=geometry,
    tallies=[dose_tally],
    source=source,
    transport_secondary_photons=True,
    use_decay_photons=True,
)
results = model.simulate_transport(total_particles=1000000)

# 3. Describe the irradiation/cooling timeline. Each Pulse carries its own
#    source + rate (n/s) + (value, unit) duration; a Cooldown has no source.
schedule = yamc.PulseSchedule([
    yamc.Pulse(source=source, rate=1e14, duration=(1, "a")),   # 1 year irradiation
    yamc.Cooldown(duration=(30, "d")),                          # 30 days cooling
])

# 4. Time-correct the tally into dose rate(s). steps defaults to all schedule
#    steps; an int selects one (negative counts from the end). There is no
#    pre-irradiation baseline row to slice off.
dose = schedule.time_correct_tally(results[dose_tally], steps=-1)  # end of cooling
print(dose.units)      # ['cm/s']: the tally's unit per source particle, times the pulses' rate
print(dose.mean)       # one value per mesh cell
print(dose.std_dev)    # matching uncertainty
print(dose.by_nuclide) # per-emitter breakdown
```

### Units

A ``DoseResult`` is per bin, in ``dose.units``: the tally's unit per source
particle times the pulses' rate in particles per second. A photon flux tally
gives ``"cm/s"`` (a track length), and one with dose coefficients gives
``"pSv·cm²·cm/s"``. ``to()`` converts, dividing each bin by its volume for a
per-volume unit, and converts every array (``mean``, ``std_dev``,
``by_nuclide`` and the nuclear-data uncertainties):

<!-- doctest: skip -->
```python
dose_tally = yamc.Tally(
    scores=["flux"],
    particle="photon",
    parent_nuclides=radionuclides,
    mesh=mesh,
    dose_coefficients=("photon", "AP"),
)
# ... transport as above ...
dose = schedule.time_correct_tally(results[dose_tally], steps=-1)
dose.to("uSv/h").mean     # dose rate per mesh cell, in microsieverts per hour
dose.to("mSv/h").mean
flux = schedule.time_correct_tally(results[flux_tally], steps=-1)  # a plain photon flux tally
flux.to("1/(cm2 s)").mean  # photon flux per mesh cell
```

A per-volume unit needs the bin volumes: a mesh tally's, or, with
``time_correct_tally``, a cell tally's whose cells were given a ``volume``. Pass the tally result as it
comes: the schedule's pulse rates are the source strength, so a result already
given one with ``with_source_strength`` is refused rather than scaled twice.
``yamc.simulate_shutdown_dose`` returns the same ``DoseResult``, so
``dose["dose"].to("uSv/h")`` works there too.

``radionuclides()`` names an emitter a reaction makes directly as itself
(``"Co60"``), and one made through a decaying parent by its decay path
(``"Cs137>Ba137m"``), since the parent's half-life sets when its photons
arrive. An emitter made both ways is two bins, each with its own time
correction, and ``dose.by_nuclide`` is keyed the same way.

For a single ``int`` ``steps`` the ``DoseResult`` arrays are 1-D; for the
default (all steps) or a list of steps they are 2-D (one row per step), and
``dose.times`` gives the elapsed time at the end of each selected step. The
flat bin layout per row is score then mesh (the general order is in
[Spatial binning](tallies.md#spatial-binning)), so reshape with
``np.array(dose.mean).reshape(mesh.shape)``.

### Nuclear-data uncertainty on the dose

``dose.std_dev`` is the transport's statistical error alone. Pass
``data_uncertainty`` and the time correction's nuclear-data uncertainty comes
back beside it:

<!-- doctest: skip -->
```python
dose = schedule.time_correct_tally(
    results[dose_tally],
    steps=-1,
    data_uncertainty=yamc.DataUncertainty(),
)
dose.data_std_dev            # from the nuclear data, same shape as dose.mean
dose.total_std_dev           # std_dev and data_std_dev in quadrature
dose.data_uncertainty_info   # what was sampled, what states no sigma, the
                             # replica count, the convergence target and
                             # whether every factor's sigma met it
```

Two sources act here. ``"half_life"`` acts through the time correction: a
time-correction factor is an activity over the schedule, and the tally's photon
yield is per decay, so the half-lives enter there and nowhere else. Each
replica draws every half-life feeding an emitter once and uses it for every
campaign. ``"decay_photon_lines"`` acts through each photon spectrum's
normalisation (FD for lines, FC for a continuum), which scales an emitter's whole
spectrum and so its tally, and is applied after the fact. The draws are those a
transmutation with the same seed makes. ``dose.data_std_dev_correlated`` and
``dose.total_std_dev_correlated`` give the upper end of the range left by the
unstated correlation between an emitter's gamma and x-ray normalisations. The
line intensities and energies change the spectrum's shape, which would need
line-resolved tallies, and are held; ENDF/B-VIII.1 folds the normalisation's
sigma into the line intensities, so under it almost nothing is drawn. Decay
branching ratios also shape the dose, through the share of a parent's decays
that feeds an emitter (which the photon yield carries, so a time correction is
the time dependence alone), but are held at nominal here, and
``data_uncertainty_info`` lists everything held under ``not_perturbed``. The two sigmas are
independent (one comes from transport sampling, the other from the evaluated
half-lives), so they add in quadrature. Without ``data_uncertainty``
the three attributes are ``None``.

### Mixed-spectrum (DD + DT) campaigns

A schedule can mix sources, for example a DT pulse, cooling, then a DD pulse. Each
distinct spectrum activates the materials differently, so run transport once
per source and pass ``time_correct_tally`` a dict mapping each source in
``schedule.sources`` to its run's tally result; the per-source corrections are
summed exactly.

<!-- doctest: skip -->
```python
dt = yamc.NeutronSource(energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants="DT"))
dd = yamc.NeutronSource(energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants="DD"))

schedule = yamc.PulseSchedule([
    yamc.Pulse(source=dt, rate=1e18, duration=(1, "a")),
    yamc.Cooldown(duration=(1, "d")),
    yamc.Pulse(source=dd, rate=5e17, duration=(30, "d")),
    yamc.Cooldown(duration=(7, "d")),
])

# One transport run per source, the same model otherwise.
model_dt = yamc.Model(geometry=geometry, tallies=[dose_tally], source=dt,
                      transport_secondary_photons=True, use_decay_photons=True)
model_dd = yamc.Model(geometry=geometry, tallies=[dose_tally], source=dd,
                      transport_secondary_photons=True, use_decay_photons=True)
results_dt = model_dt.simulate_transport(total_particles=1_000_000)
results_dd = model_dd.simulate_transport(total_particles=1_000_000)
dose = schedule.time_correct_tally({dt: results_dt[dose_tally],
                                    dd: results_dd[dose_tally]})
```

### A machine that changes between steps

The workflow above activates and transports in one geometry. A real machine
changes: it is irradiated with DD neutrons and then with DT, components are
added between campaigns, and during shutdown, maintenance and decommissioning
they are moved or taken out. ``yamc.simulate_shutdown_dose`` takes the machine
as one ``Model`` whose movable components are [bodies](geometry.md#bodies), and
a schedule whose steps say where each body is. It does the transport itself,
in one run.

- ``layout=`` on a ``Pulse`` or a ``Cooldown`` places the bodies during that
  step: ``{body or name: placement}``, where a placement is ``None`` (taken
  out), a translation ``(dx, dy, dz)`` in cm, or a 4x4 rigid transformation
  matrix. A move is relative to where the body was built (its ``translation``
  and ``rotation``), not to where the previous step had it. A body the layout
  does not name is where it was built.
- A step without a ``layout`` keeps the previous step's. The first step's is
  the machine as built, and ``layout={}`` puts every body back there.
- A pulse irradiates with its own ``source``, or with the model's when it
  gives none.
- A body taken out emits nothing while it is out, but its activation keeps
  decaying and counts again when it comes back. A body that is out during a
  pulse is not activated by it.
- A moved body takes its activation with it: its decay photons are born where
  it now is, their directions turned with it.
- Every layout is checked as the geometry is when it is built: a body stays
  inside its host (unless ``allow_clipping``) and does not overlap the other
  bodies of its host.
- Every step is observed at its end.

<!-- doctest: skip -->
```python
plug = yamc.Body(name="port plug", cells=plug_cells, translation=(0, 0, 150))
port = yamc.Cell(region=port_region, name="port", bodies=[plug])
reactor = yamc.Model(geometry=yamc.Geometry([*reactor_cells, port]), source=dt_source)

schedule = yamc.PulseSchedule([
    # DD campaign before the plug is installed.
    yamc.Pulse(source=dd_source, rate=1e16, duration=(30, "d"), layout={"port plug": None}),
    # DT campaign with the plug in: the model's source, the plug where it was built.
    yamc.Pulse(rate=1e17, duration=(30, "d"), layout={}),
    yamc.Cooldown(duration=(1, "d")),                                    # still in
    yamc.Cooldown(duration=(7, "d"), layout={"port plug": (150, 0, 0)}),  # pulled 150 cm out
    yamc.Cooldown(duration=(30, "d"), layout={"port plug": None}),       # taken away
])

# A photon tally, without parent_nuclides: the dose is split by radionuclide
# anyway. Each tally needs a name; results are keyed by it.
worker = yamc.Tally(scores=["flux"], name="worker", mesh=mesh, particle="photon")
dose = yamc.simulate_shutdown_dose(reactor, schedule, tallies=[worker],
                                   total_particles=1_000_000)
dose["worker"].mean        # one row per schedule step
dose["worker"].std_dev     # the whole calculation's standard error
dose["worker"].by_nuclide
dose["worker"].times
```

A history transports one source neutron per *irradiation*, a distinct pair of
layout and source among the pulses (two above), each in its layout with decay
photons on. A decay photon is not transported where it is born. For each
layout the schedule is observed in (three above: plug out, plug in, and pulled out),
its emitter is carried to where it is in that layout (moved with its body, or
nowhere while the body is out) and a copy of the photon is transported from
there. Each copy's scores are kept apart by irradiation, layout and
radionuclide until the history ends, when they are combined into the history's
dose at the end of every step, with the time correction factors of each
irradiation's own pulses. So a schedule costs one neutron per irradiation and
one photon per decay photon and observed layout, however many steps it has.
Nothing is held between irradiation and observation, so memory does not grow
with the run; a tally's statistics are one row per step, and its breakdown by
radionuclide is kept once, not per thread.

``std_dev`` is the standard error of the whole calculation. It is the spread of
the per-history doses, so it covers the neutron transport as well as the photon
transport, and the correlation one history carries between radionuclides,
irradiations and layouts. For a machine that never changes, the estimate is
that of the single-model run above: the same expectation and the same standard
error. The copies of a decay photon in different layouts draw the same random
numbers, so a difference between layouts (the dose with the plug in, against
pulled out) is estimated with less noise than two separate runs give. As with
the single-model run, only the decay photons score, not the photons they make
(fluorescence, bremsstrahlung, annihilation), and neither the neutrons nor
their prompt photons do. There is nothing to tune. Runs on the CPU, on one
process.

A mesh geometry (``yamc.MeshGeometry`` as the model's geometry) has no bodies,
so it takes no layouts; a CAD body (``Body(mesh=...)``) in a CSG host moves
like any other. ``schedule.time_correct_tally`` refuses a schedule with
layouts, since a single-model run cannot follow them.

### Rigorous two-step (R2S)

``yamc.simulate_shutdown_dose(model, schedule, tallies=..., method="r2s")``
computes the dose with the rigorous two-step method
([Chen and Fischer 2002](method.md#references)) instead of the one-step method
above. It takes the same model and schedule (see
[A machine that changes between steps](#a-machine-that-changes-between-steps)),
and does the transport itself:

1. One neutron transport, in the layout the pulses irradiate in, tallies the
   neutron spectrum of every material-filled cell.
2. Each cell's inventory is solved through the whole schedule with its own
   spectrum, so activation products that are themselves activated, and burnup,
   are included.
3. At the end of each step every cell emits its decay photons uniformly over its
   volume, in that step's layout, and one photon transport per step scores the
   tallies. ``by_nuclide`` breaks the dose down by emitting radionuclide.

A cell of a moved body emits where the body now is, and one of a body taken out
emits nothing while it is out. R2S transports the neutrons once, so every pulse
must irradiate in the same layout with the same source; ``method="d1s"`` takes
a schedule that irradiates in several. A cell's volume is estimated by sampling
unless ``Cell(volume=...)`` gives it.

A whole cell emitting uniformly is the method's weak point in a thick component,
where the activation falls with depth. Pass a ``RegularRectangularMesh`` over the
activated components as ``mesh`` and the source follows the flux instead
(cell-under-mesh R2S): every part of a material-filled cell under a voxel is a
region of its own, solved with reaction rates scored from the flights inside it
at the energies they flew at, exactly as a cell's are, and emitting uniformly
over that part. Cells do not have to be split. Below, a 40 cm iron bar is irradiated by 14 MeV neutrons from one end,
and the photon flux is scored in a box beside each end:

<!-- doctest: skip -->
```python
iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
world = yamc.Sphere(radius=400.0, boundary="vacuum")
bar = (yamc.Plane("x", 0.0).above & yamc.Plane("x", 40.0).below
       & yamc.Cylinder("x", radius=2.0).below)
irradiation = yamc.Model(
    geometry=yamc.Geometry([
        yamc.Cell(region=bar, material=iron),
        yamc.Cell(region=~bar & world.below),
    ]),
    source=yamc.NeutronSource(position=(-0.5, 0, 0)),
)
schedule = yamc.PulseSchedule([
    yamc.Pulse(rate=1e12, duration=(1, "h")),
    yamc.Cooldown(duration=(1, "h")),
])

def box(x):
    return yamc.RegularRectangularMesh(lower_left=[x - 5, -5, 5],
                                       upper_right=[x + 5, 5, 15], shape=[1, 1, 1])

tallies = [yamc.Tally(scores=["flux"], name="near", mesh=box(0), particle="photon"),
           yamc.Tally(scores=["flux"], name="far", mesh=box(40), particle="photon")]

cells = yamc.simulate_shutdown_dose(irradiation, schedule, tallies=tallies,
                                    total_particles=4000, method="r2s")
voxels = yamc.simulate_shutdown_dose(
    irradiation, schedule, tallies=tallies, total_particles=4000, method="r2s",
    mesh=yamc.RegularRectangularMesh(lower_left=[0, -2, -2],
                                     upper_right=[40, 2, 2], shape=[8, 1, 1]),
)
for name, dose in (("cells", cells), ("mesh", voxels)):
    near, far = dose["near"].mean[1][0], dose["far"].mean[1][0]
    print(f"{name}: near / far = {near / far:.2f}")
# cells: near / far = 0.79
# mesh: near / far = 41.60
```

With whole cells the bar emits evenly along its length, so the two ends read
about the same. With eight 5 cm voxels along it, the source sits where the
neutrons activated the iron, and the end facing the neutron source reads forty
times the other. Fe56(n,p)Mn56 dominates both.

The parts' volumes are estimated by sampling each voxel, so a part smaller than
about 0.2% of its voxel can be missed. Voxels no neutron reaches are not
activated. The mesh is laid over the machine in the layout the pulses
irradiate in, and a voxel part of a body's cell moves with its body. ``mesh``
is for R2S only and is refused with ``method="d1s"``.

With R2S, ``std_dev`` is the photon transport's statistical error given the
solved inventories, and does not include the neutron transport's.
``total_particles`` sets the neutron histories and each step's photon
histories, so R2S runs one neutron transport and one photon transport per step.

``max_runtime`` (seconds, or a ``(value, unit)`` tuple) is a wall-time budget
for the whole calculation, with either method, in place of or beside
``total_particles``. With D1S it is the budget of the one run. With R2S each
transport stops on its share of the time left, and a photon run that stops
early scores the histories it reached.

### Reference

- ``model.radionuclides()``: the decay-photon emitters reachable from a Model's materials, each named as itself or, where made through a decaying parent, by its decay path (``"Cs137>Ba137m"``); pass to ``Tally(parent_nuclides=...)``.
- ``yamc.Pulse(rate, duration, source=None, flux_std_dev=None, flux_covariance=None, layout=None)``: an irradiation campaign. ``duration`` is seconds or a ``(value, unit)`` tuple (units: s and its prefixes such as ms, min, h, d, and a for a year, the annum; the same time units tally results take). ``source`` is the NeutronSource for transport and SDR. ``Model.simulate_transmutation`` may omit it and transports the model's source; ``Material.transmute`` needs one whose energy is a ``Histogram``, and there ``rate`` is the total flux in n/cm^2/s, and ``flux_std_dev`` or ``flux_covariance`` its uncertainty (see [Materials](materials.md)).
  ``layout`` places the model's bodies during the pulse, for ``simulate_shutdown_dose``: ``{body or name: None, (dx, dy, dz) or a 4x4 matrix}``, relative to where each body was built; ``None`` keeps the previous step's. ``.layout`` returns it as ``{name: None or 4x4 matrix}``.
- ``yamc.Cooldown(duration, layout=None)``: a cooling step (no source); ``layout`` as for ``Pulse``.
- ``yamc.simulate_shutdown_dose(model, schedule, tallies, total_particles=None, seed=1, threads=None, method="d1s", mesh=None, max_runtime=None)``: the dose of ``model`` over a schedule whose steps may move or take out its bodies; returns ``{tally name: DoseResult}`` with one row per step. ``method="d1s"`` (the default) is the one-step method of [A machine that changes between steps](#a-machine-that-changes-between-steps); ``method="r2s"``, with ``mesh`` optional, is [Rigorous two-step (R2S)](#rigorous-two-step-r2s).
- ``yamc.PulseSchedule([steps...])``: the timeline; ``.sources`` lists its distinct sources, ``len(schedule)`` its step count.
- ``schedule.time_correct_tally(results, steps=None, data_uncertainty=None)``: returns a ``DoseResult`` with ``.mean`` / ``.std_dev`` / ``.by_nuclide`` / ``.times``, and ``.data_std_dev`` / ``.total_std_dev`` / ``.data_uncertainty_info`` when ``data_uncertainty`` is given.

Parent-nuclide binning is set by the ``parent_nuclides=`` argument on
``Tally`` (step 1). No separate setup call is needed.
