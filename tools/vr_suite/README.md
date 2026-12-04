# Weight-window benchmark suite

Concrete shields between a point source and a detector cell, with and without
ducts, for neutrons, photons and a coupled run: the cases issue #27 judges
where weight windows are checked on. `cases.py` builds them, `run.py` runs
them:

```bash
python run.py smoke                                   # every case, briefly, analog
python run.py generate g_offset                       # DeGVR windows, saved once
python run.py run g_offset analog --histories 250000000 --seeds 101 102 103 104
python run.py run g_offset ww --histories 100000 --seeds 2 3 4 5      # default checks
python run.py run g_offset "ww:checks=collision" --histories 100000 --seeds 2 3 4 5
```

Every arm of a case uses the same saved windows and seeds, so arms differ only
in how the windows are applied. Results go to `$VR_SUITE_OUT/results.jsonl`
(default `out/`), one line per run with the detector's mean, relative error,
transport time and figure of merit per transport second. `refs.sh` runs the
analog references.

On a shared machine, `interleave.py` compares the arms of a case fairly: it
builds every arm once, cycles the seeds over the arms so changes in load fall
on all of them alike, and scores each run per CPU second rather than per wall
second.

`t_tokamak` is model B of issue #26: a parametric tokamak plasma, a steel first
wall, 1 m of Li4SiO4 blanket and a 20 cm steel vessel following the plasma's
shape, an air hall, and a 3 m concrete bioshield, with a detector cube outside
the wall scoring neutron and photon dose (ICRP-116, AP) from a coupled run.
About eighteen decades of neutron attenuation lie between the plasma and the
detector, so no analog run scores there. `t_tokamak_d25` is the same at 25% of
every density, shallow enough for an analog reference (two runs of 3e6
histories score the photon dose to 20% to 40%). Every run records each tally's
first bin under `tallies`, so both doses are kept.

Two cases come from published speed-up claims, so ours can be set beside them:

- `n_iron` is the size of SINBAD's ISPRA-Fe mock-up: an iron block
  145 x 145 x 130 cm, with a 40 cm disc of U-235 fission neutrons against its
  face. Its tally is the flux above 1 MeV on the axis at 94 cm, what the
  benchmark's threshold detectors see, and the depth He et al. (PHYSOR 2020)
  report a 1049x speed-up over analog at. Below 1 MeV, neutrons stream through
  iron's 24 keV window and the total flux at 94 cm is easy.
- `n_labyrinth` is the Protvino concrete labyrinth (ICSBEP
  ALARM-CF-AIR-LAB-001, case 5A): three concrete walls making a three-leg
  labyrinth in a 1780 x 720 cm hall, with a road plate and a polyethylene plate
  in the middle leg, and a Cf-252 source. The walls are read off its published
  midplane cross-section, to about 10 cm; their height, the floor and roof,
  the source position and the exit detector are this model's own choices. It
  is a streaming test, not the validation benchmark.

Both also have a mesh tally, `global_flux`, and every run of them records the
global figure of merit of He et al., `fomg`: one over the CPU seconds times the
mean over the mesh's bins of the squared relative error, a bin without a score
counting as 100%.

Four cases widen the materials and targets:

- `n_water`: 14.1 MeV neutrons through 100 cm of water, where they thermalise.
- `g_tungsten`: 1.25 MeV photons through 10 cm of tungsten, high-Z, where
  photons attenuate fast.
- `c_steel_water`: a coupled run through 80 cm of alternating 10 cm layers of
  316 stainless steel and water, a fusion-like shield, with the neutron and
  photon flux behind it.
- `n_two_detectors`: the neutron offset duct with a second detector behind
  solid concrete, 50 cm from the duct's exit: windows for two targets at once,
  one easy and one hard. Runs record every detector's figure of merit under
  `fom_tallies`, so windows for several targets can be judged by the one they
  serve worst.
