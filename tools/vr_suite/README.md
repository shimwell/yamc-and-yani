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
