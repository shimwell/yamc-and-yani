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
