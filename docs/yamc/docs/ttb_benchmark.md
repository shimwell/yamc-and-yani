# Thick-target bremsstrahlung benchmark

yamc does not transport electrons. The bremsstrahlung of each electron or
positron comes from a thick-target bremsstrahlung (TTB) approximation, and the
photons leave along the electron's direction (see [Method](method.md)). This
page measures how wrong that is, against Geant4 transporting the electrons in
full.

## The comparison

A mono-energetic electron of 1, 5 or 14 MeV starts in an infinite slab of C, Fe,
W or Pb. The comparison counts the photons made above 10 keV and their energy,
spectrum and direction.

- **yamc**:
  [`crates/yamc/examples/ttb_thick_target.rs`](https://github.com/fusion-neutronics/yamc-and-yani/tree/main/crates/yamc/examples/ttb_thick_target.rs)
  calls the TTB sampler used in transport, with 400,000 electrons a case.
- **Geant4**:
  [`tools/ttb_benchmark/geant4_reference.py`](https://github.com/fusion-neutronics/yamc-and-yani/tree/main/tools/ttb_benchmark/geant4_reference.py)
  runs `G4EmStandardPhysics_option4` (Geant4 11.4.1 through geant4-pybind 0.1.3),
  with 50,000 electrons a case and a 1 µm production cut.
  - Its bremsstrahlung below 1 GeV is the Seltzer–Berger model on the same
    tables yamc's TTB integrates, with the 2BS angular generator.
  - Each photon is recorded where it is made and then killed.
  - Geant4 reports two counts: *primary* is the photons made by the incident
    electron; *all* adds the photons made by delta rays and other secondary
    electrons, which yamc does not follow.
  - The output is kept in
    [`tools/ttb_benchmark/geant4_option4.json`](https://github.com/fusion-neutronics/yamc-and-yani/tree/main/tools/ttb_benchmark/geant4_option4.json).

The two codes use the same cross sections, and their stopping powers agree to
within 0.7% (collision) and 0.4% (radiative) at every energy and element
tested. The differences below therefore come from the approximation, not from
the data.

## Yield and radiated energy

Differences are yamc against Geant4, in percent. The statistical uncertainty of
the Geant4 yield is about 2% for C at 1 MeV, 0.7% for C at 5 MeV and under
0.5% everywhere else.

| Target | T (MeV) | yamc photons/e | Geant4 primary | Geant4 all | yield vs primary | yield vs all | radiated vs primary | radiated vs all |
|---|---|---|---|---|---|---|---|---|
| C | 1 | 0.04236 | 0.04276 | 0.04416 | -0.9 | -4.1 | +4.4 | +3.0 |
| C | 5 | 0.3682 | 0.3713 | 0.3916 | -0.8 | -6.0 | -2.4 | -3.6 |
| C | 14 | 1.294 | 1.296 | 1.390 | -0.2 | -6.9 | -2.1 | -3.3 |
| Fe | 1 | 0.1978 | 0.1956 | 0.2054 | +1.1 | -3.7 | -0.3 | -2.0 |
| Fe | 5 | 1.381 | 1.379 | 1.493 | +0.1 | -7.5 | -2.6 | -4.3 |
| Fe | 14 | 4.075 | 4.052 | 4.468 | +0.6 | -8.8 | -5.3 | -6.7 |
| W | 1 | 0.6323 | 0.6329 | 0.6695 | -0.1 | -5.6 | -4.0 | -5.9 |
| W | 5 | 3.450 | 3.423 | 3.786 | +0.8 | -8.9 | -4.3 | -6.4 |
| W | 14 | 8.239 | 8.042 | 9.072 | +2.4 | -9.2 | -7.8 | -9.4 |
| Pb | 1 | 0.7083 | 0.7043 | 0.7493 | +0.6 | -5.5 | -2.8 | -4.8 |
| Pb | 5 | 3.703 | 3.674 | 4.073 | +0.8 | -9.1 | -5.4 | -7.5 |
| Pb | 14 | 8.645 | 8.414 | 9.525 | +2.7 | -9.2 | -8.2 | -9.9 |

## Spectrum

Each band is the number of photons with energy *k* in that band, compared with
Geant4's primary photons, in percent.

| Target | T (MeV) | k < T/10 | T/10 < k < T/2 | k > T/2 |
|---|---|---|---|---|
| C | 1 | -0.8 | -4.0 | (7 Geant4 photons) |
| C | 5 | -0.5 | -3.2 | -2.7 |
| C | 14 | -0.2 | +1.5 | -11.7 |
| Fe | 1 | +2.0 | -2.0 | +6.7 |
| Fe | 5 | +0.7 | -2.6 | -7.3 |
| Fe | 14 | +1.4 | -3.3 | -15.4 |
| W | 1 | +1.2 | -2.6 | -14.9 |
| W | 5 | +1.7 | -3.0 | -17.3 |
| W | 14 | +3.8 | -3.3 | -28.0 |
| Pb | 1 | +1.7 | -1.6 | -10.6 |
| Pb | 5 | +1.9 | -4.4 | -19.3 |
| Pb | 14 | +4.1 | -3.2 | -29.4 |

## Direction

TTB sends every photon along the electron's initial direction (cos θ = 1).
The table shows how far from that direction Geant4's photons go.

| Target | T (MeV) | mean cos θ | energy-weighted mean cos θ | photons within 18° | photons backward |
|---|---|---|---|---|---|
| C | 1 | 0.387 | 0.434 | 10% | 23% |
| C | 5 | 0.639 | 0.760 | 26% | 11% |
| C | 14 | 0.768 | 0.886 | 42% | 6% |
| Fe | 1 | 0.161 | 0.233 | 5% | 39% |
| Fe | 5 | 0.363 | 0.510 | 12% | 26% |
| Fe | 14 | 0.534 | 0.727 | 22% | 17% |
| W | 1 | 0.063 | 0.088 | 3% | 46% |
| W | 5 | 0.181 | 0.296 | 7% | 38% |
| W | 14 | 0.339 | 0.544 | 13% | 28% |
| Pb | 1 | 0.053 | 0.080 | 4% | 46% |
| Pb | 5 | 0.166 | 0.276 | 6% | 39% |
| Pb | 14 | 0.320 | 0.525 | 12% | 30% |

## What the error is

- **Photon count.** For the photons the incident electron makes, the TTB count
  is right to within 3% for every Z and T. The error grows with Z and T:
  within 1% for C and Fe, and up to +2.7% for Pb at 14 MeV.
- **Delta rays.** These cause most of the shortfall. Photons from secondary
  electrons are 3% (C, 1 MeV) to 12% (Pb, 14 MeV) of the total, and yamc has
  none of them. Counting them, yamc makes 4–9% too few photons and radiates
  2–10% too little energy. The shortfall grows with T, and with Z at a given T.
- **Hard photons.** Photons above T/2 are too few by 10–30% in W and Pb and
  by 7–15% in Fe at 5 and 14 MeV. The soft end of the spectrum is slightly
  high to compensate, which is why the count stays right while the radiated
  energy falls by up to 8% (Pb, 14 MeV).
    - The deficit follows the radiative share of the stopping power, small in C
      and largest in Pb at 14 MeV. This is the continuous-slowing-down
      assumption at work. TTB takes the average radiative energy loss off the
      electron at every step. A real electron loses that energy in rare, hard
      emissions, so it usually stays near its starting energy for longer and
      has more chances to emit a hard photon.
    - Better tables would not fix this: the stopping powers agree, and putting
      the missing pdf back in the last interval below *k* = T changed the hard
      band by under half a percentage point.
- **Direction.** This is by far the largest error. Taking all the energy as
  forward is roughly right only for light elements at high energy: for C at
  14 MeV the energy-weighted mean cos θ is 0.89. For W and Pb below 5 MeV the
  photons are close to isotropic (mean cos θ under 0.2), and over a third go
  backward. Where the bremsstrahlung is made and how much of it is made are
  right to within about 10%. In a tally that depends on where the photons go,
  such as dose behind a high-Z shield or albedo from it, the error is set by
  the forward direction.

## Rerun

1. Fetch the C, Fe, W and Pb photon data with `scripts/fetch_test_fixtures.py`.
2. Run the yamc side:

    ```bash
    cargo run --release -p yamc --example ttb_thick_target > yamc_ttb.json
    ```

3. Optionally, regenerate the reference. This needs `geant4-pybind` and the
   G4EMLOW and G4ENSDFSTATE data, and takes about 10 minutes:

    ```bash
    python tools/ttb_benchmark/geant4_reference.py --electrons 50000 > geant4.json
    ```

4. Compare the two:

    ```bash
    python tools/ttb_benchmark/compare.py yamc_ttb.json tools/ttb_benchmark/geant4_option4.json
    ```
