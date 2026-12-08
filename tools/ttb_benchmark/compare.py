"""Set yamc's thick-target bremsstrahlung against the Geant4 reference.

Reads the JSON of ``crates/yamc/examples/ttb_thick_target.rs`` and of
``geant4_reference.py`` and prints a markdown report: per element and electron
energy, the photon yield and radiated energy above 10 keV, the spectrum by
band, and how far from the beam the reference photons go, which TTB puts along
it::

    python compare.py yamc.json geant4.json > report.md
"""

import json
import pathlib
import sys

import numpy as np

# Spectrum bands as fractions k/T of the electron's kinetic energy.
BANDS = [(0.0, 0.1), (0.1, 0.5), (0.5, 1.01)]


def pct(a, b):
    return f"{100.0 * (a / b - 1.0):+.1f}" if b > 0 else "n/a"


def band_ratio(edges, mine, ref, lo, hi):
    centres = np.sqrt(edges[:-1] * edges[1:])
    inside = (centres >= lo) & (centres < hi)
    r = np.asarray(ref)[inside].sum()
    return pct(np.asarray(mine)[inside].sum(), r) if r > 0 else "n/a"


def main():
    yamc = json.loads(pathlib.Path(sys.argv[1]).read_text())
    g4 = json.loads(pathlib.Path(sys.argv[2]).read_text())
    edges = np.asarray(yamc["edges_ev"])
    assert np.allclose(edges, g4["edges_ev"]), "the two runs must share their bins"
    cos_edges = np.asarray(g4["cos_edges"])
    ref = {(c["element"], c["energy_mev"]): c for c in g4["cases"]}

    print(
        f"Reference: Geant4 {g4['physics']}, {g4['cases'][0]['electrons']} electrons a case."
    )
    print("Photons above 10 keV. Differences are yamc against Geant4, in percent.\n")
    print("## Yield and radiated energy\n")
    print(
        "| Target | T (MeV) | yamc photons/e | Geant4 primary | Geant4 all | "
        "yield vs primary | yield vs all | radiated vs primary | radiated vs all |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for c in yamc["cases"]:
        r = ref[(c["element"], c["energy_mev"])]
        p, a = r["primary"], r["all"]
        print(
            f"| {c['element']} | {c['energy_mev']:g} | {c['yield']:.4g} | {p['yield']:.4g} | "
            f"{a['yield']:.4g} | {pct(c['yield'], p['yield'])} | {pct(c['yield'], a['yield'])} | "
            f"{pct(c['radiated_ev'], p['radiated_ev'])} | {pct(c['radiated_ev'], a['radiated_ev'])} |"
        )

    print("\n## Stopping power the tables are built with, against Geant4's\n")
    print("Unrestricted, in MeV cm2/g; differences in percent.\n")
    energies = yamc["stopping_mev"]
    print(
        "| Target | "
        + " | ".join(f"S_col {e:g} MeV" for e in energies)
        + " | "
        + " | ".join(f"S_rad {e:g} MeV" for e in energies)
        + " |"
    )
    print("|---|" + "---|" * (2 * len(energies)))
    stopping = {c["element"]: c["stopping"] for c in g4["cases"] if "stopping" in c}
    for element, mine in yamc["stopping"].items():
        theirs = stopping[element]
        cells = [pct(a, b) for a, b in zip(mine["collision"], theirs["collision"])]
        cells += [pct(a, b) for a, b in zip(mine["radiative"], theirs["radiative"])]
        print(f"| {element} | " + " | ".join(cells) + " |")

    print("\n## Spectrum by band, against Geant4 primary\n")
    labels = ["k < T/10", "T/10 < k < T/2", "k > T/2"]
    print("| Target | T (MeV) | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for c in yamc["cases"]:
        p = ref[(c["element"], c["energy_mev"])]["primary"]
        t = c["energy_mev"] * 1.0e6
        cells = [
            band_ratio(edges, c["spectrum"], p["spectrum"], lo * t, hi * t)
            for lo, hi in BANDS
        ]
        print(f"| {c['element']} | {c['energy_mev']:g} | " + " | ".join(cells) + " |")

    print("\n## Direction: Geant4's photons, which TTB sends along the beam\n")
    print(
        "| Target | T (MeV) | mean cos | energy-weighted mean cos | "
        "photons with cos > 0.95 (within 18 deg) | photons backward |"
    )
    print("|---|---|---|---|---|---|")
    forward = cos_edges[:-1] >= 0.95 - 1e-12
    backward = cos_edges[1:] <= 0.0
    for c in yamc["cases"]:
        a = ref[(c["element"], c["energy_mev"])]["all"]
        h = np.asarray(a["cos_hist"])
        n = h.sum()
        print(
            f"| {c['element']} | {c['energy_mev']:g} | {a['mean_cos']:.3f} | "
            f"{a['mean_cos_energy']:.3f} | {100 * h[forward].sum() / n:.0f}% | "
            f"{100 * h[backward].sum() / n:.0f}% |"
        )


if __name__ == "__main__":
    main()
