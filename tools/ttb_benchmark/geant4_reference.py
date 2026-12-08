"""Bremsstrahlung made by a slowing-down electron, from Geant4.

The reference for ``crates/yamc/examples/ttb_thick_target.rs``. A mono-energetic
electron starts along +z inside an infinite (10 m) NIST target and is tracked
to rest with ``G4EmStandardPhysics_option4``, whose bremsstrahlung below 1 GeV is
the Seltzer-Berger model on the same tables yamc's TTB integrates, with the 2BS
angular generator. Every bremsstrahlung photon is recorded at birth (energy,
cosine to the beam, whether the primary or a secondary electron made it) and
killed, so nothing a photon does feeds back. The difference to yamc is then the
thick-target approximation itself, not the data:

- yield and spectrum: the continuous-slowing-down fold of the scaled
  differential cross section against the stopping power, against the
  electron's real energy-loss history (``primary``), and without the photons of
  delta rays and other secondary electrons yamc does not follow (``all``);
- direction: TTB photons leave along the electron's initial direction; here
  they leave along the electron's direction at emission, after it has scattered.

Needs ``pip install geant4-pybind numpy`` and the G4EMLOW and G4ENSDFSTATE data
(``G4LEDATA`` and ``G4ENSDFSTATEDATA``). Writes JSON to stdout::

    python geant4_reference.py --electrons 20000 > geant4.json
"""

import argparse
import json
import math
import subprocess
import sys

import numpy as np
from geant4_pybind import (
    G4Box,
    G4ClassificationOfNewTrack,
    G4EmCalculator,
    G4EmStandardPhysics_option4,
    G4LogicalVolume,
    G4NistManager,
    G4ParticleGun,
    G4ParticleTable,
    G4PVPlacement,
    G4RunManagerFactory,
    G4RunManagerType,
    G4ThreeVector,
    G4UImanager,
    G4UserStackingAction,
    G4VModularPhysicsList,
    G4VUserActionInitialization,
    G4VUserDetectorConstruction,
    G4VUserPrimaryGeneratorAction,
    MeV,
    TeV,
    cm3,
    eV,
    g,
    m,
    mm,
)

K_MIN_EV = 1.0e4
BINS = 40
EDGES = np.exp(np.linspace(math.log(K_MIN_EV), math.log(2.0e7), BINS + 1))
COS_EDGES = np.linspace(-1.0, 1.0, 41)
TARGETS = {"C": "G4_GRAPHITE", "Fe": "G4_Fe", "W": "G4_W", "Pb": "G4_Pb"}
ENERGIES_MEV = [1.0, 5.0, 14.0]
STOPPING_MEV = [0.1, 0.3, 1.0, 3.0, 5.0, 14.0]


class Target(G4VUserDetectorConstruction):
    def __init__(self, material):
        super().__init__()
        self.material = material

    def Construct(self):
        mat = G4NistManager.Instance().FindOrBuildMaterial(self.material)
        box = G4Box("world", 5 * m, 5 * m, 5 * m)
        self.logical = G4LogicalVolume(box, mat, "world")
        return G4PVPlacement(
            None, G4ThreeVector(), self.logical, "world", None, False, 0
        )


class Physics(G4VModularPhysicsList):
    def __init__(self):
        super().__init__()
        self.RegisterPhysics(G4EmStandardPhysics_option4())


class Photons:
    """The photons recorded for the current energy."""

    def __init__(self):
        self.reset(1.0)

    def reset(self, energy_mev):
        self.energy_mev = energy_mev
        self.k, self.cos, self.primary = [], [], []


class Gun(G4VUserPrimaryGeneratorAction):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder
        self.gun = G4ParticleGun(1)
        self.gun.SetParticleDefinition(
            G4ParticleTable.GetParticleTable().FindParticle("e-")
        )
        self.gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1))
        self.gun.SetParticlePosition(G4ThreeVector())

    def GeneratePrimaries(self, event):
        self.gun.SetParticleEnergy(self.recorder.energy_mev * MeV)
        self.gun.GeneratePrimaryVertex(event)


class Recorder(G4UserStackingAction):
    """Records each bremsstrahlung photon at birth and kills every photon."""

    def __init__(self, photons):
        super().__init__()
        self.photons = photons

    def ClassifyNewTrack(self, track):
        if track.GetDefinition().GetParticleName() != "gamma":
            return G4ClassificationOfNewTrack.fUrgent
        process = track.GetCreatorProcess()
        if process is not None and process.GetProcessName() == "eBrem":
            k = track.GetKineticEnergy() / eV
            if k >= K_MIN_EV:
                self.photons.k.append(k)
                self.photons.cos.append(track.GetMomentumDirection().z)
                self.photons.primary.append(track.GetParentID() == 1)
        return G4ClassificationOfNewTrack.fKill


class Actions(G4VUserActionInitialization):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def Build(self):
        self.SetUserAction(Gun(self.recorder))
        # Kept, as Geant4 holds only a pointer.
        self.stacking = Recorder(self.recorder)
        self.SetUserAction(self.stacking)


def summary(recorder, electrons):
    k = np.array(recorder.k)
    cos = np.array(recorder.cos)
    primary = np.array(recorder.primary, dtype=bool)

    def of(mask):
        spectrum, _ = np.histogram(k[mask], EDGES)
        angles, _ = np.histogram(cos[mask], COS_EDGES)
        return {
            "yield": mask.sum() / electrons,
            "radiated_ev": k[mask].sum() / electrons,
            "spectrum": (spectrum / electrons).tolist(),
            "cos_hist": (angles / electrons).tolist(),
            "mean_cos": float(cos[mask].mean()) if mask.any() else 0.0,
            # Energy-weighted, for the direction of the radiated energy.
            "mean_cos_energy": float((cos[mask] * k[mask]).sum() / k[mask].sum())
            if mask.any()
            else 0.0,
        }

    return {"primary": of(primary), "all": of(np.ones_like(primary))}


def run_element(element, electrons, seed):
    """Every energy for one element: Geant4 allows one run manager a process."""
    ui = G4UImanager.GetUIpointer()
    run = G4RunManagerFactory.CreateRunManager(G4RunManagerType.Serial)
    photons = Photons()
    run.SetUserInitialization(Target(TARGETS[element]))
    run.SetUserInitialization(Physics())
    run.SetUserInitialization(Actions(photons))
    ui.ApplyCommand(f"/random/setSeeds {seed} {seed + 1}")
    # Photons down to the lowest production threshold, so every one above
    # K_MIN is made explicitly; electrons likewise, so delta rays are followed
    # and their photons counted under "all".
    ui.ApplyCommand("/run/setCut 1 um")
    run.Initialize()
    # The unrestricted collision and radiative stopping powers, MeV cm2/g.
    calc = G4EmCalculator()
    mat = G4NistManager.Instance().FindOrBuildMaterial(TARGETS[element])
    rho = mat.GetDensity() / (g / cm3)

    def dedx(process):
        return [
            calc.ComputeDEDX(t * MeV, "e-", process, TARGETS[element], 1 * TeV)
            / (MeV / mm)
            * 10
            / rho
            for t in STOPPING_MEV
        ]

    cases = []
    for t in ENERGIES_MEV:
        photons.reset(t)
        run.BeamOn(electrons)
        cases.append(
            {"element": element, "energy_mev": t, "electrons": electrons}
            | summary(photons, electrons)
        )
    # After a run, which is what builds the tables the calculator reads.
    cases[0]["stopping"] = {"collision": dedx("eIoni"), "radiative": dedx("eBrem")}
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--electrons", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--element", choices=TARGETS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.element:
        json.dump(run_element(args.element, args.electrons, args.seed), sys.stdout)
        return
    cases = []
    for element in TARGETS:
        out = subprocess.run(
            [sys.executable, __file__, "--element", element]
            + ["--electrons", str(args.electrons), "--seed", str(args.seed)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        # Geant4 prints its banner to stdout; the JSON is the last line.
        cases += json.loads(out.strip().splitlines()[-1])
    json.dump(
        {
            "k_min_ev": K_MIN_EV,
            "edges_ev": EDGES.tolist(),
            "cos_edges": COS_EDGES.tolist(),
            "physics": "G4EmStandardPhysics_option4 (Seltzer-Berger, 2BS angles)",
            "stopping_mev": STOPPING_MEV,
            "cases": cases,
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()
