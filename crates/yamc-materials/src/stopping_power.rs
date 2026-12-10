//! Electronic stopping power of protons in the elements hydrogen to uranium.
//!
//! The model gives the electronic stopping cross section of any element with
//! Z = 1 to 92 for proton energies from 1 keV to 250 MeV. It is built from
//! published theory and parametrisations only, with no adjustment to stopping
//! power tables, so it serves all 92 elements alike.
//!
//! # Model
//!
//! - Up to 1 MeV: the ICRU Report 49 (1993) parametrisation of the proton
//!   stopping cross section, with velocity proportional stopping below
//!   10 keV/u (40 keV/u for carbon).
//! - From 2 MeV: the Bethe formula with the shell correction of Bichsel (K, L
//!   and scaled outer shells), the Barkas, Bloch and Mott corrections and the
//!   spin 1/2 term of the close collision cross section.
//! - Between 1 and 2 MeV the two are blended, with a weight linear in the
//!   logarithm of the energy, so the cross section is continuous everywhere.
//!
//! The density effect is left out: it depends on the density and the
//! conductivity of the material and not on the element alone. For conductors
//! it lowers the stopping power by 0.1 to 0.4 % at 200 MeV and by up to 0.5 %
//! at 250 MeV (Sternheimer's parameters as tabulated in Geant4); for gases
//! and nearly all insulators it is zero below 250 MeV.
//!
//! Mixtures and compounds use Bragg additivity of the elemental cross sections
//! with the elemental mean excitation energies, so chemical binding and phase
//! effects are not modelled.
//!
//! # Sources
//!
//! The formulae and tables are ported from Geant4 (commit
//! `fa6599bdfb5e87df16513f09129c692d1805bf13`), and this file is a modified
//! version of that software. Geant4 is copyright of the Copyright Holders of
//! the Geant4 Collaboration, 1994-2006, and is provided under the terms and
//! conditions of the Geant4 Software License, Version 1.0, which this file
//! is distributed under as well: see `LICENSE-GEANT4` at the root of the
//! repository, and <http://cern.ch/geant4/license> for the copyright holders.
//! This product includes software developed by Members of the Geant4
//! Collaboration ( <http://cern.ch/geant4> ).
//!
//! What is ported:
//!
//! - `G4BraggModel::ElectronicStoppingPower`: the ICRU Report 49
//!   parametrisation and its coefficient table.
//! - `G4BetheBlochModel::ComputeDEDXPerVolume` with no energy cut: the Bethe
//!   formula with the spin term.
//! - `G4EmCorrections::ShellCorrection`, `KShell`, `LShell` and the tables of
//!   `G4EmCorrections::Initialise`: Bichsel's shell correction, built on the K
//!   and L shell stopping numbers of G. S. Khandelwal, Nucl. Phys. A116 (1968)
//!   97.
//! - `G4EmCorrections::BarkasCorrection` (J. C. Ashley, R. H. Ritchie and
//!   W. Brandt, Phys. Rev. B 5 (1972) 2393, and ICRU Report 49),
//!   `BlochCorrection` and `MottCorrection` (S. P. Ahlen, Rev. Mod. Phys. 52
//!   (1980) 121).
//! - `G4AtomicShells`: the number of subshells and the L-shell occupancies.
//! - `G4NistMaterialBuilder`: the mean excitation energies.
//!
//! Differences from Geant4:
//!
//! - Geant4 switches models at 2 MeV and rescales the Bethe branch by
//!   `1 + (S_low / S_high - 1) T0 / T` to make it continuous. That factor
//!   carries the error of the parametrisation at the join (up to 9 % at
//!   2 MeV) far up in energy, so the join is at 1 MeV here and uses a blend
//!   that leaves the Bethe branch untouched from 2 MeV.
//! - The eta = 7 row of the L-shell table is not used. It does not continue
//!   the rows below it and puts a bump of 1 to 2 % into the stopping power
//!   where the eta of the L shell, or of a scaled outer shell, passes 7. The
//!   table is used up to eta = 5 instead (see `L_SHELL_ETA_NODES` in the
//!   source).
//! - Geant4 replaces the elemental model by tabulated NIST or ICRU 90 data
//!   for a list of named materials. Nothing of that is used here.
//! - The density effect is left out (see above).
//!
//! # Accuracy
//!
//! Against the electronic stopping powers of NIST PSTAR for its 25 elements:
//!
//! - From 3 to 250 MeV within 1 %, except gold (+1.3 % at 4.5 MeV),
//!   gadolinium (-2.5 % at 3.5 MeV, -1.6 % at 10 MeV) and tungsten (+3.9 % at
//!   3 MeV, +2.5 % at 10 MeV, +0.7 % at 50 MeV).
//! - From 1 to 3 MeV within 2.4 %, except germanium (+4.2 % at 1 MeV),
//!   krypton (+3.1 % at 1.25 MeV), gadolinium (-3.0 % at 2 MeV), tungsten
//!   (+4.3 % at 1.5 MeV) and uranium (+4.3 % at 1 MeV).
//! - Below 1 MeV the accuracy is that of the ICRU 49 parametrisation: from
//!   0.1 to 1 MeV within 2.4 %, except germanium (+4.2 %), tungsten (+3.7 %)
//!   and uranium (+5.2 %). Carbon is amorphous carbon; PSTAR's graphite lies
//!   up to 8 % lower at 0.1 MeV.
//!
//! For compounds, additivity with elemental mean excitation energies adds its
//! own error: +1 to +2.5 % for liquid water and +2 to +6 % for aluminium oxide
//! over 1 to 200 MeV.

use std::f64::consts::PI;
use std::sync::LazyLock;

/// Highest proton energy the model is stated for, in eV (250 MeV).
pub const MAX_ENERGY: f64 = 2.5e8;

/// Highest atomic number the model covers.
const MAX_Z: u32 = 92;

/// Electron rest energy in eV (CODATA 2018).
const ELECTRON_MASS: f64 = 510_998.95;
/// Proton rest energy in eV (CODATA 2018).
const PROTON_MASS: f64 = 938_272_088.0;
/// Fine structure constant (CODATA 2018).
const FINE_STRUCTURE: f64 = 7.297_352_569_3e-3;
const ALPHA2: f64 = FINE_STRUCTURE * FINE_STRUCTURE;
/// Classical electron radius in cm (CODATA 2018).
const ELECTRON_RADIUS: f64 = 2.817_940_326_2e-13;
/// Prefactor 2 pi r_e^2 m_e c^2 of the Bethe formula, in eV cm2.
const TWO_PI_RE2_MC2: f64 = 2.0 * PI * ELECTRON_RADIUS * ELECTRON_RADIUS * ELECTRON_MASS;
const MASS_RATIO: f64 = ELECTRON_MASS / PROTON_MASS;

/// Proton energy per keV/u of the ICRU 49 energy variable, in eV. The proton
/// mass of 1.007276 u is the value `G4BraggModel` uses.
const EV_PER_KEV_PER_U: f64 = 1.007276e3;
/// Below this ICRU 49 energy (keV/u) the stopping power is proportional to the
/// proton velocity (free electron gas model).
const VELOCITY_PROPORTIONAL_LIMIT: f64 = 10.0;
/// The same limit for carbon, which ICRU 49 treats separately.
const VELOCITY_PROPORTIONAL_LIMIT_CARBON: f64 = 40.0;

/// Energy (eV) up to which the ICRU 49 parametrisation is used alone.
const JOIN_ENERGY: f64 = 1.0e6;
/// Energy (eV) from which the Bethe formula with corrections is used alone.
const BLEND_END_ENERGY: f64 = 2.0e6;

/// Number of nodes of [`ETA`] the K-shell table covers.
const K_SHELL_ETA_NODES: usize = 29;
/// Number of nodes of [`ETA`] used from the L-shell table.
///
/// Geant4 uses 28, up to eta = 7. That last row of [`BLS1`] to [`BLL3`] does
/// not continue the rows below it: eta times the correction rises by 6.8
/// between eta = 5 and eta = 7 at every theta (from 3.1 to 9.9 at theta =
/// 0.66), while its limit for large eta is the [`UL`] coefficient (2.0 at
/// that theta) and the K-shell table approaches its limit smoothly. Used as
/// it is, the row puts a bump of 1 to 2 % into the stopping power where the
/// eta of the L shell, or of a scaled outer shell, passes 7: near 2 MeV in
/// carbon, 4 MeV in oxygen, 15 MeV in aluminium and 20 MeV in copper. The
/// table is therefore used up to eta = 5 and the large-eta expansion is
/// matched there, by the same construction Geant4 applies at eta = 7.
const L_SHELL_ETA_NODES: usize = 27;

/// Number of theta nodes of the K-shell and L-shell tables.
const K_SHELL_THETA_NODES: usize = 20;
const L_SHELL_THETA_NODES: usize = 26;

/// Largest argument of [`BARKAS_FUNCTION`]; beyond it the function falls as 1 / W.
const BARKAS_W_MAX: f64 = 10.0;

/// Panels per decade of energy in the range integral, each integrated with
/// the 8 point Gauss-Legendre rule in the logarithm of the energy. Measured
/// against a 32 times finer integration the range is then off by less than
/// 2e-6, for six materials from hydrogen to uranium at all energies.
const RANGE_PANELS_PER_DECADE: f64 = 16.0;

/// Abscissae and weights of the 8 point Gauss-Legendre rule on [-1, 1].
const GAUSS_LEGENDRE_8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// Electronic stopping cross section of element `z` for a proton of kinetic
/// energy `energy` (eV), in eV cm2 per atom.
///
/// Errors for `z` outside 1..=92, for a non-finite or non-positive energy and
/// for an energy above [`MAX_ENERGY`]. See the module documentation for the
/// model and its accuracy.
pub fn proton_stopping_cross_section(z: u32, energy: f64) -> Result<f64, String> {
    check_energy(energy)?;
    Ok(element(z)?.cross_section(energy))
}

/// Electronic stopping power in eV/cm of a mixture given as (Z, atoms per
/// cm3) pairs for a proton of kinetic energy `energy` (eV), by Bragg
/// additivity of the elemental cross sections.
///
/// Errors as [`proton_stopping_cross_section`], and for an empty mixture or a
/// negative or non-finite atom density.
pub fn proton_stopping_power(elements: &[(u32, f64)], energy: f64) -> Result<f64, String> {
    check_energy(energy)?;
    if elements.is_empty() {
        return Err("proton stopping power needs at least one element".to_string());
    }
    let mut stopping_power = 0.0;
    for &(z, atom_density) in elements {
        check_atom_density(z, atom_density)?;
        stopping_power += atom_density * element(z)?.cross_section(energy);
    }
    Ok(stopping_power)
}

/// Range in cm of a proton slowing from `energy` (eV) to rest in a mixture
/// given as (Z, atoms per cm3) pairs, in the continuous slowing down
/// approximation with the electronic stopping power only.
///
/// Errors as [`proton_stopping_power`], and for a mixture with no atoms.
pub fn proton_csda_range(elements: &[(u32, f64)], energy: f64) -> Result<f64, String> {
    check_energy(energy)?;
    let mixture = resolve_mixture(elements)?;
    Ok(csda_range(&mixture, energy, RANGE_PANELS_PER_DECADE))
}

fn check_energy(energy: f64) -> Result<(), String> {
    if !energy.is_finite() || energy <= 0.0 {
        return Err(format!(
            "proton energy must be finite and positive, got {energy} eV"
        ));
    }
    if energy > MAX_ENERGY {
        return Err(format!(
            "proton energy {energy} eV is above the limit of the stopping power model, {MAX_ENERGY} eV (250 MeV)"
        ));
    }
    Ok(())
}

fn check_atom_density(z: u32, atom_density: f64) -> Result<(), String> {
    if !atom_density.is_finite() || atom_density < 0.0 {
        return Err(format!(
            "atom density of Z = {z} must be finite and not negative, got {atom_density}"
        ));
    }
    Ok(())
}

fn element(z: u32) -> Result<&'static Element, String> {
    if !(1..=MAX_Z).contains(&z) {
        return Err(format!(
            "proton stopping power is available for Z = 1 to {MAX_Z}, got Z = {z}"
        ));
    }
    Ok(&ELEMENTS[(z - 1) as usize])
}

/// Looks every element up once, so the range integral does not repeat the
/// checks at each quadrature node.
fn resolve_mixture(elements: &[(u32, f64)]) -> Result<Vec<(&'static Element, f64)>, String> {
    let mut mixture = Vec::with_capacity(elements.len());
    for &(z, atom_density) in elements {
        check_atom_density(z, atom_density)?;
        mixture.push((element(z)?, atom_density));
    }
    if !mixture.iter().any(|&(_, atom_density)| atom_density > 0.0) {
        return Err("proton range needs a mixture with a positive atom density".to_string());
    }
    Ok(mixture)
}

fn csda_range(mixture: &[(&Element, f64)], energy: f64, panels_per_decade: f64) -> f64 {
    let stopping_power = |t: f64| -> f64 {
        mixture
            .iter()
            .map(|&(element, atom_density)| atom_density * element.cross_section(t))
            .sum()
    };
    // Below the velocity proportional limit S is exactly proportional to
    // sqrt(T) for every element, so that piece of the integral is 2 T / S(T).
    let start = energy.min(VELOCITY_PROPORTIONAL_LIMIT * EV_PER_KEV_PER_U);
    let mut range = 2.0 * start / stopping_power(start);
    // The cross section has kinks at these energies; ending a panel on each
    // keeps the Gauss-Legendre rule at its full order in between.
    let edges = [
        VELOCITY_PROPORTIONAL_LIMIT_CARBON * EV_PER_KEV_PER_U,
        JOIN_ENERGY,
        BLEND_END_ENERGY,
        energy,
    ];
    let mut lower = start;
    for edge in edges {
        let upper = edge.min(energy);
        if upper > lower {
            range += integrate_inverse(&stopping_power, lower, upper, panels_per_decade);
            lower = upper;
        }
    }
    range
}

/// Integral of dT / S(T) from `lower` to `upper`, in panels of equal width in
/// ln T: the integrand T / S(T) varies slowly on that scale at all energies.
fn integrate_inverse(
    stopping_power: &impl Fn(f64) -> f64,
    lower: f64,
    upper: f64,
    panels_per_decade: f64,
) -> f64 {
    let decades = (upper / lower).log10();
    let panels = (decades * panels_per_decade).ceil().max(1.0);
    let half_width = 0.5 * (upper / lower).ln() / panels;
    let mut sum = 0.0;
    for panel in 0..panels as usize {
        let centre = lower.ln() + (2.0 * panel as f64 + 1.0) * half_width;
        for (abscissa, weight) in GAUSS_LEGENDRE_8 {
            let t = (centre + half_width * abscissa).exp();
            sum += weight * t / stopping_power(t);
        }
    }
    sum * half_width
}

/// Per-element constants, computed once for all 92 elements on first use.
static ELEMENTS: LazyLock<Vec<Element>> = LazyLock::new(|| {
    let tables = ShellTables::new();
    (1..=MAX_Z).map(|z| Element::new(z, &tables)).collect()
});

/// Everything the model needs for one element, reduced as far as possible to
/// functions of the energy alone.
struct Element {
    z: f64,
    /// Mean excitation energy squared, eV2.
    mean_excitation_energy2: f64,
    /// ICRU 49 coefficients A2 to A5.
    icru49: [f64; 4],
    /// ICRU 49 energy (keV/u) below which the stopping is velocity proportional.
    velocity_proportional_limit: f64,
    barkas: Barkas,
    shells: Vec<ShellTerm>,
}

/// The form of the Barkas correction `G4EmCorrections::BarkasCorrection`
/// applies to an element.
enum Barkas {
    /// The empirical ICRU 49 formula for silver.
    Silver,
    /// The empirical ICRU 49 formula for gold, which Geant4 applies from
    /// Z = 64 upwards.
    Heavy,
    /// The Ashley, Ritchie and Brandt function with the ICRU 49 parameter `b`.
    Tabulated { b: f64 },
}

impl Element {
    fn new(z: u32, tables: &ShellTables) -> Self {
        let index = (z - 1) as usize;
        let zf = f64::from(z);
        let [_, a2, a3, a4, a5] = ICRU49_COEFFICIENTS[index];
        let mean_excitation_energy = MEAN_EXCITATION_ENERGY[index];
        let barkas = match z {
            47 => Barkas::Silver,
            64.. => Barkas::Heavy,
            // 1.8 is the value for hydrogen gas; Geant4 has 0.6 for the liquid.
            1 => Barkas::Tabulated { b: 1.8 },
            2 => Barkas::Tabulated { b: 0.6 },
            3..=10 => Barkas::Tabulated { b: 1.8 },
            11..=17 => Barkas::Tabulated { b: 1.4 },
            18 => Barkas::Tabulated { b: 1.8 },
            19..=25 => Barkas::Tabulated { b: 1.4 },
            26..=50 => Barkas::Tabulated { b: 1.35 },
            _ => Barkas::Tabulated { b: 1.3 },
        };
        Self {
            z: zf,
            mean_excitation_energy2: mean_excitation_energy * mean_excitation_energy,
            icru49: [a2, a3, a4, a5],
            velocity_proportional_limit: if z == 6 {
                VELOCITY_PROPORTIONAL_LIMIT_CARBON
            } else {
                VELOCITY_PROPORTIONAL_LIMIT
            },
            barkas,
            shells: shell_terms(z, tables),
        }
    }

    /// Stopping cross section in eV cm2 per atom, for an energy already checked.
    fn cross_section(&self, energy: f64) -> f64 {
        if energy <= JOIN_ENERGY {
            self.icru49_cross_section(energy)
        } else if energy >= BLEND_END_ENERGY {
            self.bethe_cross_section(energy)
        } else {
            let weight = (energy / JOIN_ENERGY).ln() / (BLEND_END_ENERGY / JOIN_ENERGY).ln();
            (1.0 - weight) * self.icru49_cross_section(energy)
                + weight * self.bethe_cross_section(energy)
        }
    }

    /// The ICRU 49 parametrisation as in `G4BraggModel::ElectronicStoppingPower`.
    fn icru49_cross_section(&self, energy: f64) -> f64 {
        let [a2, a3, a4, a5] = self.icru49;
        let mut t = energy / EV_PER_KEV_PER_U;
        let mut velocity_factor = 1.0;
        if t < self.velocity_proportional_limit {
            velocity_factor = (t / self.velocity_proportional_limit).sqrt();
            t = self.velocity_proportional_limit;
        }
        let low = a2 * t.powf(0.45);
        let high = (1.0 + a4 / t + a5 * t).ln() * a3 / t;
        // The parametrisation is in units of 1e-15 eV cm2 per atom.
        (low * high * velocity_factor / (low + high)).max(0.0) * 1.0e-15
    }

    /// The Bethe formula with the shell, Barkas, Bloch and Mott corrections,
    /// as `G4BetheBlochModel::ComputeDEDXPerVolume` evaluates it for a proton
    /// without an energy cut. `number` is twice the usual stopping number L.
    fn bethe_cross_section(&self, energy: f64) -> f64 {
        let tau = energy / PROTON_MASS;
        let gamma = tau + 1.0;
        let bg2 = tau * (tau + 2.0);
        let beta2 = bg2 / (gamma * gamma);
        let t_max =
            2.0 * ELECTRON_MASS * bg2 / (1.0 + 2.0 * gamma * MASS_RATIO + MASS_RATIO * MASS_RATIO);
        // beta^2 in atomic units, the variable of all the corrections below
        let ba2 = beta2 / ALPHA2;

        let mut number =
            (2.0 * ELECTRON_MASS * bg2 * t_max / self.mean_excitation_energy2).ln() - 2.0 * beta2;
        let spin = 0.5 * t_max / (energy + PROTON_MASS);
        number += spin * spin;

        let shell: f64 = self.shells.iter().map(|term| term.value(ba2)).sum();
        number -= 2.0 * shell / self.z;

        let mott = PI * FINE_STRUCTURE * beta2.sqrt();
        number += 2.0 * (self.barkas(beta2, ba2) + bloch(ba2)) + mott;

        (TWO_PI_RE2_MC2 * self.z / beta2 * number).max(0.0)
    }

    /// `G4EmCorrections::BarkasCorrection` for a proton.
    fn barkas(&self, beta2: f64, ba2: f64) -> f64 {
        let term = match self.barkas {
            Barkas::Silver => 0.006812 * beta2.powf(-0.45),
            Barkas::Heavy => 0.002833 * beta2.powf(-0.6),
            Barkas::Tabulated { b } => {
                let x = ba2 / self.z;
                let w = b / x.sqrt();
                let mut value = barkas_function(w);
                if w > BARKAS_W_MAX {
                    value *= BARKAS_W_MAX / w;
                }
                value / ((self.z * x).sqrt() * x)
            }
        };
        1.29 * term
    }
}

/// `G4EmCorrections::BlochCorrection` for unit charge. The series is cut
/// where Geant4 cuts it, at the first term below 1 % of the sum.
fn bloch(ba2: f64) -> f64 {
    let y2 = 1.0 / ba2;
    let mut term = 1.0 / (1.0 + y2);
    let mut j = 1.0;
    loop {
        j += 1.0;
        let delta = 1.0 / (j * (j * j + y2));
        term += delta;
        if delta <= 0.01 * term {
            break;
        }
    }
    -y2 * term
}

/// Linear interpolation in [`BARKAS_FUNCTION`], constant outside the table.
fn barkas_function(w: f64) -> f64 {
    let table = &BARKAS_FUNCTION;
    let last = table.len() - 1;
    if w <= table[0][0] {
        return table[0][1];
    }
    if w >= table[last][0] {
        return table[last][1];
    }
    let i = table.partition_point(|row| row[0] <= w) - 1;
    let [w0, f0] = table[i];
    let [w1, f1] = table[i + 1];
    f0 + (f1 - f0) * (w - w0) / (w1 - w0)
}

/// Linear interpolation of `ys` over `xs`, constant outside the table (the
/// behaviour of the `G4PhysicsFreeVector` Geant4 keeps these tables in).
fn interpolate_clamped(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let last = xs.len() - 1;
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[last] {
        return ys[last];
    }
    let i = xs.partition_point(|&node| node <= x) - 1;
    ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])
}

/// The contribution of one shell, or group of shells, to the shell
/// correction C of an element.
///
/// Geant4 interpolates bilinearly in (theta, eta) at every call. Theta is a
/// constant of the element, so the interpolation in theta is done once here
/// and only the one in eta is left for each energy.
struct ShellTerm {
    /// Number of electrons counted, in units of a full shell.
    weight: f64,
    /// eta = `eta_scale` * (beta / alpha)^2.
    eta_scale: f64,
    /// Number of leading nodes of [`ETA`] in use.
    nodes: usize,
    /// The correction at the nodes of [`ETA`].
    values: [f64; K_SHELL_ETA_NODES],
    /// Coefficients U, V, Z of (U + V / eta + Z / eta^2) / eta, used from the
    /// last node upwards.
    asymptote: [f64; 3],
}

impl ShellTerm {
    fn value(&self, ba2: f64) -> f64 {
        let eta = self.eta_scale * ba2;
        let correction = if eta >= ETA[self.nodes - 1] {
            let [u, v, z] = self.asymptote;
            (u + (v + z / eta) / eta) / eta
        } else if eta <= ETA[0] {
            self.values[0]
        } else {
            let i = ETA[..self.nodes].partition_point(|&node| node <= eta) - 1;
            self.values[i]
                + (self.values[i + 1] - self.values[i]) * (eta - ETA[i]) / (ETA[i + 1] - ETA[i])
        };
        self.weight * correction
    }
}

/// The shell corrections C_K(theta, eta) and C_L(theta, eta) on the table
/// grids, with the coefficients that continue them beyond the last eta node,
/// as `G4EmCorrections::Initialise` builds them.
struct ShellTables {
    k: [[f64; K_SHELL_ETA_NODES]; K_SHELL_THETA_NODES],
    k_z: [f64; K_SHELL_THETA_NODES],
    l: [[f64; L_SHELL_ETA_NODES]; L_SHELL_THETA_NODES],
    l_v: [f64; L_SHELL_THETA_NODES],
}

impl ShellTables {
    fn new() -> Self {
        let mut k = [[0.0; K_SHELL_ETA_NODES]; K_SHELL_THETA_NODES];
        let mut k_z = [0.0; K_SHELL_THETA_NODES];
        let mut l = [[0.0; L_SHELL_ETA_NODES]; L_SHELL_THETA_NODES];
        let mut l_v = [0.0; L_SHELL_THETA_NODES];
        for (i, &eta) in ETA.iter().enumerate() {
            let ln_eta = eta.ln();
            for j in 0..K_SHELL_THETA_NODES {
                // The stopping number tables run from high theta to low.
                let b = if j < 10 {
                    BK2[i][10 - j]
                } else {
                    BK1[i][20 - j]
                };
                k[j][i] = SK[j] * ln_eta + TK[j] - b;
                if i == K_SHELL_ETA_NODES - 1 {
                    // makes the expansion continuous with the table
                    k_z[j] = eta * (eta * eta * k[j][i] - eta * UK[j] - VK[j]);
                }
            }
            if i < L_SHELL_ETA_NODES {
                for j in 0..L_SHELL_THETA_NODES {
                    let (bs, bl) = if j < 8 {
                        (BLS3[i][8 - j], BLL3[i][8 - j])
                    } else if j < 17 {
                        (BLS2[i][17 - j], BLL2[i][17 - j])
                    } else {
                        (BLS1[i][26 - j], BLL1[i][26 - j])
                    };
                    l[j][i] = SL[j] * ln_eta + TL[j] - bs - 3.0 * bl;
                    if i == L_SHELL_ETA_NODES - 1 {
                        l_v[j] = eta * (eta * l[j][i] - UL[j]);
                    }
                }
            }
        }
        Self { k, k_z, l, l_v }
    }

    /// A K-shell term at fixed theta (`G4EmCorrections::KShell`).
    fn k_term(&self, weight: f64, eta_scale: f64, theta: f64) -> ShellTerm {
        let (j, fraction) = theta_bracket(theta, &THETA_K);
        let lerp = |low: f64, high: f64| low + (high - low) * fraction;
        let mut values = [0.0; K_SHELL_ETA_NODES];
        for (i, value) in values.iter_mut().enumerate() {
            *value = lerp(self.k[j][i], self.k[j + 1][i]);
        }
        ShellTerm {
            weight,
            eta_scale,
            nodes: K_SHELL_ETA_NODES,
            values,
            asymptote: [
                lerp(UK[j], UK[j + 1]),
                lerp(VK[j], VK[j + 1]),
                lerp(self.k_z[j], self.k_z[j + 1]),
            ],
        }
    }

    /// An L-shell term at fixed theta (`G4EmCorrections::LShell`).
    fn l_term(&self, weight: f64, eta_scale: f64, theta: f64) -> ShellTerm {
        let (j, fraction) = theta_bracket(theta, &THETA_L);
        let lerp = |low: f64, high: f64| low + (high - low) * fraction;
        let mut values = [0.0; K_SHELL_ETA_NODES];
        for (i, value) in values.iter_mut().take(L_SHELL_ETA_NODES).enumerate() {
            *value = lerp(self.l[j][i], self.l[j + 1][i]);
        }
        ShellTerm {
            weight,
            eta_scale,
            nodes: L_SHELL_ETA_NODES,
            values,
            asymptote: [
                lerp(UL[j], UL[j + 1]),
                lerp(self.l_v[j], self.l_v[j + 1]),
                0.0,
            ],
        }
    }
}

/// The interval of `nodes` that holds `theta` and the position in it, with
/// theta held at the ends of the grid as Geant4 does.
fn theta_bracket(theta: f64, nodes: &[f64]) -> (usize, f64) {
    let last = nodes.len() - 1;
    let theta = theta.clamp(nodes[0], nodes[last]);
    let j = (nodes.partition_point(|&node| node <= theta).max(1) - 1).min(last - 1);
    (j, (theta - nodes[j]) / (nodes[j + 1] - nodes[j]))
}

/// The shell terms of element `z`, following
/// `G4EmCorrections::ShellCorrection`: the K shell, the L subshells, and the
/// M, N and outer shells as L shells at a scaled eta.
fn shell_terms(z: u32, tables: &ShellTables) -> Vec<ShellTerm> {
    let index = (z - 1) as usize;
    let zf = f64::from(z);
    let mut terms = Vec::new();

    // Hydrogen has half a K shell and no screening.
    let (k_weight, z2) = if z == 1 {
        (0.5, 1.0)
    } else {
        (1.0, (zf - 0.3) * (zf - 0.3))
    };
    // For light elements Geant4 passes the hydrogenic binding energy in
    // Rydberg where the table expects theta; it lies above the grid and so
    // the last theta node is what is used. Kept as it is.
    let theta_k = if z > 11 {
        interpolate_clamped(&THETA_K_Z, &THETA_K_VALUE, zf)
    } else {
        z2 * (1.0 + z2 * 0.25 * ALPHA2)
    };
    terms.push(tables.k_term(k_weight, 1.0 / z2, theta_k));
    if z <= 2 {
        return terms;
    }

    let z_eff = zf - ZD[(z as usize).min(10)];
    let z2 = z_eff * z_eff;
    let eta_scale = 1.0 / z2;
    let shell_count = SHELL_COUNT[index] as usize;
    let l_subshells = shell_count.min(4) - 1;
    let theta_table = interpolate_clamped(&THETA_L_Z, &THETA_L_VALUE, zf);
    let mut electrons = 0.0;
    let mut theta_sum = 0.0;
    // Subshells that end on the same theta of the grid share one term, which
    // saves table lookups at every energy: (theta, electrons).
    let mut groups: Vec<(f64, f64)> = Vec::with_capacity(l_subshells);
    for (subshell, &count) in L_SHELL_ELECTRONS[index]
        .iter()
        .take(l_subshells)
        .enumerate()
    {
        let count = f64::from(count);
        // As for the K shell, below Z = 16 this is a binding energy in
        // Rydberg and ends on the last theta node for all but lithium.
        let theta = if z > 15 {
            theta_table
        } else if subshell < 2 {
            0.25 * z2 * (1.0 + 5.0 * z2 * ALPHA2 / 16.0)
        } else {
            0.25 * z2 * (1.0 + z2 * ALPHA2 / 16.0)
        };
        electrons += count;
        theta_sum += theta * count;
        let on_grid = theta.clamp(THETA_L[0], THETA_L[L_SHELL_THETA_NODES - 1]);
        match groups.last_mut() {
            Some((group_theta, group_count)) if *group_theta == on_grid => *group_count += count,
            _ => groups.push((on_grid, count)),
        }
    }
    for (theta, count) in groups {
        terms.push(tables.l_term(0.125 * count, eta_scale, theta));
    }
    if shell_count <= 4 {
        return terms;
    }

    // The outer shells take the electron weighted mean theta of the L shell.
    let theta = theta_sum / electrons;
    let (m_electrons, h_m) = if z < 28 {
        (zf - 10.0, HM[z as usize - 11])
    } else if z < 63 {
        (18.0, HM[z as usize - 11])
    } else {
        (18.0, HM[52])
    };
    terms.push(tables.l_term(0.125 * m_electrons, h_m * eta_scale, theta));
    if z > 32 {
        let (n_electrons, h_n) = if z < 60 {
            (zf - 28.0, HN[z as usize - 33])
        } else if z < 63 {
            (32.0, HN[z as usize - 33])
        } else {
            (32.0, HN[30])
        };
        terms.push(tables.l_term(0.125 * n_electrons, h_n * eta_scale, theta));
        if z > 60 {
            terms.push(tables.l_term(0.125 * (zf - 60.0), 150.0 * eta_scale, theta));
        }
    }
    terms
}

// The tables below are transcribed from the Geant4 sources at commit
// fa6599bdfb5e87df16513f09129c692d1805bf13. The values are kept exactly as they
// stand there so that they can be compared with the source.

/// Coefficients A1 to A5 of the ICRU Report 49 parametrisation of the proton
/// stopping cross section for Z = 1 to 92 (row Z - 1), from the array
/// `a[92][5]` of `G4BraggModel::ElectronicStoppingPower`. With the energy in
/// keV/u they give the cross section in 1e-15 eV cm2 per atom. A1 belongs to
/// the ICRU 49 form for energies below 10 keV/u, which Geant4 replaces by
/// velocity proportional scaling of the value at 10 keV/u, so it is not used.
#[allow(
    clippy::approx_constant,
    reason = "tabulated data that happens to be close to a mathematical constant"
)]
const ICRU49_COEFFICIENTS: [[f64; 5]; 92] = [
    [1.254, 1.44, 242.6, 12000.0, 0.1159],
    [1.229, 1.397, 484.5, 5873.0, 0.05225],
    [1.411, 1.6, 725.6, 3013.0, 0.04578],
    [2.248, 2.59, 966.0, 153.8, 0.03475],
    [2.474, 2.815, 1206.0, 1060.0, 0.02855],
    [2.631, 2.601, 1701.0, 1279.0, 0.01638],
    [2.954, 3.35, 1683.0, 1900.0, 0.02513],
    [2.652, 3.0, 1920.0, 2000.0, 0.0223],
    [2.085, 2.352, 2157.0, 2634.0, 0.01816],
    [1.951, 2.199, 2393.0, 2699.0, 0.01568],
    [2.542, 2.869, 2628.0, 1854.0, 0.01472],
    [3.791, 4.293, 2862.0, 1009.0, 0.01397],
    [4.154, 4.739, 2766.0, 164.5, 0.02023],
    [4.914, 5.598, 3193.0, 232.7, 0.01419],
    [3.232, 3.647, 3561.0, 1560.0, 0.01267],
    [3.447, 3.891, 3792.0, 1219.0, 0.01211],
    [5.301, 6.008, 3969.0, 645.1, 0.01183],
    [5.731, 6.5, 4253.0, 530.0, 0.01123],
    [5.152, 5.833, 4482.0, 545.7, 0.01129],
    [5.521, 6.252, 4710.0, 553.3, 0.01112],
    [5.201, 5.884, 4938.0, 560.9, 0.009995],
    [4.858, 5.489, 5260.0, 651.1, 0.00893],
    [4.479, 5.055, 5391.0, 952.3, 0.009117],
    [3.983, 4.489, 5616.0, 1336.0, 0.008413],
    [3.469, 3.907, 5725.0, 1461.0, 0.008829],
    [3.519, 3.963, 6065.0, 1243.0, 0.007782],
    [3.14, 3.535, 6288.0, 1372.0, 0.007361],
    [3.553, 4.004, 6205.0, 555.1, 0.008763],
    [3.696, 4.194, 4649.0, 81.13, 0.02242],
    [4.21, 4.75, 6953.0, 295.2, 0.006809],
    [5.041, 5.697, 7173.0, 202.6, 0.006725],
    [5.554, 6.3, 6496.0, 110.0, 0.009689],
    [5.323, 6.012, 7611.0, 292.5, 0.006447],
    [5.874, 6.656, 7395.0, 117.5, 0.007684],
    [6.658, 7.536, 7694.0, 222.3, 0.006509],
    [6.413, 7.24, 11850.0, 153.7, 0.00288],
    [5.694, 6.429, 8478.0, 292.9, 0.006087],
    [6.339, 7.159, 8693.0, 330.3, 0.006003],
    [6.407, 7.234, 8907.0, 367.8, 0.005889],
    [6.734, 7.603, 9120.0, 405.2, 0.005765],
    [6.901, 7.791, 9333.0, 442.7, 0.005587],
    [6.424, 7.248, 9545.0, 480.2, 0.005376],
    [6.799, 7.671, 9756.0, 517.6, 0.005315],
    [6.109, 6.887, 9966.0, 555.1, 0.005151],
    [5.924, 6.677, 10180.0, 592.5, 0.004919],
    [5.238, 5.9, 10380.0, 630.0, 0.004758],
    [5.345, 6.038, 6790.0, 397.8, 0.01676],
    [5.814, 6.554, 10800.0, 355.5, 0.004626],
    [6.229, 7.024, 11010.0, 370.9, 0.00454],
    [6.409, 7.227, 11210.0, 386.4, 0.004474],
    [7.5, 8.48, 8608.0, 348.0, 0.009074],
    [6.979, 7.871, 11620.0, 392.4, 0.004402],
    [7.725, 8.716, 11830.0, 394.8, 0.004376],
    [8.337, 9.425, 10510.0, 269.6, 0.006206],
    [7.287, 8.218, 12230.0, 399.7, 0.004447],
    [7.899, 8.911, 12430.0, 402.1, 0.004511],
    [8.041, 9.071, 12630.0, 404.5, 0.00454],
    [7.488, 8.444, 12830.0, 406.9, 0.00442],
    [7.291, 8.219, 13030.0, 409.3, 0.004298],
    [7.098, 8.0, 13230.0, 411.8, 0.004182],
    [6.909, 7.786, 13430.0, 414.2, 0.004058],
    [6.728, 7.58, 13620.0, 416.6, 0.003976],
    [6.551, 7.38, 13820.0, 419.0, 0.003877],
    [6.739, 7.592, 14020.0, 421.4, 0.003863],
    [6.212, 6.996, 14210.0, 423.9, 0.003725],
    [5.517, 6.21, 14400.0, 426.3, 0.003632],
    [5.22, 5.874, 14600.0, 428.7, 0.003498],
    [5.071, 5.706, 14790.0, 433.0, 0.003405],
    [4.926, 5.542, 14980.0, 433.5, 0.003342],
    [4.788, 5.386, 15170.0, 435.9, 0.003292],
    [4.893, 5.505, 15360.0, 438.4, 0.003243],
    [5.028, 5.657, 15550.0, 440.8, 0.003195],
    [4.738, 5.329, 15740.0, 443.2, 0.003186],
    [4.587, 5.16, 15410.0, 415.3, 0.003406],
    [5.201, 5.851, 16120.0, 441.6, 0.003122],
    [5.071, 5.704, 16300.0, 440.9, 0.003082],
    [4.946, 5.563, 16490.0, 440.1, 0.002965],
    [4.477, 5.034, 16670.0, 439.3, 0.002871],
    [4.844, 5.458, 7852.0, 975.8, 0.02077],
    [4.307, 4.843, 17040.0, 487.8, 0.002882],
    [4.723, 5.311, 17220.0, 537.0, 0.002913],
    [5.319, 5.982, 17400.0, 586.3, 0.002871],
    [5.956, 6.7, 17800.0, 677.0, 0.00266],
    [6.158, 6.928, 17770.0, 586.3, 0.002812],
    [6.203, 6.979, 17950.0, 586.3, 0.002776],
    [6.181, 6.954, 18120.0, 586.3, 0.002748],
    [6.949, 7.82, 18300.0, 586.3, 0.002737],
    [7.506, 8.448, 18480.0, 586.3, 0.002727],
    [7.648, 8.609, 18660.0, 586.3, 0.002697],
    [7.711, 8.679, 18830.0, 586.3, 0.002641],
    [7.407, 8.336, 19010.0, 586.3, 0.002603],
    [7.29, 8.204, 19180.0, 586.3, 0.002673],
];

/// Mean excitation energies in eV for Z = 1 to 92, from
/// `G4NistMaterialBuilder::NistSimpleMaterials`. They are the values of ICRU
/// Reports 37 and 49 that NIST PSTAR uses; carbon has the 81 eV of amorphous
/// carbon (graphite is 78 eV in PSTAR).
const MEAN_EXCITATION_ENERGY: [f64; 92] = [
    19.2, 41.8, 40.0, 63.7, 76.0, 81.0, 82.0, 95.0, 115.0, 137.0, 149.0, 156.0, 166.0, 173.0,
    173.0, 180.0, 174.0, 188.0, 190.0, 191.0, 216.0, 233.0, 245.0, 257.0, 272.0, 286.0, 297.0,
    311.0, 322.0, 330.0, 334.0, 350.0, 347.0, 348.0, 343.0, 352.0, 363.0, 366.0, 379.0, 393.0,
    417.0, 424.0, 428.0, 441.0, 449.0, 470.0, 470.0, 469.0, 488.0, 488.0, 487.0, 485.0, 491.0,
    482.0, 488.0, 491.0, 501.0, 523.0, 535.0, 546.0, 560.0, 574.0, 580.0, 591.0, 614.0, 628.0,
    650.0, 658.0, 674.0, 684.0, 694.0, 705.0, 718.0, 727.0, 736.0, 746.0, 757.0, 790.0, 790.0,
    800.0, 810.0, 823.0, 823.0, 830.0, 825.0, 794.0, 827.0, 826.0, 841.0, 847.0, 878.0, 890.0,
];

/// Number of atomic subshells of each element (`fNumberOfShells` of
/// `G4AtomicShells`). The shell correction adds the M and outer shells only
/// for elements with more than four subshells.
const SHELL_COUNT: [u8; 92] = [
    1, 1, 2, 2, 3, 3, 4, 4, 3, 4, 5, 5, 6, 6, 6, 6, 6, 7, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10,
    11, 11, 11, 11, 11, 12, 13, 13, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 16, 16, 16, 16, 16, 17,
    18, 18, 19, 19, 19, 19, 19, 19, 19, 20, 19, 19, 19, 19, 19, 20, 21, 21, 21, 21, 21, 21, 21, 21,
    22, 22, 23, 23, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27,
];

/// Electrons in the L1, L2 and L3 subshells of each element
/// (`fNumberOfElectrons` of `G4AtomicShells`, shells 1 to 3), zero where the
/// subshell does not exist.
const L_SHELL_ELECTRONS: [[u8; 3]; 92] = [
    [0, 0, 0],
    [0, 0, 0],
    [1, 0, 0],
    [2, 0, 0],
    [2, 1, 0],
    [2, 2, 0],
    [2, 2, 1],
    [2, 2, 2],
    [2, 5, 0],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
    [2, 2, 4],
];

/// Grid of eta = (beta / alpha)^2 / Z_eff^2 of the shell correction tables
/// (`G4EmCorrections::Eta`). The first column of the stopping number tables
/// below repeats it.
const ETA: [f64; 29] = [
    0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.5, 1.7, 2.0, 3.0, 5.0, 7.0, 10.0,
];

/// Grid of the K-shell binding parameter theta (`TheK` of `G4EmCorrections::KShell`).
const THETA_K: [f64; 20] = [
    0.64, 0.65, 0.66, 0.68, 0.7, 0.72, 0.74, 0.75, 0.76, 0.78, 0.8, 0.82, 0.84, 0.85, 0.86, 0.88,
    0.9, 0.92, 0.94, 0.95,
];

/// Grid of the L-shell binding parameter theta (`TheL` of `G4EmCorrections::LShell`).
const THETA_L: [f64; 26] = [
    0.24, 0.26, 0.28, 0.3, 0.32, 0.34, 0.35, 0.36, 0.38, 0.4, 0.42, 0.44, 0.45, 0.46, 0.48, 0.5,
    0.52, 0.54, 0.55, 0.56, 0.58, 0.6, 0.62, 0.64, 0.65, 0.66,
];

/// Leading coefficient of the K-shell correction at large eta, C = (U + V / eta
/// + Z / eta^2) / eta, per theta node (`G4EmCorrections::UK`).
const UK: [f64; 20] = [
    1.9999, 2.0134, 2.0258, 2.0478, 2.0662, 2.0817, 2.0945, 2.0999, 2.1049, 2.1132, 2.1197, 2.1246,
    2.128, 2.1292, 2.1301, 2.131, 2.131, 2.13, 2.1283, 2.1271,
];

/// Second coefficient of the K-shell correction at large eta (`G4EmCorrections::VK`).
const VK: [f64; 20] = [
    8.341, 8.3373, 8.334, 8.3287, 8.3247, 8.3219, 8.3201, 8.3194, 8.3191, 8.3188, 8.3191, 8.3199,
    8.3211, 8.3218, 8.3226, 8.3244, 8.3264, 8.3285, 8.3308, 8.332,
];

/// Slope S of the asymptotic K-shell stopping number S ln(eta) + T per theta
/// node (`SK` of `G4EmCorrections::Initialise`). The shell correction is the
/// asymptotic stopping number minus the tabulated one.
const SK: [f64; 20] = [
    1.9477, 1.9232, 1.8996, 1.855, 1.8137, 1.7754, 1.7396, 1.7223, 1.7063, 1.6752, 1.6461, 1.6189,
    1.5933, 1.5811, 1.5693, 1.5467, 1.5254, 1.5053, 1.4863, 1.4772,
];

/// Constant T of the asymptotic K-shell stopping number (`TK`).
const TK: [f64; 20] = [
    2.5222, 2.5125, 2.5026, 2.4821, 2.4608, 2.4388, 2.4163, 2.4044, 2.3933, 2.3701, 2.3466, 2.3229,
    2.2992, 2.2872, 2.2753, 2.2515, 2.2277, 2.204, 2.1804, 2.1686,
];

/// Leading coefficient of the L-shell correction at large eta, C = (U + V /
/// eta) / eta, per theta node (`G4EmCorrections::UL`).
const UL: [f64; 26] = [
    0.1215, 0.5265, 0.8411, 1.0878, 1.2828, 1.4379, 1.5032, 1.5617, 1.6608, 1.7401, 1.8036, 1.8543,
    1.8756, 1.8945, 1.9262, 1.9508, 1.9696, 1.9836, 1.989, 1.9935, 2.0001, 2.0039, 2.0053, 2.0049,
    2.004, 2.0028,
];

/// Slope S of the asymptotic L-shell stopping number per theta node (`SL`).
const SL: [f64; 26] = [
    15.3343, 13.9389, 12.7909, 11.8343, 11.0283, 10.3424, 10.0371, 9.7537, 9.2443, 8.8005, 8.4114,
    8.0683, 7.9117, 7.7641, 7.4931, 7.2506, 7.0327, 6.8362, 6.7452, 6.6584, 6.4969, 6.3498, 6.2154,
    6.0923, 6.0345, 5.9792,
];

/// Constant T of the asymptotic L-shell stopping number (`TL`).
const TL: [f64; 26] = [
    35.0669, 33.4344, 32.0073, 30.7466, 29.6226, 28.6128, 28.1449, 27.6991, 26.8674, 26.1061,
    25.4058, 24.7587, 24.4531, 24.1583, 23.5992, 23.0771, 22.588, 22.1285, 21.909, 21.6958,
    21.2872, 20.9006, 20.5341, 20.1859, 20.0183, 19.8546,
];

/// Screening constant subtracted from Z for the L-shell effective charge,
/// indexed by Z; the Z = 10 value serves all heavier elements
/// (`G4EmCorrections::ZD`).
const ZD: [f64; 11] = [
    0.0, 0.0, 0.0, 1.72, 2.09, 2.48, 2.82, 3.16, 3.53, 3.84, 4.15,
];

/// Factors that scale eta to describe the M shell with the L-shell function,
/// for Z = 11 to 63; heavier elements use the last value (`HM` of
/// `G4EmCorrections::ShellCorrection`).
const HM: [f64; 53] = [
    12.0, 12.0, 12.0, 12.0, 11.9, 11.7, 11.5, 11.2, 10.8, 10.4, 10.0, 9.51, 8.97, 8.52, 8.03, 7.46,
    6.95, 6.53, 6.18, 5.87, 5.61, 5.39, 5.19, 5.01, 4.86, 4.72, 4.62, 4.53, 4.44, 4.38, 4.32, 4.26,
    4.2, 4.15, 4.1, 4.04, 4.0, 3.95, 3.93, 3.91, 3.9, 3.89, 3.89, 3.88, 3.88, 3.88, 3.88, 3.88,
    3.89, 3.89, 3.9, 3.92, 3.93,
];

/// The same for the N shell, for Z = 33 to 63 (`HN`). The values are as in
/// Geant4, including the 18.4 that breaks the trend at Z = 57.
const HN: [f64; 31] = [
    75.5, 61.9, 52.2, 45.1, 39.6, 35.4, 31.9, 29.1, 27.2, 25.8, 24.5, 23.6, 22.7, 22.0, 21.4, 20.9,
    20.5, 20.2, 19.9, 19.7, 19.5, 19.3, 19.2, 19.1, 18.4, 18.8, 18.7, 18.6, 18.5, 18.4, 18.2,
];

/// Atomic numbers at which the K-shell theta is tabulated (`xzk` of
/// `G4EmCorrections::Initialise`).
const THETA_K_Z: [f64; 34] = [
    11.7711, 13.3669, 15.5762, 17.1715, 18.7667, 20.8523, 23.0606, 24.901, 26.9861, 29.4394, 31.77,
    34.3457, 37.4119, 40.3555, 42.3177, 44.7705, 47.2234, 50.78, 53.8458, 56.4214, 58.3834,
    60.9586, 63.6567, 66.5998, 68.807, 71.8728, 74.5706, 77.3911, 81.8056, 85.7297, 89.8988,
    93.4549, 96.2753, 99.709,
];

/// K-shell theta at [`THETA_K_Z`] (`yzk`), used for Z > 11.
const THETA_K_VALUE: [f64; 34] = [
    0.70663, 0.72033, 0.73651, 0.74647, 0.75518, 0.76388, 0.77258, 0.78129, 0.78625, 0.7937,
    0.79991, 0.80611, 0.8123, 0.8185, 0.82097, 0.82467, 0.82838, 0.83457, 0.83702, 0.84198, 0.8432,
    0.84565, 0.84936, 0.85181, 0.85303, 0.85548, 0.85794, 0.8604, 0.86283, 0.86527, 0.86646,
    0.86891, 0.87011, 0.87381,
];

/// Atomic numbers at which the L-shell theta is tabulated (`xzl`).
const THETA_L_Z: [f64; 36] = [
    15.5102, 16.7347, 17.9592, 19.551, 21.0204, 22.6122, 24.9388, 27.3878, 29.5918, 31.3061,
    32.898, 34.4898, 36.2041, 38.4082, 40.3674, 42.5714, 44.898, 47.4694, 49.9184, 52.7347,
    55.9184, 59.3469, 61.9184, 64.6122, 67.4286, 71.4694, 75.2653, 78.3265, 81.2653, 85.551,
    88.7347, 91.551, 94.2449, 96.449, 98.4082, 99.7551,
];

/// L-shell theta at [`THETA_L_Z`] (`yzl`), used for Z > 15.
const THETA_L_VALUE: [f64; 36] = [
    0.29875, 0.31746, 0.33368, 0.35239, 0.36985, 0.38732, 0.41102, 0.43472, 0.45343, 0.4659,
    0.47713, 0.4896, 0.50083, 0.51331, 0.52328, 0.53077, 0.54075, 0.54823, 0.55572, 0.56445,
    0.57193, 0.58191, 0.5869, 0.59189, 0.60062, 0.60686, 0.61435, 0.61809, 0.62183, 0.62931,
    0.6343, 0.6368, 0.64054, 0.64304, 0.64428, 0.64678,
];

/// K-shell stopping number: eta in the first column, then theta from 0.95
/// down to 0.80 (`bk1` of `G4EmCorrections::Initialise`).
#[allow(
    clippy::approx_constant,
    reason = "tabulated data that happens to be close to a mathematical constant"
)]
const BK1: [[f64; 11]; 29] = [
    [
        0.005,
        1.34782e-08,
        1.46132e-08,
        1.72179e-08,
        2.03521e-08,
        2.4137e-08,
        2.87247e-08,
        3.13778e-08,
        3.43072e-08,
        4.11274e-08,
        4.94946e-08,
    ],
    [
        0.007,
        6.87555e-08,
        7.44373e-08,
        8.74397e-08,
        1.03022e-07,
        1.2176e-07,
        1.4437e-07,
        1.57398e-07,
        1.71747e-07,
        2.05023e-07,
        2.4562e-07,
    ],
    [
        0.01,
        3.78413e-07,
        4.08831e-07,
        4.78154e-07,
        5.6076e-07,
        6.59478e-07,
        7.77847e-07,
        8.45709e-07,
        9.20187e-07,
        1.09192e-06,
        1.29981e-06,
    ],
    [
        0.015,
        2.532e-06,
        2.72664e-06,
        3.16738e-06,
        3.68791e-06,
        4.30423e-06,
        5.03578e-06,
        5.452e-06,
        5.90633e-06,
        6.94501e-06,
        8.18757e-06,
    ],
    [
        0.02,
        9.43891e-06,
        1.01339e-05,
        1.16984e-05,
        1.35313e-05,
        1.56829e-05,
        1.82138e-05,
        1.96439e-05,
        2.11973e-05,
        2.47216e-05,
        2.88935e-05,
    ],
    [
        0.03,
        5.67088e-05,
        6.05576e-05,
        6.91311e-05,
        7.90324e-05,
        9.04832e-05,
        0.000103744,
        0.000111147,
        0.000119122,
        0.00013698,
        0.000157744,
    ],
    [
        0.04,
        0.000191576,
        0.000203626,
        0.00023023,
        0.000260584,
        0.000295248,
        0.00033487,
        0.000356771,
        0.0003802,
        0.000432104,
        0.000491584,
    ],
    [
        0.05,
        0.000474226,
        0.000502006,
        0.000562872,
        0.000631597,
        0.000709244,
        0.000797023,
        0.000845134,
        0.00089641,
        0.00100867,
        0.0011359,
    ],
    [
        0.06,
        0.000967285,
        0.00102029,
        0.00113566,
        0.00126476,
        0.00146928,
        0.00157113,
        0.00165921,
        0.00175244,
        0.00195562,
        0.00218336,
    ],
    [
        0.08, 0.00281537, 0.002952, 0.00324599, 0.00357027, 0.00392793, 0.00432246, 0.00453473,
        0.00475768, 0.00523785, 0.00576765,
    ],
    [
        0.1, 0.00614216, 0.00640864, 0.0069775, 0.00759781, 0.00827424, 0.00901187, 0.00940534,
        0.00981623, 0.0106934, 0.0116498,
    ],
    [
        0.15, 0.0223096, 0.023079, 0.0246978, 0.02643, 0.0282832, 0.0302661, 0.031309, 0.0323878,
        0.034658, 0.0370873,
    ],
    [
        0.2, 0.0504022, 0.0518492, 0.0548682, 0.0580617, 0.0614403, 0.0650152, 0.0668798,
        0.0687981, 0.072802, 0.0770407,
    ],
    [
        0.3, 0.138018, 0.141026, 0.147244, 0.153743, 0.160536, 0.167641, 0.171315, 0.175074,
        0.182852, 0.190997,
    ],
    [
        0.4, 0.256001, 0.260576, 0.269992, 0.279776, 0.289946, 0.300525, 0.305974, 0.311533,
        0.322994, 0.334935,
    ],
    [
        0.5, 0.392181, 0.398213, 0.410597, 0.423427, 0.436726, 0.450519, 0.45761, 0.464834, 0.4797,
        0.495148,
    ],
    [
        0.6, 0.537913, 0.545268, 0.56035, 0.575948, 0.592092, 0.608811, 0.617396, 0.626136,
        0.644104, 0.662752,
    ],
    [
        0.7, 0.68747, 0.696021, 0.713543, 0.73165, 0.750373, 0.769748, 0.779591, 0.789811,
        0.810602, 0.832167,
    ],
    [
        0.8, 0.837159, 0.84679, 0.866525, 0.88691, 0.907979, 0.929772, 0.940953, 0.952331,
        0.975701, 0.999934,
    ],
    [
        1.0, 1.1285, 1.14002, 1.16362, 1.18799, 1.21317, 1.23921, 1.25257, 1.26616, 1.29408,
        1.32303,
    ],
    [
        1.2, 1.40232, 1.41545, 1.44232, 1.47007, 1.49875, 1.52842, 1.54364, 1.55913, 1.59095,
        1.62396,
    ],
    [
        1.4, 1.65584, 1.67034, 1.70004, 1.73072, 1.76244, 1.79526, 1.8121, 1.82925, 1.86448,
        1.90104,
    ],
    [
        1.5, 1.77496, 1.79009, 1.82107, 1.85307, 1.88617, 1.92042, 1.938, 1.9559, 1.99269, 2.03087,
    ],
    [
        1.7, 1.99863, 2.0149, 2.04822, 2.08265, 2.11827, 2.15555, 2.17409, 2.19337, 2.23302,
        2.27419,
    ],
    [
        2.0, 2.29325, 2.311, 2.34738, 2.38501, 2.42395, 2.46429, 2.48401, 2.50612, 2.54955, 2.59468,
    ],
    [
        3.0, 3.08887, 3.11036, 3.15445, 3.20013, 3.24748, 3.29664, 3.32192, 3.3477, 3.40081,
        3.45611,
    ],
    [
        5.0, 4.07599, 4.10219, 4.15606, 4.21199, 4.2701, 4.33056, 4.36172, 4.39353, 4.45918,
        4.52772,
    ],
    [
        7.0, 4.69647, 4.72577, 4.78608, 4.84877, 4.91402, 4.982, 5.01707, 5.0529, 5.12695, 5.20436,
    ],
    [
        10.0, 5.3259, 5.35848, 5.4256, 5.49547, 5.5683, 5.64429, 5.68353, 5.72366, 5.80666, 5.89359,
    ],
];

/// K-shell stopping number for theta from 0.78 down to 0.64 (`bk2`).
const BK2: [[f64; 11]; 29] = [
    [
        0.005,
        5.9804e-08,
        7.25636e-08,
        8.00602e-08,
        8.84294e-08,
        1.08253e-07,
        1.33148e-07,
        1.64573e-07,
        2.04459e-07,
        2.28346e-07,
        2.5537e-07,
    ],
    [
        0.007,
        2.95345e-07,
        3.56497e-07,
        3.92247e-07,
        4.32017e-07,
        5.25688e-07,
        6.42391e-07,
        7.88464e-07,
        9.72171e-07,
        1.0814e-06,
        1.20435e-06,
    ],
    [
        0.01,
        1.55232e-06,
        1.86011e-06,
        2.03881e-06,
        2.23662e-06,
        2.69889e-06,
        3.2686e-06,
        3.2686e-06,
        4.84882e-06,
        5.36428e-06,
        5.94048e-06,
    ],
    [
        0.015,
        9.67802e-06,
        1.14707e-05,
        1.25008e-05,
        1.36329e-05,
        1.6248e-05,
        1.942e-05,
        2.32783e-05,
        2.7985e-05,
        3.07181e-05,
        3.37432e-05,
    ],
    [
        0.02,
        3.38425e-05,
        3.97259e-05,
        4.30763e-05,
        4.67351e-05,
        5.51033e-05,
        6.51154e-05,
        7.71154e-05,
        9.15431e-05,
        9.98212e-05,
        0.000108909,
    ],
    [
        0.03,
        0.00018192,
        0.000210106,
        0.000225918,
        0.000243007,
        0.00028146,
        0.000326458,
        0.000379175,
        0.000441006,
        0.000475845,
        0.000513606,
    ],
    [
        0.04,
        0.000559802,
        0.000638103,
        0.000681511,
        0.000728042,
        0.000831425,
        0.000950341,
        0.00108721,
        0.00124485,
        0.00133245,
        0.0014265,
    ],
    [
        0.05, 0.00128002, 0.00144336, 0.00153305, 0.00162855, 0.00183861, 0.00207396, 0.0023475,
        0.00265469, 0.00282358, 0.00300358,
    ],
    [
        0.06, 0.00242872, 0.0027251, 0.00288111, 0.00304636, 0.00340681, 0.00381132, 0.00426536,
        0.00477507, 0.00505294, 0.00534739,
    ],
    [
        0.08, 0.00635222, 0.0069973, 0.00734446, 0.00770916, 0.00849478, 0.00936187, 0.0103189,
        0.0113754, 0.0119441, 0.0125417,
    ],
    [
        0.1, 0.0126929, 0.0138803, 0.0144371, 0.0150707, 0.0164235, 0.0178989, 0.0195083, 0.021264,
        0.0222009, 0.0231795,
    ],
    [
        0.15, 0.0396872, 0.0424699, 0.043934, 0.0454488, 0.0486383, 0.0520542, 0.0557135, 0.059635,
        0.0617003, 0.0638389,
    ],
    [
        0.2, 0.081529, 0.086283, 0.088765, 0.09132, 0.0966589, 0.10232, 0.108326, 0.114701,
        0.118035, 0.121472,
    ],
    [
        0.3, 0.199528, 0.208471, 0.213103, 0.217848, 0.227689, 0.238022, 0.248882, 0.260304,
        0.266239, 0.272329,
    ],
    [
        0.4, 0.347383, 0.360369, 0.367073, 0.373925, 0.388089, 0.4029, 0.418404, 0.434647,
        0.443063, 0.451685,
    ],
    [
        0.5, 0.511214, 0.527935, 0.536554, 0.545354, 0.563515, 0.58247, 0.602273, 0.622986,
        0.633705, 0.644677,
    ],
    [
        0.6, 0.682122, 0.70226, 0.712631, 0.723214, 0.745041, 0.7678, 0.791559, 0.816391, 0.829235,
        0.84238,
    ],
    [
        0.7, 0.854544, 0.877814, 0.889791, 0.902008, 0.927198, 0.953454, 0.980856, 1.00949, 1.0243,
        1.03945,
    ],
    [
        0.8, 1.02508, 1.05121, 1.06466, 1.07838, 1.10667, 1.13615, 1.16692, 1.19907, 1.2157,
        1.23272,
    ],
    [
        1.0, 1.35307, 1.38429, 1.40036, 1.41676, 1.45057, 1.48582, 1.52263, 1.56111, 1.58102,
        1.6014,
    ],
    [
        1.2, 1.65823, 1.69385, 1.7122, 1.73092, 1.76954, 1.80983, 1.85192, 1.89596, 1.91876,
        1.94211,
    ],
    [
        1.4, 1.93902, 1.97852, 1.99887, 2.01964, 2.06251, 2.10727, 2.15406, 2.20304, 2.22842,
        2.25442,
    ],
    [
        1.5, 2.07055, 2.11182, 2.13309, 2.1548, 2.19963, 2.24644, 2.29539, 2.34666, 2.37323,
        2.40045,
    ],
    [
        1.7, 2.317, 2.36154, 2.38451, 2.40798, 2.45641, 2.50703, 2.56, 2.61552, 2.6443, 2.67381,
    ],
    [
        2.0, 2.64162, 2.69053, 2.71576, 2.74154, 2.79481, 2.85052, 2.90887, 2.97009, 3.00185,
        3.03442,
    ],
    [
        3.0, 3.51376, 3.57394, 3.60503, 3.63684, 3.70268, 3.7717, 3.84418, 3.9204, 3.96003, 4.00073,
    ],
    [
        5.0, 4.59935, 4.67433, 4.71316, 4.75293, 4.83543, 4.92217, 5.01353, 5.10992, 5.16014,
        5.21181,
    ],
    [
        7.0, 5.28542, 5.3704, 5.41445, 5.45962, 5.55344, 5.65226, 5.79496, 5.90517, 5.96269,
        6.02191,
    ],
    [
        10.0, 5.98474, 6.08046, 6.13015, 6.18112, 6.28715, 6.39903, 6.51728, 6.64249, 6.70792,
        6.77535,
    ],
];

/// First part of the L-shell stopping number: eta in the first column, then
/// theta from 0.66 down to 0.54 (`bls1`). The L-shell stopping number is this
/// part plus three times the second part (`bll1` to `bll3`).
#[allow(
    clippy::approx_constant,
    reason = "tabulated data that happens to be close to a mathematical constant"
)]
const BLS1: [[f64; 10]; 28] = [
    [
        0.005, 0.00024111, 0.00025612, 0.00027202, 0.00030658, 0.00034511, 0.00038795, 0.00043542,
        0.000461, 0.00048786,
    ],
    [
        0.007, 0.00063947, 0.00067058, 0.00070295, 0.00077167, 0.00084592, 0.00092605, 0.0010125,
        0.0010583, 0.0011058,
    ],
    [
        0.01, 0.0015469, 0.0016036, 0.0016622, 0.0017856, 0.0019181, 0.0021615, 0.0023178,
        0.0024019, 0.0024904,
    ],
    [
        0.015, 0.0037221, 0.0038404, 0.003965, 0.0042354, 0.0045396, 0.0048853, 0.005282,
        0.0055031, 0.0057414,
    ],
    [
        0.02, 0.0069449, 0.007191, 0.0074535, 0.0080336, 0.0086984, 0.0094638, 0.010348, 0.010841,
        0.011372,
    ],
    [
        0.03, 0.017411, 0.01818, 0.018997, 0.020784, 0.022797, 0.025066, 0.027622, 0.02902,
        0.030503,
    ],
    [
        0.04, 0.038474, 0.040056, 0.041718, 0.0453, 0.049254, 0.053619, 0.058436, 0.061028,
        0.063752,
    ],
    [
        0.05, 0.067371, 0.069928, 0.072596, 0.078282, 0.08447, 0.091206, 0.098538, 0.10244, 0.10652,
    ],
    [
        0.06, 0.10418, 0.10778, 0.11152, 0.11943, 0.12796, 0.13715, 0.14706, 0.15231, 0.15776,
    ],
    [
        0.08, 0.19647, 0.20217, 0.20805, 0.22038, 0.23351, 0.24751, 0.26244, 0.27027, 0.27837,
    ],
    [
        0.1, 0.30594, 0.31361, 0.3215, 0.33796, 0.35537, 0.37381, 0.39336, 0.40357, 0.4141,
    ],
    [
        0.15, 0.61411, 0.62597, 0.63811, 0.6633, 0.68974, 0.71753, 0.74678, 0.76199, 0.77761,
    ],
    [
        0.2, 0.931, 0.95614, 0.97162, 1.0037, 1.0372, 1.0723, 1.1092, 1.1284, 1.148,
    ],
    [
        0.3, 1.5172, 1.5372, 1.5576, 1.5998, 1.6438, 1.6899, 1.7382, 1.7632, 1.7889,
    ],
    [
        0.4, 2.0173, 2.0408, 2.0647, 2.1142, 2.1659, 2.2199, 2.2765, 2.3059, 2.336,
    ],
    [
        0.5, 2.3932, 2.4193, 2.446, 2.5011, 2.5587, 2.619, 2.6821, 2.7148, 2.7484,
    ],
    [
        0.6, 2.7091, 2.7374, 2.7663, 2.826, 2.8884, 2.9538, 3.0222, 3.0577, 3.0941,
    ],
    [
        0.7, 2.9742, 3.0044, 3.0352, 3.0988, 3.1652, 3.2349, 3.3079, 3.3457, 3.3845,
    ],
    [
        0.8, 3.2222, 3.2539, 3.2863, 3.3532, 3.4232, 3.4965, 3.5734, 3.6133, 3.6542,
    ],
    [
        1.0, 3.669, 3.7033, 3.7384, 3.8108, 3.8866, 3.9661, 4.0495, 4.0928, 4.1371,
    ],
    [
        1.2, 3.9819, 4.0183, 4.0555, 4.1324, 4.213, 4.2974, 4.3861, 4.4321, 4.4794,
    ],
    [
        1.4, 4.2745, 4.3127, 4.3517, 4.4324, 4.517, 4.6056, 4.6988, 4.7471, 4.7968,
    ],
    [
        1.5, 4.4047, 4.4436, 4.4834, 4.5658, 4.6521, 4.7426, 4.8378, 4.8872, 4.9379,
    ],
    [
        1.7, 4.6383, 4.6787, 4.72, 4.8054, 4.8949, 4.9888, 5.0876, 5.1388, 5.1915,
    ],
    [
        2.0, 4.9369, 4.9791, 5.0223, 5.1116, 5.2053, 5.3036, 5.407, 5.4607, 5.5159,
    ],
    [
        3.0, 5.6514, 5.6981, 5.7459, 5.845, 5.9489, 6.0581, 6.173, 6.2328, 6.2943,
    ],
    [
        5.0, 6.4665, 6.5189, 6.5724, 6.6835, 6.8003, 6.9231, 7.0525, 7.1199, 7.1892,
    ],
    [
        7.0, 6.8634, 6.9194, 6.9767, 7.0957, 7.2208, 7.3526, 7.4915, 7.5639, 7.6384,
    ],
];

/// First part of the L-shell stopping number for theta from 0.52 down to 0.38 (`bls2`).
const BLS2: [[f64; 10]; 28] = [
    [
        0.005, 0.00054561, 0.00060905, 0.00067863, 0.00075494, 0.00079587, 0.00083883, 0.0009316,
        0.0010352, 0.0011529,
    ],
    [
        0.007, 0.0012068, 0.001317, 0.0014377, 0.0015719, 0.0016451, 0.0017231, 0.0018969,
        0.0021009, 0.0023459,
    ],
    [
        0.01, 0.0026832, 0.0029017, 0.0031534, 0.0034479, 0.0036149, 0.0037976, 0.0042187,
        0.004732, 0.0053636,
    ],
    [
        0.015, 0.0062775, 0.0069077, 0.0076525, 0.08537, 0.0090407, 0.009591, 0.01085, 0.012358,
        0.014165,
    ],
    [
        0.02, 0.012561, 0.013943, 0.015553, 0.017327, 0.018478, 0.019612, 0.02216, 0.02513,
        0.028594,
    ],
    [
        0.03, 0.03375, 0.03747, 0.041528, 0.04617, 0.048708, 0.051401, 0.057297, 0.063943, 0.071441,
    ],
    [
        0.04, 0.069619, 0.076098, 0.083249, 0.09115, 0.095406, 0.099881, 0.10954, 0.12023, 0.13208,
    ],
    [
        0.05, 0.11522, 0.1247, 0.13504, 0.14632, 0.15234, 0.15864, 0.17211, 0.18686, 0.20304,
    ],
    [
        0.06, 0.16931, 0.18179, 0.1953, 0.20991, 0.21767, 0.22576, 0.24295, 0.26165, 0.28201,
    ],
    [
        0.08, 0.2954, 0.31361, 0.33312, 0.35403, 0.36506, 0.3765, 0.40067, 0.42673, 0.45488,
    ],
    [
        0.1, 0.43613, 0.45956, 0.4852, 0.51115, 0.52514, 0.53961, 0.57008, 0.60277, 0.63793,
    ],
    [
        0.15, 0.81014, 0.84453, 0.88093, 0.91954, 0.93973, 0.96056, 1.0043, 1.0509, 1.1008,
    ],
    [
        0.2, 1.1888, 1.2319, 1.2774, 1.3255, 1.3506, 1.3765, 1.4308, 1.4886, 1.5504,
    ],
    [
        0.3, 1.8422, 1.8983, 1.9575, 2.0201, 2.0528, 2.0864, 2.1569, 2.2319, 2.312,
    ],
    [
        0.4, 2.3984, 2.4642, 2.5336, 2.607, 2.6452, 2.6847, 2.7674, 2.8554, 2.9494,
    ],
    [
        0.5, 2.8181, 2.8915, 2.969, 3.0509, 3.0937, 3.1378, 3.2301, 3.3285, 3.4337,
    ],
    [
        0.6, 3.1698, 3.2494, 3.3336, 3.4226, 3.4691, 3.5171, 3.6175, 3.7246, 3.8391,
    ],
    [
        0.7, 3.4652, 3.5502, 3.64, 3.7351, 3.7848, 3.836, 3.9433, 4.0578, 4.1804,
    ],
    [
        0.8, 3.7392, 3.8289, 3.9236, 4.0239, 4.0764, 4.1304, 4.2438, 4.3648, 4.4944,
    ],
    [
        1.0, 4.2295, 4.3269, 4.4299, 4.5391, 4.5962, 4.6551, 4.7786, 4.9106, 5.052,
    ],
    [
        1.2, 4.5777, 4.6814, 4.7912, 4.9076, 4.9685, 5.0314, 5.1633, 5.3043, 5.4555,
    ],
    [
        1.4, 4.9001, 5.0092, 5.1247, 5.2473, 5.3114, 5.3776, 5.5166, 5.6653, 5.8249,
    ],
    [
        1.5, 5.0434, 5.155, 5.2731, 5.3984, 5.464, 5.5317, 5.6739, 5.826, 5.9893,
    ],
    [
        1.7, 5.3011, 5.417, 5.5398, 5.6701, 5.7373, 5.8088, 5.9568, 6.1152, 6.2853,
    ],
    [
        2.0, 5.6308, 5.7523, 5.8811, 6.0174, 6.0896, 6.1636, 6.3192, 6.4857, 6.6647,
    ],
    [
        3.0, 6.4224, 6.558, 6.7019, 6.8549, 6.9351, 7.018, 7.1925, 7.3795, 7.5808,
    ],
    [
        5.0, 7.3338, 7.4872, 7.65, 7.8235, 7.9146, 8.0087, 8.2071, 8.42, 8.6496,
    ],
    [
        7.0, 7.7938, 7.9588, 8.1342, 8.3211, 8.4193, 8.5209, 8.735, 8.9651, 9.2133,
    ],
];

/// First part of the L-shell stopping number for theta from 0.36 down to 0.24 (`bls3`).
const BLS3: [[f64; 9]; 28] = [
    [
        0.005, 0.0012895, 0.001367, 0.0014524, 0.0016524, 0.0019078, 0.0022414, 0.0026889,
        0.0033006,
    ],
    [
        0.007, 0.0026467, 0.0028242, 0.0030238, 0.0035045, 0.004126, 0.0049376, 0.006005, 0.0074152,
    ],
    [
        0.01, 0.0061472, 0.0066086, 0.0071246, 0.0083491, 0.0098871, 0.011822, 0.014261, 0.017335,
    ],
    [
        0.015, 0.0163316, 0.017572, 0.018932, 0.022053, 0.025803, 0.030308, 0.035728, 0.042258,
    ],
    [
        0.02, 0.032634, 0.0349, 0.037348, 0.04285, 0.049278, 0.056798, 0.06561, 0.075963,
    ],
    [
        0.03, 0.079907, 0.084544, 0.089486, 0.10032, 0.1126, 0.12656, 0.14248, 0.16071,
    ],
    [
        0.04, 0.14523, 0.15237, 0.15985, 0.17614, 0.19434, 0.21473, 0.23766, 0.26357,
    ],
    [
        0.05, 0.22082, 0.23036, 0.24038, 0.26199, 0.2859, 0.31248, 0.34212, 0.37536,
    ],
    [
        0.06, 0.30423, 0.31611, 0.32854, 0.35522, 0.38459, 0.41704, 0.45306, 0.49326,
    ],
    [
        0.08, 0.48536, 0.50156, 0.51846, 0.55453, 0.59397, 0.63728, 0.68507, 0.7381,
    ],
    [
        0.1, 0.67586, 0.69596, 0.71688, 0.76141, 0.80992, 0.86301, 0.92142, 0.98604,
    ],
    [
        0.15, 1.1544, 1.1828, 1.2122, 1.2746, 1.3424, 1.4163, 1.4974, 1.5868,
    ],
    [
        0.2, 1.6167, 1.6517, 1.688, 1.765, 1.8484, 1.9394, 2.039, 2.1489,
    ],
    [
        0.3, 2.3979, 2.4432, 2.4902, 2.5899, 2.698, 2.8159, 2.9451, 3.0876,
    ],
    [
        0.4, 3.0502, 3.1034, 3.1586, 3.2758, 3.403, 3.5416, 3.6938, 3.862,
    ],
    [
        0.5, 3.5466, 3.6062, 3.6681, 3.7994, 3.9421, 4.0978, 4.2688, 4.458,
    ],
    [
        0.6, 3.962, 4.027, 4.0945, 4.2378, 4.3935, 4.5636, 4.7506, 4.9576,
    ],
    [
        0.7, 4.302, 4.3715, 4.4438, 4.5974, 4.7644, 4.947, 5.1478, 5.3703,
    ],
    [
        0.8, 4.6336, 4.7072, 4.7837, 4.9463, 5.1233, 5.3169, 5.53, 5.7661,
    ],
    [
        1.0, 5.2041, 5.2845, 5.3682, 5.5462, 5.74, 5.9523, 6.1863, 6.4458,
    ],
    [
        1.2, 5.6182, 5.7044, 5.794, 5.9848, 6.1927, 6.4206, 6.6719, 6.951,
    ],
    [
        1.4, 5.9967, 6.0876, 6.1823, 6.3839, 6.6038, 6.8451, 7.1113, 7.4071,
    ],
    [
        1.5, 6.1652, 6.2583, 6.3553, 6.5618, 6.7871, 7.0344, 7.3073, 7.6107,
    ],
    [
        1.7, 6.4686, 6.5657, 6.6668, 6.8823, 7.1175, 7.3757, 7.6609, 7.9782,
    ],
    [
        2.0, 6.8577, 6.96, 7.0666, 7.2937, 7.5418, 7.8143, 8.1156, 8.451,
    ],
    [
        3.0, 7.7981, 7.9134, 8.0336, 8.2901, 8.5708, 8.8796, 9.2214, 9.6027,
    ],
    [
        5.0, 8.8978, 9.0297, 9.1673, 9.4612, 9.7834, 10.1384, 10.5323, 10.9722,
    ],
    [
        7.0, 9.4819, 9.6248, 9.7739, 10.0926, 10.4423, 10.8282, 11.2565, 11.7356,
    ],
];

/// Second part of the L-shell stopping number for theta from 0.66 down to 0.54 (`bll1`).
const BLL1: [[f64; 10]; 28] = [
    [
        0.005, 3.6324e-05, 4.0609e-05, 4.543e-05, 5.6969e-05, 7.1625e-05, 9.0279e-05, 0.00011407,
        0.00012834, 0.00014447,
    ],
    [
        0.007, 0.0001811, 0.00020001, 0.00022099, 0.00027006, 0.00033049, 0.00040498, 0.00049688,
        0.00055061, 0.00061032,
    ],
    [
        0.01, 0.00086524, 0.00094223, 0.0010262, 0.0012178, 0.0014459, 0.0017174, 0.0020405,
        0.0022245, 0.0024252,
    ],
    [
        0.015, 0.0042293, 0.0045314, 0.0048551, 0.0055731, 0.0063968, 0.0073414, 0.0084242,
        0.0090236, 0.0096652,
    ],
    [
        0.02, 0.011485, 0.012172, 0.0129, 0.014486, 0.016264, 0.018256, 0.020487, 0.021702,
        0.022989,
    ],
    [
        0.03, 0.039471, 0.04127, 0.043149, 0.047163, 0.051543, 0.056423, 0.06154, 0.064326,
        0.067237,
    ],
    [
        0.04, 0.084454, 0.087599, 0.09086, 0.097747, 0.10516, 0.11313, 0.12171, 0.12625, 0.13096,
    ],
    [
        0.05, 0.14339, 0.14795, 0.15266, 0.16253, 0.17306, 0.1843, 0.1963, 0.20261, 0.20924,
    ],
    [
        0.06, 0.21304, 0.21899, 0.22512, 0.23794, 0.25153, 0.26596, 0.2813, 0.28934, 0.29763,
    ],
    [
        0.08, 0.37382, 0.38241, 0.39122, 0.40955, 0.42888, 0.44928, 0.47086, 0.48212, 0.49371,
    ],
    [
        0.1, 0.55056, 0.56151, 0.57273, 0.59601, 0.62049, 0.64627, 0.67346, 0.68762, 0.70218,
    ],
    [
        0.15, 1.0066, 1.0224, 1.0386, 1.0721, 1.1073, 1.1443, 1.1832, 1.2035, 1.2243,
    ],
    [
        0.2, 1.4376, 1.4572, 1.4773, 1.5188, 1.5624, 1.6083, 1.6566, 1.6817, 1.7076,
    ],
    [
        0.3, 2.1712, 2.1964, 2.2223, 2.2758, 2.3322, 2.3915, 2.4542, 2.4869, 2.5205,
    ],
    [
        0.4, 2.75, 2.7793, 2.8094, 2.8719, 2.9377, 3.0072, 3.0807, 3.1192, 3.1587,
    ],
    [
        0.5, 3.2033, 3.2359, 3.2693, 3.3389, 3.4122, 3.4898, 3.5721, 3.6151, 3.6595,
    ],
    [
        0.6, 3.6038, 3.6391, 3.6753, 3.7506, 3.8303, 3.9146, 4.0042, 4.0511, 4.0995,
    ],
    [
        0.7, 3.9106, 3.9482, 3.9867, 4.067, 4.152, 4.2421, 4.338, 4.3882, 4.4401,
    ],
    [
        0.8, 4.179, 4.2185, 4.259, 4.3437, 4.4333, 4.5285, 4.6298, 4.683, 4.738,
    ],
    [
        1.0, 4.6344, 4.6772, 4.7212, 4.8131, 4.9106, 5.0144, 5.125, 5.1831, 5.2432,
    ],
    [
        1.2, 4.9787, 5.0242, 5.0711, 5.1689, 5.2729, 5.3837, 5.505, 5.5642, 5.6287,
    ],
    [
        1.4, 5.2688, 5.3166, 5.3658, 5.4687, 5.5782, 5.695, 5.8198, 5.8855, 5.9554,
    ],
    [
        1.5, 5.3966, 5.4454, 5.4957, 5.6009, 5.7128, 5.8323, 5.9601, 6.0274, 6.0972,
    ],
    [
        1.7, 5.6255, 5.6762, 5.7284, 5.8377, 5.9541, 6.0785, 6.2116, 6.2818, 6.3546,
    ],
    [
        2.0, 5.917, 5.9701, 6.0248, 6.1395, 6.2618, 6.3925, 6.5327, 6.6066, 6.6833,
    ],
    [
        3.0, 6.621, 6.6801, 6.7411, 6.8692, 7.0062, 7.1529, 7.3107, 7.3941, 7.4807,
    ],
    [
        5.0, 7.462, 7.5288, 7.5977, 7.7428, 7.8982, 8.0653, 8.2454, 8.3409, 8.4402,
    ],
    [
        7.0, 7.7362, 7.8079, 7.8821, 8.0383, 8.2061, 8.3866, 8.5816, 8.685, 8.7927,
    ],
];

/// Second part of the L-shell stopping number for theta from 0.52 down to 0.38 (`bll2`).
const BLL2: [[f64; 10]; 28] = [
    [
        0.005, 0.00018339, 0.0002333, 0.00029738, 0.00037977, 0.00042945, 0.00048582, 0.00062244,
        0.00079858, 0.0010258,
    ],
    [
        0.007, 0.00075042, 0.00092355, 0.0011375, 0.0014021, 0.001557, 0.0017292, 0.0021335,
        0.0026335, 0.0032515,
    ],
    [
        0.01, 0.0028829, 0.0034275, 0.0040758, 0.0048457, 0.0052839, 0.0057617, 0.0068504,
        0.0081442, 0.0096816,
    ],
    [
        0.015, 0.011087, 0.012716, 0.014581, 0.016717, 0.017898, 0.019163, 0.021964, 0.025173,
        0.028851,
    ],
    [
        0.02, 0.025786, 0.028922, 0.032435, 0.036371, 0.038514, 0.040784, 0.045733, 0.051288,
        0.057531,
    ],
    [
        0.03, 0.073461, 0.080264, 0.087705, 0.095852, 0.10021, 0.10478, 0.11458, 0.12535, 0.13721,
    ],
    [
        0.04, 0.14094, 0.15172, 0.16336, 0.17596, 0.18265, 0.18962, 0.20445, 0.22058, 0.23818,
    ],
    [
        0.05, 0.22289, 0.23762, 0.25344, 0.27045, 0.27944, 0.28877, 0.30855, 0.32995, 0.35318,
    ],
    [
        0.06, 0.31503, 0.33361, 0.35346, 0.37473, 0.38594, 0.39756, 0.42212, 0.44861, 0.47727,
    ],
    [
        0.08, 0.51793, 0.54368, 0.57109, 0.60032, 0.61569, 0.63159, 0.66512, 0.70119, 0.74012,
    ],
    [
        0.1, 0.73258, 0.76481, 0.79907, 0.83556, 0.85472, 0.87454, 0.9163, 0.96119, 1.0096,
    ],
    [
        0.15, 1.2677, 1.3137, 1.3626, 1.4147, 1.4421, 1.4703, 1.53, 1.5942, 1.6636,
    ],
    [
        0.2, 1.7615, 1.8188, 1.8797, 1.9446, 1.9788, 2.0142, 2.0889, 2.1694, 2.2567,
    ],
    [
        0.3, 2.5909, 2.6658, 2.7457, 2.8312, 2.8762, 2.9231, 3.0222, 3.1295, 3.2463,
    ],
    [
        0.4, 3.2417, 3.3302, 3.4249, 3.5266, 3.5803, 3.6361, 3.7546, 3.8835, 4.0242,
    ],
    [
        0.5, 3.7527, 3.8523, 3.9591, 4.0741, 4.135, 4.1983, 4.333, 4.4799, 4.6408,
    ],
    [
        0.6, 4.2013, 4.3103, 4.4274, 4.5537, 4.6206, 4.6904, 4.839, 5.0013, 5.1796,
    ],
    [
        0.7, 4.5493, 4.6664, 4.7925, 4.9286, 5.0009, 5.0762, 5.237, 5.4129, 5.6066,
    ],
    [
        0.8, 4.8537, 4.978, 5.1119, 5.2568, 5.3338, 5.4141, 5.5857, 5.7738, 5.9811,
    ],
    [
        1.0, 5.3701, 5.5066, 5.654, 5.8138, 5.8989, 5.9878, 6.178, 6.387, 6.6179,
    ],
    [
        1.2, 5.7648, 5.9114, 6.0701, 6.2424, 6.3343, 6.4303, 6.6361, 6.8626, 7.1137,
    ],
    [
        1.4, 6.0976, 6.253, 6.4214, 6.6044, 6.7021, 6.8043, 7.0237, 7.2655, 7.5338,
    ],
    [
        1.5, 6.2447, 6.4041, 6.5768, 6.7647, 6.865, 6.97, 7.1954, 7.4442, 7.7203,
    ],
    [
        1.7, 6.5087, 6.6752, 6.8558, 7.0526, 7.1578, 7.2679, 7.5045, 7.766, 8.0565,
    ],
    [
        2.0, 6.8458, 7.0218, 7.2129, 7.4213, 7.5328, 7.6496, 7.901, 8.1791, 8.4886,
    ],
    [
        3.0, 7.6647, 7.8644, 8.0819, 8.3189, 8.4475, 8.5814, 8.8702, 9.1908, 9.5488,
    ],
    [
        5.0, 8.6515, 8.8816, 9.133, 9.409, 9.5572, 9.7132, 10.0504, 10.4259, 10.8466,
    ],
    [
        7.0, 9.0221, 9.2724, 9.5464, 9.8477, 10.0099, 10.1805, 10.5499, 10.9622, 11.425,
    ],
];

/// Second part of the L-shell stopping number for theta from 0.36 down to 0.24 (`bll3`).
const BLL3: [[f64; 9]; 28] = [
    [
        0.005, 0.001319, 0.0014961, 0.0016974, 0.0021858, 0.0028163, 0.0036302, 0.0046814,
        0.0060395,
    ],
    [
        0.007, 0.0040158, 0.0044623, 0.0049592, 0.0061257, 0.0075675, 0.0093502, 0.011556, 0.01429,
    ],
    [
        0.01, 0.011509, 0.012548, 0.013681, 0.016263, 0.019336, 0.022999, 0.02737, 0.032603,
    ],
    [
        0.015, 0.03307, 0.035408, 0.037914, 0.043483, 0.049898, 0.057304, 0.065884, 0.075861,
    ],
    [
        0.02, 0.064555, 0.068394, 0.072472, 0.081413, 0.091539, 0.10304, 0.11617, 0.13121,
    ],
    [
        0.03, 0.1503, 0.15101, 0.15844, 0.17451, 0.19244, 0.21244, 0.23496, 0.26044,
    ],
    [
        0.04, 0.25743, 0.26774, 0.27855, 0.3018, 0.32751, 0.35608, 0.38803, 0.42401,
    ],
    [
        0.05, 0.37846, 0.39195, 0.40607, 0.43635, 0.46973, 0.50672, 0.54798, 0.59436,
    ],
    [
        0.06, 0.50839, 0.52497, 0.5423, 0.57943, 0.62028, 0.66549, 0.71589, 0.77252,
    ],
    [
        0.08, 0.7823, 0.80474, 0.82818, 0.87836, 0.93355, 0.99462, 1.0627, 1.1394,
    ],
    [
        0.1, 1.0621, 1.09, 1.1192, 1.1816, 1.2503, 1.3265, 1.4116, 1.5076,
    ],
    [
        0.15, 1.7389, 1.779, 1.821, 1.9112, 2.0108, 2.1217, 2.2462, 2.3876,
    ],
    [
        0.2, 2.3516, 2.4024, 2.4556, 2.5701, 2.6971, 2.8391, 2.9994, 3.1822,
    ],
    [
        0.3, 3.3741, 3.4427, 3.5148, 3.6706, 3.8445, 4.0404, 4.2631, 4.5193,
    ],
    [
        0.4, 4.1788, 4.262, 4.3496, 4.5398, 4.753, 4.9944, 5.2703, 5.5895,
    ],
    [
        0.5, 4.818, 4.9137, 5.0146, 5.2341, 5.4811, 5.7618, 6.084, 6.4583,
    ],
    [
        0.6, 5.3765, 5.483, 5.5954, 5.8406, 6.1173, 6.4326, 6.7958, 7.2191,
    ],
    [
        0.7, 5.8208, 5.9369, 6.0596, 6.3275, 6.6306, 6.9769, 7.3767, 7.844,
    ],
    [
        0.8, 6.2109, 6.3355, 6.4674, 6.7558, 7.0827, 7.457, 7.89, 8.3972,
    ],
    [
        1.0, 6.8747, 7.0142, 7.1621, 7.4861, 7.8546, 8.2778, 8.769, 9.3464,
    ],
    [
        1.2, 7.3933, 7.5454, 7.7068, 8.0612, 8.4652, 8.9302, 9.4713, 10.109,
    ],
    [
        1.4, 7.8331, 7.9967, 8.1694, 8.5502, 8.9851, 9.4866, 10.0713, 10.7619,
    ],
    [
        1.5, 8.0286, 8.1967, 8.3753, 8.7681, 9.2181, 9.7352, 10.3399, 11.0546,
    ],
    [
        1.7, 8.3813, 8.5585, 8.7469, 9.1618, 9.6367, 10.1856, 10.827, 11.5863,
    ],
    [
        2.0, 8.8352, 9.0245, 9.226, 9.6701, 10.1793, 10.7688, 11.459, 12.2775,
    ],
    [
        3.0, 9.9511, 10.1714, 10.4062, 10.9254, 11.5229, 12.2172, 13.0332, 14.0048,
    ],
    [
        5.0, 11.3211, 11.5818, 11.8601, 12.4771, 13.1898, 14.0213, 15.0024, 16.1752,
    ],
    [
        7.0, 11.948, 12.2357, 12.5432, 13.226, 14.0164, 14.9404, 16.033, 17.342,
    ],
];

/// The function of Ashley, Ritchie and Brandt for the Barkas correction as
/// (W, F) pairs (`fTable` of `G4EmCorrections::Initialise`).
const BARKAS_FUNCTION: [[f64; 2]; 47] = [
    [0.02, 21.5],
    [0.03, 20.0],
    [0.04, 18.0],
    [0.05, 15.6],
    [0.06, 15.0],
    [0.07, 14.0],
    [0.08, 13.5],
    [0.09, 13.0],
    [0.1, 12.2],
    [0.2, 9.25],
    [0.3, 7.0],
    [0.4, 6.0],
    [0.5, 4.5],
    [0.6, 3.5],
    [0.7, 3.0],
    [0.8, 2.5],
    [0.9, 2.0],
    [1.0, 1.7],
    [1.2, 1.2],
    [1.3, 1.0],
    [1.4, 0.86],
    [1.5, 0.7],
    [1.6, 0.61],
    [1.7, 0.52],
    [1.8, 0.5],
    [1.9, 0.43],
    [2.0, 0.42],
    [2.1, 0.3],
    [2.4, 0.2],
    [3.0, 0.13],
    [3.08, 0.1],
    [3.1, 0.09],
    [3.3, 0.08],
    [3.5, 0.07],
    [3.8, 0.06],
    [4.0, 0.051],
    [4.1, 0.04],
    [4.8, 0.03],
    [5.0, 0.024],
    [5.1, 0.02],
    [6.0, 0.013],
    [6.5, 0.01],
    [7.0, 0.009],
    [7.1, 0.008],
    [8.0, 0.006],
    [9.0, 0.0032],
    [10.0, 0.0025],
];

#[cfg(test)]
mod tests {
    use super::*;

    const AVOGADRO: f64 = 6.022_140_76e23;

    /// Energies (MeV) of the NIST PSTAR stopping powers below.
    const ENERGIES: [f64; 8] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0];
    /// Energies (MeV) of the NIST PSTAR ranges below.
    const RANGE_ENERGIES: [f64; 6] = [1.0, 3.0, 10.0, 30.0, 100.0, 200.0];

    /// (name, Z, standard atomic weight, tolerance at 1 and 2 MeV, tolerance
    /// from 5 MeV, PSTAR electronic stopping power in MeV cm2/g at
    /// [`ENERGIES`]). Each tolerance is the worst deviation measured, quoted
    /// above the row, plus a margin of a tenth of it or 0.1 %.
    type ElementReference = (&'static str, u32, f64, f64, f64, [f64; 8]);
    const PSTAR_ELEMENTS: [ElementReference; 12] = [
        // measured: +1.02 % at 1 and 2 MeV, +0.07 % from 5 MeV
        (
            "hydrogen",
            1,
            1.008,
            0.012,
            0.002,
            [676.4, 388.1, 182.3, 101.9, 56.75, 26.47, 15.29, 9.323],
        ),
        // measured: +2.16 % at 1 and 2 MeV, +0.34 % from 5 MeV
        (
            "carbon_amorphous",
            6,
            12.011,
            0.024,
            0.005,
            [226.1, 139.4, 70.1, 40.55, 23.17, 11.07, 6.486, 3.994],
        ),
        // measured: -0.76 % at 1 and 2 MeV, -0.16 % from 5 MeV
        (
            "oxygen",
            8,
            15.999,
            0.009,
            0.003,
            [216.1, 133.4, 67.57, 39.32, 22.57, 10.84, 6.365, 3.932],
        ),
        // measured: +2.32 % at 1 and 2 MeV, -0.50 % from 5 MeV
        (
            "aluminum",
            13,
            26.9815384,
            0.026,
            0.007,
            [171.9, 109.4, 56.91, 33.75, 19.68, 9.59, 5.676, 3.525],
        ),
        // measured: +0.50 % at 1 and 2 MeV, +0.43 % from 5 MeV
        (
            "iron",
            26,
            55.845,
            0.006,
            0.006,
            [131.1, 86.52, 46.96, 28.54, 16.97, 8.43, 5.041, 3.152],
        ),
        // measured: +2.08 % at 1 and 2 MeV, +0.27 % from 5 MeV
        (
            "copper",
            29,
            63.546,
            0.023,
            0.004,
            [118.3, 79.87, 44.16, 27.08, 16.19, 8.086, 4.85, 3.041],
        ),
        // measured: -0.70 % at 1 and 2 MeV, +0.52 % from 5 MeV
        (
            "silver",
            47,
            107.8682,
            0.008,
            0.007,
            [95.98, 64.05, 36.66, 23.04, 14.07, 7.16, 4.336, 2.736],
        ),
        // measured: -3.03 % at 1 and 2 MeV, -1.92 % from 5 MeV
        (
            "gadolinium",
            64,
            157.25,
            0.034,
            0.022,
            [78.26, 54.76, 31.97, 20.34, 12.54, 6.405, 3.88, 2.46],
        ),
        // measured: +4.10 % at 1 and 2 MeV, +3.28 % from 5 MeV
        (
            "tungsten",
            74,
            183.84,
            0.046,
            0.037,
            [63.5, 46.04, 27.95, 18.18, 11.4, 5.995, 3.697, 2.356],
        ),
        // measured: +0.99 % at 1 and 2 MeV, +1.19 % from 5 MeV
        (
            "gold",
            79,
            196.96657,
            0.011,
            0.014,
            [62.91, 45.58, 27.65, 17.98, 11.29, 5.904, 3.627, 2.315],
        ),
        // measured: -1.60 % at 1 and 2 MeV, -0.90 % from 5 MeV
        (
            "lead",
            82,
            207.2,
            0.018,
            0.010,
            [62.92, 45.34, 27.37, 17.78, 11.16, 5.804, 3.551, 2.27],
        ),
        // measured: +4.30 % at 1 and 2 MeV, -0.45 % from 5 MeV
        (
            "uranium",
            92,
            238.02891,
            0.048,
            0.006,
            [58.78, 42.73, 25.94, 16.89, 10.64, 5.562, 3.41, 2.182],
        ),
    ];

    /// Composition as (Z, weight fraction, standard atomic weight), the weight
    /// fractions being the ones NIST PSTAR lists.
    type Composition = [(u32, f64, f64)];
    const WATER: &Composition = &[(1, 0.111894, 1.008), (8, 0.888106, 15.999)];
    const ALUMINIUM_OXIDE: &Composition = &[(8, 0.470749, 15.999), (13, 0.529251, 26.9815384)];
    const ALUMINIUM: &Composition = &[(13, 1.0, 26.9815384)];
    const COPPER: &Composition = &[(29, 1.0, 63.546)];
    const TUNGSTEN: &Composition = &[(74, 1.0, 183.84)];
    const GOLD: &Composition = &[(79, 1.0, 196.96657)];

    /// (name, composition, tolerance, NIST PSTAR values at `N` energies).
    type MaterialReference<const N: usize> = (&'static str, &'static Composition, f64, [f64; N]);

    /// The mixture for one gram per cm3, so stopping powers come out per
    /// g/cm2 and ranges in g/cm2.
    fn atoms_per_gram(composition: &Composition) -> Vec<(u32, f64)> {
        composition
            .iter()
            .map(|&(z, weight_fraction, atomic_weight)| {
                (z, weight_fraction * AVOGADRO / atomic_weight)
            })
            .collect()
    }

    #[test]
    fn elements_agree_with_pstar() {
        for &(name, z, atomic_weight, tolerance_low, tolerance_high, reference) in &PSTAR_ELEMENTS {
            for (&energy, &expected) in ENERGIES.iter().zip(&reference) {
                let cross_section = proton_stopping_cross_section(z, energy * 1.0e6).unwrap();
                let mass_stopping_power = cross_section * AVOGADRO / atomic_weight * 1.0e-6;
                let tolerance = if energy < 3.0 {
                    tolerance_low
                } else {
                    tolerance_high
                };
                let deviation = mass_stopping_power / expected - 1.0;
                assert!(
                    deviation.abs() < tolerance,
                    "{name} at {energy} MeV: {mass_stopping_power} MeV cm2/g against PSTAR {expected}, deviation {deviation}"
                );
            }
        }
    }

    #[test]
    fn compounds_agree_with_pstar_by_additivity() {
        // PSTAR electronic stopping powers in MeV cm2/g at ENERGIES. The
        // deviations come from Bragg additivity with elemental mean
        // excitation energies: PSTAR uses 75 eV for liquid water and
        // 145.2 eV for aluminium oxide, additivity gives 69 and 127 eV.
        let references: [MaterialReference<8>; 2] = [
            // measured (%): +2.53 +1.56 +1.58 +1.47 +1.35 +1.23 +1.13 +1.06
            (
                "water_liquid",
                WATER,
                0.028,
                [260.6, 158.5, 79.06, 45.64, 26.05, 12.44, 7.286, 4.491],
            ),
            // measured (%): +6.00 +3.16 +2.84 +2.51 +2.36 +2.09 +1.94 +1.80
            (
                "aluminum_oxide",
                ALUMINIUM_OXIDE,
                0.066,
                [183.2, 116.0, 60.02, 35.41, 20.55, 9.973, 5.891, 3.656],
            ),
        ];
        for (name, composition, tolerance, reference) in references {
            let mixture = atoms_per_gram(composition);
            for (&energy, &expected) in ENERGIES.iter().zip(&reference) {
                let stopping_power =
                    proton_stopping_power(&mixture, energy * 1.0e6).unwrap() * 1.0e-6;
                let deviation = stopping_power / expected - 1.0;
                assert!(
                    deviation.abs() < tolerance,
                    "{name} at {energy} MeV: {stopping_power} MeV cm2/g against PSTAR {expected}, deviation {deviation}"
                );
            }
        }
    }

    #[test]
    fn ranges_agree_with_pstar() {
        // PSTAR CSDA ranges in g/cm2 at RANGE_ENERGIES. PSTAR integrates the
        // total stopping power, which includes the nuclear part; the tests
        // do not correct for that.
        let references: [MaterialReference<6>; 5] = [
            // measured (%): -0.88 +0.24 +0.46 +0.15 -0.05 -0.08
            (
                "aluminum",
                ALUMINIUM,
                0.010,
                [0.003945, 0.0221, 0.1705, 1.18, 10.01, 33.31],
            ),
            // measured (%): -0.24 -0.54 +0.03 +0.16 +0.08 -0.08
            (
                "copper",
                COPPER,
                0.007,
                [0.006373, 0.03127, 0.2199, 1.446, 11.85, 38.96],
            ),
            // measured (%): -1.69 -3.37 -2.97 -1.99 -0.61 -0.28
            (
                "tungsten",
                TUNGSTEN,
                0.038,
                [0.01217, 0.0553, 0.3462, 2.088, 15.96, 51.17],
            ),
            // measured (%): -0.51 -0.20 -0.83 -0.41 -0.10 -0.13
            (
                "gold",
                GOLD,
                0.010,
                [0.01247, 0.05603, 0.3501, 2.109, 16.22, 52.08],
            ),
            // measured (%): -4.74 -2.18 -1.53 -1.31 -1.14 -1.07
            (
                "water_liquid",
                WATER,
                0.053,
                [0.002458, 0.01499, 0.123, 0.8853, 7.718, 25.96],
            ),
        ];
        for (name, composition, tolerance, reference) in references {
            let mixture = atoms_per_gram(composition);
            for (&energy, &expected) in RANGE_ENERGIES.iter().zip(&reference) {
                let range = proton_csda_range(&mixture, energy * 1.0e6).unwrap();
                let deviation = range / expected - 1.0;
                assert!(
                    deviation.abs() < tolerance,
                    "{name} at {energy} MeV: {range} g/cm2 against PSTAR {expected}, deviation {deviation}"
                );
            }
        }
    }

    #[test]
    fn cross_sections_match_independent_implementation() {
        // (Z, energy in eV, cross section in eV cm2) from a separate Python
        // implementation of the same model that reads the tables from the
        // Geant4 sources. Covers the velocity proportional region, the ICRU 49
        // parametrisation, the blend and every branch of the shell and Barkas
        // corrections, so it pins the port of the tables and formulae.
        let references = [
            (1, 3000.0, 2.1638305105327464e-15),
            (6, 20000.0, 8.82982999301994e-15),
            (6, 100000.0, 1.431650772394066e-14),
            (13, 500000.0, 1.1529839122820971e-14),
            (29, 1300000.0, 1.0966825028649973e-14),
            (47, 1900000.0, 1.1717282841228092e-14),
            (3, 2500000.0, 1.4017991128923547e-15),
            (8, 4000000.0, 2.1227360119624708e-15),
            (13, 15000000.0, 1.1025339011977481e-15),
            (26, 30000000.0, 1.1538260363614613e-15),
            (47, 60000000.0, 1.1239552563890581e-15),
            (64, 100000000.0, 1.0150876990463174e-15),
            (79, 200000000.0, 7.588421790724673e-16),
            (92, 250000000.0, 7.616538095781884e-16),
            (57, 5000000.0, 7.780097467335686e-15),
            (61, 8000000.0, 5.889906345675102e-15),
            (1, 100000000.0, 2.561067100760099e-17),
            (2, 3000000.0, 8.071381173929463e-16),
            (10, 2000000.0, 3.939260103535697e-15),
            (15, 2200000.0, 5.166269830955715e-15),
            (16, 9000000.0, 1.9782807513973177e-15),
            (28, 40000000.0, 9.814677699706693e-16),
            (33, 2100000.0, 9.037472745609728e-15),
            (62, 3300000.0, 1.0414126679401444e-14),
            (63, 120000000.0, 8.838391862513144e-16),
        ];
        for (z, energy, expected) in references {
            let cross_section = proton_stopping_cross_section(z, energy).unwrap();
            assert!(
                (cross_section / expected - 1.0).abs() < 1.0e-10,
                "Z = {z} at {energy} eV: {cross_section} against {expected}"
            );
        }
    }

    #[test]
    fn cross_section_is_continuous_across_the_join() {
        for z in 1..=MAX_Z {
            for edge in [
                VELOCITY_PROPORTIONAL_LIMIT * EV_PER_KEV_PER_U,
                VELOCITY_PROPORTIONAL_LIMIT_CARBON * EV_PER_KEV_PER_U,
                JOIN_ENERGY,
                BLEND_END_ENERGY,
            ] {
                let below = proton_stopping_cross_section(z, edge * (1.0 - 1.0e-9)).unwrap();
                let above = proton_stopping_cross_section(z, edge * (1.0 + 1.0e-9)).unwrap();
                assert!(
                    (above / below - 1.0).abs() < 1.0e-6,
                    "Z = {z}: step from {below} to {above} at {edge} eV"
                );
            }
        }
    }

    #[test]
    fn cross_section_has_no_step_anywhere() {
        // The logarithmic slope of the cross section stays between 0.5 and
        // about -0.9, so 0.05 % steps in energy change it by less than
        // 0.05 %; a step of 0.1 % would be a discontinuity.
        let ratio: f64 = 1.0005;
        for z in [
            1, 2, 3, 6, 8, 13, 18, 26, 29, 36, 47, 57, 61, 64, 74, 79, 82, 92,
        ] {
            let mut energy = 1.0e3;
            let mut previous = proton_stopping_cross_section(z, energy).unwrap();
            while energy * ratio <= MAX_ENERGY {
                energy *= ratio;
                let current = proton_stopping_cross_section(z, energy).unwrap();
                assert!(current > 0.0);
                assert!(
                    (current / previous - 1.0).abs() < 1.0e-3,
                    "Z = {z}: step from {previous} to {current} at {energy} eV"
                );
                previous = current;
            }
        }
    }

    #[test]
    fn stopping_is_velocity_proportional_at_low_energy() {
        for z in [1, 6, 29, 92] {
            let high = proton_stopping_cross_section(z, 8.0e3).unwrap();
            let low = proton_stopping_cross_section(z, 2.0e3).unwrap();
            assert!((low / high - 0.5).abs() < 1.0e-12);
        }
    }

    #[test]
    fn stopping_power_adds_the_elements() {
        let energy = 7.0e6;
        let hydrogen = proton_stopping_cross_section(1, energy).unwrap();
        let oxygen = proton_stopping_cross_section(8, energy).unwrap();
        let mixture = [(1, 6.0e22), (8, 3.0e22)];
        let expected = 6.0e22 * hydrogen + 3.0e22 * oxygen;
        let stopping_power = proton_stopping_power(&mixture, energy).unwrap();
        assert!((stopping_power / expected - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn range_integral_is_converged() {
        // Measured: the range differs from an 8 times finer integration by
        // less than 2e-6; the requirement is 1e-4.
        for composition in [WATER, ALUMINIUM, GOLD] {
            let elements = atoms_per_gram(composition);
            let mixture = resolve_mixture(&elements).unwrap();
            for energy in [3.0e4, 4.0e5, 1.5e6, 7.0e6, 6.0e7, 2.5e8] {
                let range = proton_csda_range(&elements, energy).unwrap();
                let reference = csda_range(&mixture, energy, 8.0 * RANGE_PANELS_PER_DECADE);
                assert!(
                    (range / reference - 1.0).abs() < 1.0e-5,
                    "range {range} against {reference} at {energy} eV"
                );
            }
        }
    }

    #[test]
    fn range_is_analytic_in_the_velocity_proportional_region() {
        let elements = atoms_per_gram(COPPER);
        let energy = 5.0e3;
        let stopping_power = proton_stopping_power(&elements, energy).unwrap();
        let range = proton_csda_range(&elements, energy).unwrap();
        assert!((range * stopping_power / (2.0 * energy) - 1.0).abs() < 1.0e-14);
        // and the range grows with energy across the limit of that region
        let below = proton_csda_range(&elements, 1.0e4).unwrap();
        let above = proton_csda_range(&elements, 1.02e4).unwrap();
        assert!(above > below && above < 1.03 * below);
    }

    #[test]
    fn invalid_arguments_are_refused() {
        assert!(proton_stopping_cross_section(0, 1.0e6).is_err());
        assert!(proton_stopping_cross_section(93, 1.0e6).is_err());
        assert!(proton_stopping_cross_section(26, 0.0).is_err());
        assert!(proton_stopping_cross_section(26, -1.0).is_err());
        assert!(proton_stopping_cross_section(26, f64::NAN).is_err());
        assert!(proton_stopping_cross_section(26, f64::INFINITY).is_err());
        assert!(proton_stopping_cross_section(26, MAX_ENERGY).is_ok());
        let error = proton_stopping_cross_section(26, 2.6e8).unwrap_err();
        assert!(error.contains("250 MeV"), "{error}");

        assert!(proton_stopping_power(&[], 1.0e6).is_err());
        assert!(proton_stopping_power(&[(26, -1.0)], 1.0e6).is_err());
        assert!(proton_stopping_power(&[(26, f64::NAN)], 1.0e6).is_err());
        assert!(proton_stopping_power(&[(120, 1.0e22)], 1.0e6).is_err());
        assert!(proton_stopping_power(&[(26, 8.5e22)], 3.0e8).is_err());

        assert!(proton_csda_range(&[], 1.0e6).is_err());
        assert!(proton_csda_range(&[(26, 0.0)], 1.0e6).is_err());
        assert!(proton_csda_range(&[(26, 8.5e22)], 3.0e8).is_err());
        assert!(proton_csda_range(&[(26, 8.5e22)], 1.0e6).is_ok());
    }
}
