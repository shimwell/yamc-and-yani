//! A proton beam, as a flux-given irradiation takes one.
//!
//! The rate fold reads a multigroup spectrum, whatever the projectile. A
//! proton beam is seldom given as one: an accelerator states an energy. This
//! module turns the beam into the spectrum the atoms of a target see.
//!
//! # Thin and thick targets
//!
//! A target thin enough that the beam leaves with the energy it came with
//! sees the beam's own spectrum. A thicker one slows the protons, and its
//! atoms see every energy between the one the beam enters with and the one
//! it leaves with (or zero, if it stops). In the continuous slowing down
//! approximation a proton covers the path `dE / S(E)` while its energy falls
//! by `dE`, where `S` is the stopping power, so the flux averaged over a slab
//! of thickness `t` crossed by a beam of flux `phi` is
//!
//! ```text
//! phi(E) dE = phi * dE / (S(E) * t)      for E between exit and entry
//! ```
//!
//! and folding a cross section against it gives the thick-target rate per
//! atom, `(phi / t) * integral of sigma(E) / S(E) dE`. Summed over the atoms
//! of the slab that is the textbook yield `I * n * integral of sigma / S dE`
//! for a beam of `I` protons per second on `n` atoms per cm3.
//!
//! What the approximation leaves out: the spread in energy protons of one
//! depth have (straggling), the bending of their paths by scattering, and
//! the protons lost to nuclear reactions on the way, about 1% per g/cm2 of
//! path, which is 2% of a 30 MeV beam stopped in copper and a fifth of a
//! 200 MeV one.

use yamc_materials::stopping_power::{proton_csda_range, proton_stopping_power, MAX_ENERGY};

use crate::MultigroupSpectrum;

/// The number of energy groups a thick target's slowing-down spectrum is
/// given in, equal in width between the exit and entry energies.
///
/// The fold integrates the cross section exactly within a group and takes
/// the flux as flat there, so the error is second order in the group width:
/// below 1e-5 of a rate at this count for any cross section an evaluation
/// tabulates.
pub const THICK_TARGET_GROUPS: usize = 1000;

/// The energy (eV) the spectrum of a beam stopped in its target is cut at.
/// Nothing reacts this far below a Coulomb barrier, and the path left to a
/// proton here is a few nanometres.
pub const STOPPED_ENERGY: f64 = 1e3;

/// Half the relative width of the one group a single beam energy becomes.
///
/// A cross section is linear between its tabulated points, so a group this
/// narrow reads it at the beam energy to far better than the tabulation
/// itself, and is wide enough that its two edges stay distinct numbers.
pub const SINGLE_ENERGY_HALF_WIDTH: f64 = 1e-6;

/// The energy of a proton beam.
#[derive(Clone, Debug, PartialEq)]
pub enum BeamEnergy {
    /// Every proton at one energy (eV).
    Single(f64),
    /// A distribution over energy bins: `masses.len() + 1` ascending edges
    /// (eV) and the share of the flux in each bin.
    Histogram {
        boundaries: Vec<f64>,
        masses: Vec<f64>,
    },
}

/// A proton beam, and how thick a target it crosses.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtonBeam {
    energy: BeamEnergy,
    /// The target's thickness along the beam (cm). `None` for a target thin
    /// enough that the beam leaves with the energy it came with.
    thickness: Option<f64>,
}

/// What a target's atoms see of a beam.
#[derive(Clone, Debug)]
pub struct TargetSpectrum {
    /// The spectrum, its shares summing to one.
    pub spectrum: MultigroupSpectrum,
    /// The flux averaged over the target, as a share of the beam's: one,
    /// unless the beam stops inside the target, when the part of the target
    /// beyond the range sees nothing and this is the range over the
    /// thickness.
    pub flux_factor: f64,
    /// The energy the beam leaves the target with (eV): the entry energy for
    /// a thin target, zero for a beam that stops, `None` for a histogram.
    pub exit_energy: Option<f64>,
}

impl ProtonBeam {
    /// A beam of `energy`, checked: a single energy finite and positive, a
    /// histogram's edges ascending from zero or above and its shares
    /// non-negative with a positive sum.
    pub fn new(energy: BeamEnergy, thickness: Option<f64>) -> Result<Self, String> {
        if let Some(t) = thickness {
            if !t.is_finite() || t <= 0.0 {
                return Err(format!(
                    "a target's thickness must be a positive number of cm, got {t}; leave it \
                     out for a target thin enough not to slow the beam"
                ));
            }
            match &energy {
                BeamEnergy::Histogram { .. } => {
                    return Err(
                        "a thickness needs a beam of one energy: the slowing-down spectrum \
                         is worked out from the energy the beam enters with. For a beam with \
                         a spread, give the histogram of the flux inside the target and no \
                         thickness"
                            .to_string(),
                    );
                }
                BeamEnergy::Single(e) if *e > MAX_ENERGY => {
                    return Err(format!(
                        "a thick target needs the stopping power, which is given up to \
                         {MAX_ENERGY:e} eV; the beam is at {e:e} eV"
                    ));
                }
                BeamEnergy::Single(_) => {}
            }
        }
        match &energy {
            BeamEnergy::Single(e) => {
                if !e.is_finite() || *e <= 0.0 {
                    return Err(format!(
                        "a proton beam's energy must be a positive number of eV, got {e}"
                    ));
                }
            }
            BeamEnergy::Histogram { boundaries, masses } => {
                if masses.is_empty() || boundaries.len() != masses.len() + 1 {
                    return Err(format!(
                        "a proton beam's energy histogram needs one more edge than bins, got \
                         {} edges and {} bins",
                        boundaries.len(),
                        masses.len()
                    ));
                }
                if let Some(bad) = boundaries.iter().find(|e| !e.is_finite() || **e < 0.0) {
                    return Err(format!(
                        "a proton beam's energy histogram has the edge {bad} eV; edges must be \
                         finite and not negative"
                    ));
                }
                if boundaries.windows(2).any(|w| w[1] <= w[0]) {
                    return Err(
                        "a proton beam's energy histogram needs strictly ascending edges"
                            .to_string(),
                    );
                }
                if let Some(bad) = masses.iter().find(|m| !m.is_finite() || **m < 0.0) {
                    return Err(format!(
                        "a proton beam's energy histogram has the value {bad}; values must be \
                         finite and non-negative"
                    ));
                }
                if masses.iter().sum::<f64>() <= 0.0 {
                    return Err(
                        "a proton beam's energy histogram has zero total probability".to_string(),
                    );
                }
            }
        }
        Ok(ProtonBeam { energy, thickness })
    }

    /// The beam's energy as given.
    pub fn energy(&self) -> &BeamEnergy {
        &self.energy
    }

    /// The target's thickness along the beam (cm), `None` for a thin target.
    pub fn thickness(&self) -> Option<f64> {
        self.thickness
    }

    /// What the atoms of a target of `elements`, as (atomic number, atoms per
    /// cm3), see of the beam. `elements` is called only for a thick target,
    /// the one case that reads the composition, so a thin one asks nothing
    /// of the material.
    pub fn spectrum_in(
        &self,
        elements: impl FnOnce() -> Result<Vec<(u32, f64)>, String>,
    ) -> Result<TargetSpectrum, String> {
        match (&self.energy, self.thickness) {
            (BeamEnergy::Single(e), None) => Ok(TargetSpectrum {
                spectrum: MultigroupSpectrum {
                    boundaries: vec![
                        e * (1.0 - SINGLE_ENERGY_HALF_WIDTH),
                        e * (1.0 + SINGLE_ENERGY_HALF_WIDTH),
                    ],
                    masses: vec![1.0],
                    flux_error: None,
                },
                flux_factor: 1.0,
                exit_energy: Some(*e),
            }),
            (BeamEnergy::Histogram { boundaries, masses }, _) => {
                let total: f64 = masses.iter().sum();
                Ok(TargetSpectrum {
                    spectrum: MultigroupSpectrum {
                        boundaries: boundaries.clone(),
                        masses: masses.iter().map(|m| m / total).collect(),
                        flux_error: None,
                    },
                    flux_factor: 1.0,
                    exit_energy: None,
                })
            }
            (BeamEnergy::Single(e), Some(thickness)) => {
                slowing_down_spectrum(*e, thickness, &elements()?)
            }
        }
    }
}

/// The spectrum inside a slab of `thickness` cm of `elements` crossed by a
/// beam entering at `energy` eV (see the module documentation).
fn slowing_down_spectrum(
    energy: f64,
    thickness: f64,
    elements: &[(u32, f64)],
) -> Result<TargetSpectrum, String> {
    if energy <= STOPPED_ENERGY {
        return Err(format!(
            "a thick target needs a beam above {STOPPED_ENERGY:e} eV, got {energy:e} eV"
        ));
    }
    let range = proton_csda_range(elements, energy)?;
    // The energy the beam leaves with: the one whose range is what is left
    // of the entry range after the slab. Range rises with energy, so
    // bisection in the logarithm of the energy finds it.
    let exit = if thickness >= range {
        None
    } else {
        let remaining = range - thickness;
        let (mut low, mut high) = (STOPPED_ENERGY.ln(), energy.ln());
        if proton_csda_range(elements, STOPPED_ENERGY)? >= remaining {
            // Thinner than the last nanometres of a track: not a slab the
            // beam can be said to slow in.
            high = low;
        }
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if proton_csda_range(elements, middle.exp())? < remaining {
                low = middle;
            } else {
                high = middle;
            }
        }
        Some((0.5 * (low + high)).exp())
    };
    let bottom = exit.unwrap_or(STOPPED_ENERGY);
    if energy - bottom <= 2.0 * SINGLE_ENERGY_HALF_WIDTH * energy {
        // The slab takes less from the beam than the width a single energy
        // is given: it is a thin target, and one group says so exactly.
        return Ok(TargetSpectrum {
            spectrum: MultigroupSpectrum {
                boundaries: vec![
                    energy * (1.0 - SINGLE_ENERGY_HALF_WIDTH),
                    energy * (1.0 + SINGLE_ENERGY_HALF_WIDTH),
                ],
                masses: vec![1.0],
                flux_error: None,
            },
            flux_factor: 1.0,
            exit_energy: Some(energy),
        });
    }

    // The path covered in each group, by three-point Gauss-Legendre on
    // 1 / S, which is smooth and close to a power of the energy.
    const NODES: [(f64, f64); 3] = [
        (-0.774_596_669_241_483_4, 5.0 / 9.0),
        (0.0, 8.0 / 9.0),
        (0.774_596_669_241_483_4, 5.0 / 9.0),
    ];
    let width = (energy - bottom) / THICK_TARGET_GROUPS as f64;
    let mut boundaries = Vec::with_capacity(THICK_TARGET_GROUPS + 1);
    let mut paths = Vec::with_capacity(THICK_TARGET_GROUPS);
    for group in 0..THICK_TARGET_GROUPS {
        let low = bottom + width * group as f64;
        boundaries.push(low);
        let mut path = 0.0;
        for (node, weight) in NODES {
            let e = low + 0.5 * width * (1.0 + node);
            path += 0.5 * width * weight / proton_stopping_power(elements, e)?;
        }
        paths.push(path);
    }
    boundaries.push(energy);
    let path: f64 = paths.iter().sum();
    Ok(TargetSpectrum {
        spectrum: MultigroupSpectrum {
            boundaries,
            masses: paths.iter().map(|p| p / path).collect(),
            flux_error: None,
        },
        // The path inside the slab over its thickness. For a beam that
        // leaves, the path is the thickness by the choice of exit energy,
        // and the sum is used all the same so the factor and the shares
        // come from one quadrature.
        flux_factor: path / thickness,
        exit_energy: Some(exit.unwrap_or(0.0)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thin target's spectrum, which reads no composition.
    fn thin(energy: BeamEnergy) -> TargetSpectrum {
        ProtonBeam::new(energy, None)
            .unwrap()
            .spectrum_in(|| panic!("a thin target reads no composition"))
            .unwrap()
    }

    /// Copper at 8.96 g/cm3.
    fn copper() -> Vec<(u32, f64)> {
        vec![(29, 8.96 / 63.546 * 6.022_140_76e23)]
    }

    fn thick(energy: f64, thickness: f64) -> TargetSpectrum {
        ProtonBeam::new(BeamEnergy::Single(energy), Some(thickness))
            .unwrap()
            .spectrum_in(|| Ok(copper()))
            .unwrap()
    }

    #[test]
    fn a_slab_the_beam_crosses_has_the_beams_flux_and_the_path_of_its_thickness() {
        // 30 MeV protons have a range of 1.44 mm in copper; 0.5 mm slows
        // them without stopping them.
        let target = thick(30e6, 0.05);
        let exit = target.exit_energy.unwrap();
        assert!(exit > 20e6 && exit < 27e6, "{exit}");
        // To the accuracy of the range integral the exit energy is found
        // with.
        assert!(
            (target.flux_factor - 1.0).abs() < 1e-5,
            "{}",
            target.flux_factor
        );
        let spectrum = &target.spectrum;
        assert_eq!(spectrum.masses.len(), THICK_TARGET_GROUPS);
        assert!((spectrum.boundaries[0] - exit).abs() < 1e-6 * exit);
        assert_eq!(*spectrum.boundaries.last().unwrap(), 30e6);
        assert!((spectrum.masses.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // The stopping power falls with energy here, so a proton covers more
        // path per eV at the top of the window than at the bottom.
        assert!(spectrum.masses[THICK_TARGET_GROUPS - 1] > spectrum.masses[0]);
        // The exit energy is the one whose range is the entry range less
        // the slab.
        let left = proton_csda_range(&copper(), 30e6).unwrap()
            - proton_csda_range(&copper(), exit).unwrap();
        assert!((left - 0.05).abs() < 1e-6 * 0.05, "{left}");
    }

    #[test]
    fn a_slab_that_stops_the_beam_is_irradiated_only_as_deep_as_its_range() {
        let range = proton_csda_range(&copper(), 30e6).unwrap();
        let target = thick(30e6, 1.0);
        assert_eq!(target.exit_energy, Some(0.0));
        assert_eq!(target.spectrum.boundaries[0], STOPPED_ENERGY);
        // The flux averaged over the centimetre is the range's share of it.
        assert!(
            (target.flux_factor - range).abs() < 1e-4 * range,
            "{} against {range}",
            target.flux_factor
        );
        // Twice the slab, half the mean flux: the same protons, the same
        // reactions, spread over twice the atoms.
        let doubled = thick(30e6, 2.0);
        assert!((doubled.flux_factor * 2.0 - target.flux_factor).abs() < 1e-12);
        assert_eq!(doubled.spectrum.masses, target.spectrum.masses);
    }

    #[test]
    fn a_slab_too_thin_to_slow_the_beam_is_a_thin_target() {
        let target = thick(30e6, 1e-9);
        assert_eq!(target.spectrum.masses, [1.0]);
        assert_eq!(target.exit_energy, Some(30e6));
        assert_eq!(target.flux_factor, 1.0);
    }

    #[test]
    fn a_thickness_that_cannot_be_used_is_refused() {
        let beam = |thickness| ProtonBeam::new(BeamEnergy::Single(30e6), Some(thickness));
        for thickness in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = beam(thickness).unwrap_err();
            assert!(error.contains("positive number of cm"), "{error}");
        }
        let error = ProtonBeam::new(
            BeamEnergy::Histogram {
                boundaries: vec![10e6, 16e6],
                masses: vec![1.0],
            },
            Some(0.1),
        )
        .unwrap_err();
        assert!(error.contains("a beam of one energy"), "{error}");
        let error = ProtonBeam::new(BeamEnergy::Single(3e8), Some(0.1)).unwrap_err();
        assert!(error.contains("stopping power"), "{error}");
        // A thin target is not held to the stopping power's range.
        assert!(ProtonBeam::new(BeamEnergy::Single(3e8), None).is_ok());
    }

    #[test]
    fn a_single_energy_is_one_narrow_group_around_it() {
        let spectrum = thin(BeamEnergy::Single(16e6)).spectrum;
        assert_eq!(spectrum.masses, [1.0]);
        let [low, high] = spectrum.boundaries[..] else {
            panic!("two edges");
        };
        assert!(low < 16e6 && 16e6 < high);
        assert!((high - low) / 16e6 < 1e-5);
    }

    #[test]
    fn a_histogram_keeps_its_edges_and_is_normalised() {
        let spectrum = thin(BeamEnergy::Histogram {
            boundaries: vec![10e6, 12e6, 16e6],
            masses: vec![1.0, 3.0],
        })
        .spectrum;
        assert_eq!(spectrum.boundaries, [10e6, 12e6, 16e6]);
        assert_eq!(spectrum.masses, [0.25, 0.75]);
    }

    #[test]
    fn a_beam_that_is_not_one_is_refused() {
        for energy in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = ProtonBeam::new(BeamEnergy::Single(energy), None).unwrap_err();
            assert!(error.contains("positive number of eV"), "{error}");
        }
        let histogram = |boundaries: &[f64], masses: &[f64]| {
            ProtonBeam::new(
                BeamEnergy::Histogram {
                    boundaries: boundaries.to_vec(),
                    masses: masses.to_vec(),
                },
                None,
            )
            .unwrap_err()
        };
        assert!(histogram(&[1e6, 2e6], &[1.0, 1.0]).contains("one more edge"));
        assert!(histogram(&[2e6, 1e6], &[1.0]).contains("ascending"));
        assert!(histogram(&[-1.0, 1e6], &[1.0]).contains("not negative"));
        assert!(histogram(&[1e6, 2e6], &[-1.0]).contains("non-negative"));
        assert!(histogram(&[1e6, 2e6], &[0.0]).contains("zero total"));
    }
}
