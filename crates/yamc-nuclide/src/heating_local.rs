//! MT 901, heating-local: the neutron KERMA with the secondary photons'
//! energy deposited where they are born, built when a nuclide is loaded.
//!
//! It is the heating row, MT 301 (the same KERMA with the photons carrying
//! their energy away), plus the energy of the photons the transport emits:
//!
//! ```text
//! K_local(E) = K(E) + Σ_r σ_r(E) f_r(E) Σ_γ y_γ(E) Ē_γ(E)
//! ```
//!
//! at each point of the nuclide's energy grid, over every reaction `r` with a
//! photon product. `y_γ` is a photon product's yield, `Ē_γ` the mean energy
//! of its spectrum and `f_r` the delayed-photon scaling of a fission channel
//! (1 for any other reaction, and for a fission channel of an evaluation with
//! no fission energy release). `Ē_γ` is integrated exactly from the
//! distributions the transport samples ([`crate::deposit`]): two Gauss points
//! per bin of a tabulated spectrum, which is exact for `E p(E)` against a
//! linear-linear or histogram density, with the tables at two incident
//! energies mixed and scaled as the sampler mixes and scales them. That is
//! the photon production the transport samples, product by product, so a run
//! scored with `heating-local` and a coupled run's neutron plus photon
//! heating agree by construction.
//!
//! Photon production an evaluation lumps on a sum (MT 3, MT 4, MT 103 to 107)
//! is counted on that sum, with the sum's own cross section, as the transport
//! emits it. [`crate::deposit`] shares it out among the sum's partials, per
//! reaction alike, which adds up to the same energy.
//!
//! # Why it is built rather than read
//!
//! The row used to be read off NJOY's second HEATR tape, run with the photons
//! deposited locally. Its photon energies equal, to four figures, each
//! spectrum integrated with a trapezoid on `E p(E)`, which is exact only on a
//! fine grid. W184's thermal capture spectrum has one bin from about 0.45 to
//! 5.4 MeV holding 90% of the probability, its density falling linearly to
//! nearly zero across it: the trapezoid puts that bin's mean at its lower
//! edge where the true mean is a third of the way up, and the tape gave
//! 2.1 MeV per capture where the photon data gives 5.4. Forty-three
//! ground-state nuclides of ENDF/B-VIII.1 were more than 3% low at thermal
//! (the tungsten, iron, chromium, zirconium and calcium isotopes among them).
//! A stored MT 901 is therefore never read; the loader builds this one in
//! its place.
//!
//! # Where there is nothing to build from
//!
//! - **No MT 301**: no MT 901. The photons are added to the heating row, and
//!   without one there is nothing to add them to; a `heating-local` tally
//!   then scores nothing for the nuclide, as a `heating` tally does.
//! - **No photon products**: a reaction without them adds nothing, so a
//!   nuclide none of whose reactions makes photons has MT 901 equal to
//!   MT 301. An evaluation that gives capture no photon data therefore has no
//!   capture photons in MT 901 either, as it has none in a coupled run: the
//!   gap is the evaluation's, and it shows the same way in both.
//! - **No products loaded**: a cross-sections-only load reads no products,
//!   so it has no MT 901, whatever MTs it names (see
//!   `read_nuclide_from_arrow`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::buffer::F64Buffer;
use crate::deposit::PhotonEnergy;
use crate::fission_photon::FissionPhotonRelease;
use crate::nuclide::is_fission_mt;
use crate::reaction::Reaction;
use crate::reaction_product::ParticleType;

/// MT 301, the heating row heating-local is built on.
pub const MT_HEATING: i32 = 301;

/// MT 901, heating-local.
pub const MT_HEATING_LOCAL: i32 = 901;

/// Whether `reaction` has a photon product, so contributes to MT 901.
pub fn makes_photons(reaction: &Reaction) -> bool {
    reaction
        .products
        .iter()
        .any(|p| p.particle == ParticleType::Photon)
}

/// The energy the photons the transport emits carry, per unit flux, in eV
/// barns, at each point of `grid`: `Σ_r σ_r f_r Σ_γ y_γ Ē_γ` over the
/// photon-producing reactions of `reactions` (see the module documentation).
///
/// `reactions` are one temperature's, on `grid`; `awr` is the target's mass
/// in neutron masses (a primary photon's energy depends on it). The
/// reactions are summed in ascending MT, so the result does not depend on the
/// map's order.
pub fn photon_energy_production(
    reactions: &HashMap<i32, Arc<Reaction>>,
    grid: &[f64],
    awr: f64,
    photon_release: Option<&FissionPhotonRelease>,
) -> Vec<f64> {
    let n = grid.len();
    let mut out = vec![0.0; n];
    let mut mts: Vec<i32> = reactions
        .iter()
        .filter(|(_, r)| makes_photons(r))
        .map(|(mt, _)| *mt)
        .collect();
    mts.sort_unstable();
    for mt in mts {
        let reaction = &reactions[&mt];
        let photons = PhotonEnergy::new(reaction, awr);
        let scaling = photon_release.filter(|_| is_fission_mt(mt));
        let start = reaction.threshold_idx;
        for (j, &xs) in reaction.cross_section.as_slice().iter().enumerate() {
            let i = start + j;
            if i >= n {
                break;
            }
            if xs == 0.0 {
                continue;
            }
            let e = grid[i];
            let f = scaling.map_or(1.0, |release| release.scaling(e));
            out[i] += xs * f * photons.at(e);
        }
    }
    out
}

/// MT 901 for one temperature's `reactions` on `grid`, or `None` where they
/// hold no MT 301 (see the module documentation).
///
/// The row starts where the first of MT 301 and the photon-producing
/// reactions does and inherits MT 301's frame flag; it is redundant (a sum
/// over other reactions, never a channel to sample) and carries no products.
pub fn heating_local(
    reactions: &HashMap<i32, Arc<Reaction>>,
    grid: &F64Buffer,
    awr: f64,
    photon_release: Option<&FissionPhotonRelease>,
) -> Option<Reaction> {
    let heating = reactions.get(&MT_HEATING)?;
    let energies = grid.as_slice();
    let n = energies.len();
    if n == 0 {
        return None;
    }
    let mut values = photon_energy_production(reactions, energies, awr, photon_release);
    let start = heating.threshold_idx;
    for (j, &k) in heating.cross_section.as_slice().iter().enumerate() {
        if let Some(v) = values.get_mut(start + j) {
            *v += k;
        }
    }
    let threshold_idx = reactions
        .values()
        .filter(|r| r.mt_number == MT_HEATING || makes_photons(r))
        .map(|r| r.threshold_idx)
        .min()
        .unwrap_or(0)
        .min(n - 1);
    Some(Reaction {
        cross_section: F64Buffer::from_slice(&values[threshold_idx..]),
        threshold_idx,
        energy: grid.tail(threshold_idx),
        mt_number: MT_HEATING_LOCAL,
        q_value: 0.0,
        products: Arc::from([]),
        scatter_in_cm: heating.scatter_in_cm,
        redundant: true,
    })
}

/// Replace whatever MT 901 `reactions` hold with the one built from them, or
/// drop it where they hold no MT 301.
pub fn rebuild(
    reactions: &mut HashMap<i32, Arc<Reaction>>,
    grid: &F64Buffer,
    awr: f64,
    photon_release: Option<&FissionPhotonRelease>,
) {
    reactions.remove(&MT_HEATING_LOCAL);
    if let Some(local) = heating_local(reactions, grid, awr, photon_release) {
        reactions.insert(MT_HEATING_LOCAL, Arc::new(local));
    }
}

/// The highest incident energy [`fission_photon_gap`] compares at: an
/// evaluation's fission energy release is fitted up to 20 MeV.
pub const FISSION_PHOTON_GAP_MAX_ENERGY: f64 = 20.0e6;

/// How far, as a fraction of the prompt photon energy its own fission energy
/// release (MF=1/MT=458) states, a nuclide's fission photon products may fall
/// short of it before the loader warns. ENDF/B-VIII.1's U235 agrees within
/// 0.1%; its Th232 carries nothing below 6 MeV. Products carrying more are not
/// warned about: some releases state a prompt photon energy that does not
/// rise with the incident energy as the products' does (JEFF-4.0's U238), so
/// there the release is the cruder of the two.
pub const FISSION_PHOTON_GAP_TOLERANCE: f64 = 0.10;

/// The reactions whose cross section includes fission's (total, nonelastic):
/// an evaluation can lump fission's photons into their photon production.
const SUMS_WITH_FISSION: [i32; 2] = [1, 3];

/// A nuclide's fission photon products set against its own fission energy
/// release, at one incident energy (see [`fission_photon_gap`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FissionPhotonGap {
    /// Incident neutron energy, eV.
    pub energy: f64,
    /// Prompt photon energy per fission the fission channels' photon products
    /// carry, eV: what the transport emits before the delayed-photon scaling.
    pub from_products: f64,
    /// Photon energy the evaluation lumps on a sum that includes fission
    /// (nonelastic, MT 3, or total, MT 1), per fission, eV: the most of
    /// fission's photons that could be there. The transport emits them, but
    /// the delayed-photon scaling, which acts on fission channels, does not
    /// reach them.
    pub on_sums: f64,
    /// Prompt photon energy per fission MF=1/MT=458 states, eV.
    pub prompt: f64,
    /// Delayed photon energy per fission MF=1/MT=458 states, eV.
    pub delayed: f64,
}

impl FissionPhotonGap {
    /// The products' prompt photon energy against the release's, as a
    /// fraction of the release's: -1 where the products carry none.
    pub fn relative(&self) -> f64 {
        self.from_products / self.prompt - 1.0
    }

    /// The part of [`Self::relative`] no lumping explains: an excess in the
    /// fission channels as it is, a shortfall less what the sums could hold
    /// ([`Self::on_sums`]), up to none. What the loader warns on.
    pub fn unexplained(&self) -> f64 {
        if self.from_products >= self.prompt {
            self.relative()
        } else {
            ((self.from_products + self.on_sums) / self.prompt).min(1.0) - 1.0
        }
    }

    /// Photon energy per fission the transport emits (the products, scaled
    /// for the delayed part by `(prompt + delayed) / prompt`) less the prompt
    /// and delayed photon energy the release states, eV. A coupled run's
    /// photons and a heating-local tally carry this much more (or, negative,
    /// less) per fission than the evaluation's own energy balance.
    pub fn emitted_minus_release(&self) -> f64 {
        (self.from_products - self.prompt) * (self.prompt + self.delayed) / self.prompt
    }
}

/// Fission's cross section and photon energy production at each point of
/// `grid`, and the photon energy production lumped on the sums that include
/// fission ([`SUMS_WITH_FISSION`]). `σ_f` is MT 18 where the evaluation gives
/// it and the sum of its partials (MT 19, 20, 21, 38) otherwise; a production
/// is `Σ_r σ_r Σ_γ y_γ Ē_γ` over the reactions with photon products, as
/// [`photon_energy_production`] counts it before the delayed-photon scaling.
fn fission_photon_production(
    reactions: &HashMap<i32, Arc<Reaction>>,
    grid: &[f64],
    awr: f64,
) -> [Vec<f64>; 3] {
    let n = grid.len();
    let [mut sigma_f, mut photons, mut on_sums] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let has_total = reactions.contains_key(&18);
    let mut mts: Vec<i32> = reactions
        .keys()
        .copied()
        .filter(|&mt| is_fission_mt(mt) || SUMS_WITH_FISSION.contains(&mt))
        .collect();
    mts.sort_unstable();
    for mt in mts {
        let reaction = &reactions[&mt];
        let fission = is_fission_mt(mt);
        if !fission && !makes_photons(reaction) {
            continue;
        }
        let counts_in_sigma = fission && (!has_total || mt == 18);
        let energy = makes_photons(reaction).then(|| PhotonEnergy::new(reaction, awr));
        let start = reaction.threshold_idx;
        for (j, &xs) in reaction.cross_section.as_slice().iter().enumerate() {
            let i = start + j;
            if i >= n {
                break;
            }
            if xs == 0.0 {
                continue;
            }
            if counts_in_sigma {
                sigma_f[i] += xs;
            }
            if let Some(energy) = &energy {
                let production = xs * energy.at(grid[i]);
                if fission {
                    photons[i] += production;
                } else {
                    on_sums[i] += production;
                }
            }
        }
    }
    [sigma_f, photons, on_sums]
}

/// Where a fissionable nuclide's fission photon products fall furthest short
/// of its own fission energy release beyond what lumping explains (the
/// lowest [`FissionPhotonGap::unexplained`]), over the points of `grid` up to
/// [`FISSION_PHOTON_GAP_MAX_ENERGY`] where it fissions. `None` when it does
/// not fission there or the release states no positive prompt photon energy.
///
/// The heating-local row and a coupled run take fission photons from the
/// products, scaled by `(prompt + delayed) / prompt` for the delayed part;
/// they reproduce the release's photon energy only when the products carry
/// its prompt part. Where they do not (ENDF/B-VIII.1's Th232 carries almost
/// none below 6 MeV), both lose or gain the difference.
pub fn fission_photon_gap(
    reactions: &HashMap<i32, Arc<Reaction>>,
    grid: &[f64],
    awr: f64,
    release: &FissionPhotonRelease,
) -> Option<FissionPhotonGap> {
    let [sigma_f, photons, on_sums] = fission_photon_production(reactions, grid, awr);
    let mut worst: Option<FissionPhotonGap> = None;
    for (i, &e) in grid.iter().enumerate() {
        if e > FISSION_PHOTON_GAP_MAX_ENERGY || sigma_f[i] <= 0.0 {
            continue;
        }
        let prompt = release.prompt.eval(e);
        if prompt.is_nan() || prompt <= 0.0 {
            continue;
        }
        let gap = FissionPhotonGap {
            energy: e,
            from_products: photons[i] / sigma_f[i],
            on_sums: on_sums[i] / sigma_f[i],
            prompt,
            delayed: release.delayed.eval(e),
        };
        if worst.is_none_or(|w| gap.unexplained() < w.unexplained()) {
            worst = Some(gap);
        }
    }
    worst
}

/// [`fission_photon_gap`]'s comparison at one incident energy `e`, at the
/// grid point at or below it. `None` where the nuclide does not fission at
/// that point or the release states no positive prompt photon energy.
pub fn fission_photon_gap_at(
    reactions: &HashMap<i32, Arc<Reaction>>,
    grid: &[f64],
    awr: f64,
    release: &FissionPhotonRelease,
    e: f64,
) -> Option<FissionPhotonGap> {
    let i = grid.partition_point(|&g| g <= e).checked_sub(1)?;
    let at = grid[i];
    let has_total = reactions.contains_key(&18);
    let mut mts: Vec<i32> = reactions
        .keys()
        .copied()
        .filter(|&mt| is_fission_mt(mt) || SUMS_WITH_FISSION.contains(&mt))
        .collect();
    mts.sort_unstable();
    let (mut sigma_f, mut photons, mut on_sums) = (0.0, 0.0, 0.0);
    for mt in mts {
        let reaction = &reactions[&mt];
        let Some(&xs) = i
            .checked_sub(reaction.threshold_idx)
            .and_then(|j| reaction.cross_section.as_slice().get(j))
        else {
            continue;
        };
        let fission = is_fission_mt(mt);
        if fission && (!has_total || mt == 18) {
            sigma_f += xs;
        }
        if makes_photons(reaction) {
            let production = xs * PhotonEnergy::new(reaction, awr).at(at);
            if fission {
                photons += production;
            } else {
                on_sums += production;
            }
        }
    }
    let prompt = release.prompt.eval(at);
    (sigma_f > 0.0 && prompt > 0.0).then(|| FissionPhotonGap {
        energy: at,
        from_products: photons / sigma_f,
        on_sums: on_sums / sigma_f,
        prompt,
        delayed: release.delayed.eval(at),
    })
}

/// An incident energy for a message: eV below a keV (in exponent form below
/// 1 eV), keV below a MeV, MeV above.
pub fn energy_label(e: f64) -> String {
    if e < 1.0 {
        format!("{e:.3e} eV")
    } else if e < 1.0e3 {
        format!("{e:.3} eV")
    } else if e < 1.0e6 {
        format!("{:.3} keV", e / 1.0e3)
    } else {
        format!("{:.3} MeV", e / 1.0e6)
    }
}

/// The warning to print when `gap` falls short by more than
/// [`FISSION_PHOTON_GAP_TOLERANCE`], naming the nuclide, its library and the
/// size; `None` otherwise.
pub fn fission_photon_warning(
    nuclide: &str,
    library: Option<&str>,
    gap: &FissionPhotonGap,
) -> Option<String> {
    if gap.unexplained() >= -FISSION_PHOTON_GAP_TOLERANCE {
        return None;
    }
    let mev = |ev: f64| ev / 1.0e6;
    let lumped = if gap.on_sums > 0.0 {
        format!(
            ", or {:.2} MeV counting every photon it lumps on nonelastic as fission's",
            mev(gap.from_products + gap.on_sums)
        )
    } else {
        String::new()
    };
    Some(format!(
        "Warning: {nuclide}{} fission photon data carries {:.2} MeV of prompt photons per \
         fission at {}, where the evaluation's own fission energy release \
         (MF=1/MT=458) states {:.2} MeV ({:+.0}%){lumped}. Coupled runs and heating-local \
         tallies therefore carry {:+.1} MeV per fission there against the {:.1} MeV of \
         prompt and delayed photons the release states. The data is used as published; \
         another library may carry these photons.",
        library.map(|l| format!(" ({l})")).unwrap_or_default(),
        mev(gap.from_products),
        energy_label(gap.energy),
        mev(gap.prompt),
        100.0 * gap.relative(),
        mev(gap.emitted_minus_release()),
        mev(gap.prompt + gap.delayed),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::photon_moments;
    use crate::fission_photon::ReleaseFunction;
    use crate::reaction_product::{
        AngleDistribution, AngleEnergyDistribution, EnergyDistribution, ReactionProduct,
        TabulatedInterp, TabulatedProbability, Yield,
    };

    /// A lin-lin outgoing-energy table, its CDF integrated exactly.
    fn table(x: &[f64], p: &[f64]) -> TabulatedProbability {
        let mut c = vec![0.0];
        for k in 0..x.len() - 1 {
            c.push(c[k] + 0.5 * (p[k] + p[k + 1]) * (x[k + 1] - x[k]));
        }
        let total = *c.last().unwrap();
        TabulatedProbability::Tabulated {
            x: x.to_vec(),
            p: p.iter().map(|v| v / total).collect(),
            c: c.iter().map(|v| v / total).collect(),
            interp: TabulatedInterp::LinLin,
            n_discrete: 0,
        }
    }

    fn photon(energy: EnergyDistribution, y: f64) -> ReactionProduct {
        ReactionProduct {
            particle: ParticleType::Photon,
            emission_mode: "prompt".to_string(),
            decay_rate: 0.0,
            applicability: Vec::new(),
            distribution: vec![AngleEnergyDistribution::UncorrelatedAngleEnergy {
                angle: AngleDistribution {
                    energy: Vec::new(),
                    mu: Vec::new(),
                },
                energy: Some(energy),
            }],
            product_yield: Some(Yield::Polynomial {
                coefficients: vec![y],
            }),
        }
    }

    /// The same spectrum at every incident energy.
    fn spectrum(x: &[f64], p: &[f64]) -> EnergyDistribution {
        EnergyDistribution::ContinuousTabular {
            energy: vec![1e-5, 2e7],
            energy_out: vec![table(x, p), table(x, p)],
            histogram_interp: false,
        }
    }

    fn reaction(
        mt: i32,
        grid: &F64Buffer,
        start: usize,
        xs: &[f64],
        products: Vec<ReactionProduct>,
    ) -> Arc<Reaction> {
        Arc::new(Reaction {
            cross_section: F64Buffer::from_slice(xs),
            threshold_idx: start,
            energy: grid.tail(start),
            mt_number: mt,
            q_value: 0.0,
            products: products.into(),
            scatter_in_cm: false,
            redundant: matches!(mt, 3 | 4 | 301),
        })
    }

    /// `∫ E p dE / ∫ p dE` of a density linear on each bin of `x`, in closed
    /// form: a bin `[a, b]` holds `(b - a)(p_a + p_b) / 2` of the probability
    /// and `(b - a)(p_a (2a + b) + p_b (a + 2b)) / 6` of the energy.
    fn closed_form_mean(x: &[f64], p: &[f64]) -> f64 {
        let (mut energy, mut area) = (0.0, 0.0);
        for k in 0..x.len() - 1 {
            let (a, b, pa, pb) = (x[k], x[k + 1], p[k], p[k + 1]);
            area += (b - a) * (pa + pb) / 2.0;
            energy += (b - a) * (pa * (2.0 * a + b) + pb * (a + 2.0 * b)) / 6.0;
        }
        energy / area
    }

    /// The shape of ENDF/B-VIII.1 W184's thermal capture spectrum: a narrow
    /// first bin, then one bin from 0.45 to 5.4 MeV holding most of the
    /// probability with the density falling linearly to nearly zero. A
    /// trapezoid on `E p(E)` puts that bin's mean at its lower edge; the true
    /// mean is a third of the way up, and the integration here is exact.
    #[test]
    fn a_coarse_lin_lin_spectrum_integrates_exactly() {
        let x = [1.0e5, 4.5e5, 5.4e6];
        let p = [2.0e-7, 3.8e-7, 1.0e-9];
        let exact = closed_form_mean(&x, &p);
        let capture = reaction(
            102,
            &F64Buffer::from_slice(&[1e-5, 2e7]),
            0,
            &[1.0, 1.0],
            vec![photon(spectrum(&x, &p), 2.5)],
        );
        for e in [0.0253, 1e3, 1e6] {
            let got = photon_moments(&capture, e, 182.5).0;
            assert!(
                (got - 2.5 * exact).abs() < 1e-12 * got,
                "at {e} eV: {got} eV per capture against {} in closed form",
                2.5 * exact
            );
            let fast = PhotonEnergy::new(&capture, 182.5).at(e);
            assert!(
                (fast - 2.5 * exact).abs() < 1e-12 * fast,
                "at {e} eV: {fast} eV per capture against {} in closed form",
                2.5 * exact
            );
        }

        // What a trapezoid on `E p(E)` gives instead, for scale.
        let (mut energy, mut area) = (0.0, 0.0);
        for k in 0..x.len() - 1 {
            let dx = x[k + 1] - x[k];
            area += dx * (p[k] + p[k + 1]) / 2.0;
            energy += dx * (x[k] * p[k] + x[k + 1] * p[k + 1]) / 2.0;
        }
        let trapezoid = energy / area;
        assert!(trapezoid < 0.6 * exact, "{trapezoid} against {exact}");
    }

    /// MT 901 is MT 301 plus `σ f y Ē` of every photon-producing reaction:
    /// capture's continuum, a discrete line lumped on MT 4 (counted on the
    /// sum, with the sum's cross section), and fission's photons scaled for
    /// the delayed ones. A reaction with no photons adds nothing.
    #[test]
    fn heating_local_is_heating_plus_the_photons_emitted() {
        let grid = F64Buffer::from_slice(&[1e-5, 1.0, 1e6, 2e6, 1e7]);
        let x = [0.0, 2.0e6, 6.0e6];
        let p = [1.0, 1.0, 0.0];
        let line = EnergyDistribution::DiscretePhoton {
            primary_flag: 0,
            energy: 8.5e5,
            atomic_weight_ratio: 55.0,
        };
        let release = FissionPhotonRelease {
            prompt: ReleaseFunction::Polynomial(vec![7.0e6]),
            delayed: ReleaseFunction::Polynomial(vec![3.5e6]),
        };
        let mut reactions = HashMap::new();
        for r in [
            reaction(301, &grid, 0, &[5.0, 6.0, 7.0, 8.0, 9.0], Vec::new()),
            reaction(2, &grid, 0, &[4.0, 4.0, 3.0, 2.0, 1.0], Vec::new()),
            reaction(
                102,
                &grid,
                0,
                &[2.0, 1.0, 0.5, 0.25, 0.1],
                vec![photon(spectrum(&x, &p), 1.5)],
            ),
            reaction(4, &grid, 2, &[0.5, 0.8, 1.0], vec![photon(line, 1.0)]),
            reaction(
                18,
                &grid,
                0,
                &[3.0, 2.0, 1.0, 1.0, 2.0],
                vec![photon(spectrum(&x, &p), 7.0)],
            ),
        ] {
            reactions.insert(r.mt_number, r);
        }

        let local = heating_local(&reactions, &grid, 55.0, Some(&release)).expect("MT 301");
        assert_eq!(local.mt_number, MT_HEATING_LOCAL);
        assert!(local.redundant && local.products.is_empty());
        assert_eq!(local.threshold_idx, 0);

        let mean = closed_form_mean(&x, &p);
        let f = (7.0e6 + 3.5e6) / 7.0e6;
        for i in 0..5 {
            let lumped = if i >= 2 {
                reactions[&4].cross_section[i - 2] * 8.5e5
            } else {
                0.0
            };
            let want = reactions[&301].cross_section[i]
                + reactions[&102].cross_section[i] * 1.5 * mean
                + lumped
                + reactions[&18].cross_section[i] * f * 7.0 * mean;
            let got = local.cross_section[i];
            assert!(
                (got - want).abs() < 1e-12 * want,
                "point {i}: {got} against {want}"
            );
        }

        // Without a fission energy release, fission's photons are as given.
        let unscaled = heating_local(&reactions, &grid, 55.0, None).unwrap();
        let fission = reactions[&18].cross_section[0] * 7.0 * mean;
        let delta = local.cross_section[0] - unscaled.cross_section[0];
        assert!((delta - (f - 1.0) * fission).abs() < 1e-9 * fission);

        // No photon products anywhere: MT 901 is MT 301.
        let mut dark = reactions.clone();
        dark.retain(|mt, _| matches!(mt, 2 | 301));
        let plain = heating_local(&dark, &grid, 55.0, None).unwrap();
        assert_eq!(
            plain.cross_section.as_slice(),
            reactions[&301].cross_section.as_slice()
        );

        // No MT 301: nothing to build on.
        let mut bare = reactions.clone();
        bare.remove(&301);
        assert!(heating_local(&bare, &grid, 55.0, None).is_none());

        // A stored row is replaced, never kept.
        let mut stored = reactions.clone();
        stored.insert(
            MT_HEATING_LOCAL,
            reaction(901, &grid, 0, &[1.0; 5], Vec::new()),
        );
        rebuild(&mut stored, &grid, 55.0, Some(&release));
        assert_eq!(
            stored[&MT_HEATING_LOCAL].cross_section.as_slice(),
            local.cross_section.as_slice()
        );
        rebuild(&mut bare, &grid, 55.0, None);
        assert!(!bare.contains_key(&MT_HEATING_LOCAL));
    }

    /// Fission photon products set against the fission energy release:
    /// products carrying the release's prompt energy agree; products carrying
    /// a tenth of it fall short by the rest, and what a run emits by that
    /// much of the prompt and delayed energy; without MT 18 its partials make
    /// the fission cross section; and only a gap beyond the tolerance warns.
    #[test]
    fn fission_photon_gap_sets_the_products_against_the_release() {
        let grid = F64Buffer::from_slice(&[1e-5, 1.0, 1e6, 6e6, 2e7, 3e7]);
        let g = grid.as_slice();
        let x = [0.0, 2.0e6, 6.0e6];
        let p = [1.0, 1.0, 0.0];
        let exact = 7.0e6 / closed_form_mean(&x, &p);
        let release = FissionPhotonRelease {
            prompt: ReleaseFunction::Polynomial(vec![7.0e6]),
            delayed: ReleaseFunction::Polynomial(vec![3.5e6]),
        };
        let fission = |mt: i32, photons: f64| {
            reaction(
                mt,
                &grid,
                0,
                &[3.0, 2.0, 1.0, 1.0, 2.0, 2.0],
                vec![photon(spectrum(&x, &p), photons)],
            )
        };

        let matched = HashMap::from([(18, fission(18, exact))]);
        let gap = fission_photon_gap(&matched, g, 230.0, &release).unwrap();
        assert!(gap.relative().abs() < 1e-12, "{gap:?}");
        assert!(fission_photon_warning("U235", Some("endf-b8.1"), &gap).is_none());

        // More than the release states is reported, not warned about.
        let more = HashMap::from([(18, fission(18, 1.5 * exact))]);
        let gap = fission_photon_gap(&more, g, 230.0, &release).unwrap();
        assert!((gap.unexplained() - 0.5).abs() < 1e-12, "{gap:?}");
        assert!(fission_photon_warning("U238", Some("jeff-4.0"), &gap).is_none());

        let short = HashMap::from([(18, fission(18, 0.1 * exact))]);
        let gap = fission_photon_gap(&short, g, 230.0, &release).unwrap();
        assert!((gap.relative() + 0.9).abs() < 1e-12, "{gap:?}");
        assert!((gap.emitted_minus_release() + 0.9 * 10.5e6).abs() < 1e-3);
        assert!(gap.energy <= FISSION_PHOTON_GAP_MAX_ENERGY);
        let warning = fission_photon_warning("Th232", Some("endf-b8.1"), &gap).unwrap();
        assert!(warning.contains("Th232 (endf-b8.1)") && warning.contains("(-90%)"));
        let at = fission_photon_gap_at(&short, g, 230.0, &release, 2e6).unwrap();
        assert_eq!(at.energy, 1e6);

        // No MT 18: first and second chance make the fission cross section,
        // and only first chance carries photons, so at 6 MeV half of them.
        let partials = HashMap::from([
            (19, fission(19, exact)),
            (20, reaction(20, &grid, 3, &[1.0, 1.0, 1.0], Vec::new())),
        ]);
        let at = fission_photon_gap_at(&partials, g, 230.0, &release, 6e6).unwrap();
        assert!((at.relative() + 0.5).abs() < 1e-12, "{at:?}");

        assert!(fission_photon_gap(&HashMap::new(), g, 230.0, &release).is_none());

        // The rest lumped on nonelastic (MT 3, its cross section a tenth of
        // fission's): it could be fission's, so nothing unexplained is left
        // and nothing warns; with too little there, the rest still warns.
        let lumped = |photons: f64| {
            HashMap::from([
                (18, fission(18, 0.1 * exact)),
                (
                    3,
                    reaction(
                        3,
                        &grid,
                        0,
                        &[0.3, 0.2, 0.1, 0.1, 0.2, 0.2],
                        vec![photon(spectrum(&x, &p), photons)],
                    ),
                ),
            ])
        };
        let gap = fission_photon_gap(&lumped(9.0 * exact), g, 230.0, &release).unwrap();
        assert!((gap.relative() + 0.9).abs() < 1e-12, "{gap:?}");
        assert!(gap.unexplained().abs() < 1e-12, "{gap:?}");
        assert!(fission_photon_warning("Pu240", None, &gap).is_none());
        let gap = fission_photon_gap(&lumped(4.0 * exact), g, 230.0, &release).unwrap();
        assert!((gap.unexplained() + 0.5).abs() < 1e-12, "{gap:?}");
        let warning = fission_photon_warning("Pu240", None, &gap).unwrap();
        assert!(
            warning.contains("or 3.50 MeV counting every photon"),
            "{warning}"
        );
    }
}
