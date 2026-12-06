//! Capture photons the evaluation gives as MF=6 LAW=2, restored to the one
//! line they are.
//!
//! A LAW=2 photon is a single primary line: the evaluation's AWP plus
//! `awr/(awr+1)` of the incident energy, with yield 1 where the yield says so.
//! NJOY's ACER does not write it that way. CONVR rewrites each incident
//! energy's record as a line at the shifted energy, and ACELPP then shifts it
//! back to build a union of lines across incident energies, two lines being
//! one if they agree to 4e-6. Above 100 MeV the 11-character fields of CONVR's
//! tape hold the shifted energy to 100 eV, so an evaluation that goes that
//! high gets a second line in the union, up to 50 eV away. With two lines in
//! the union and one in each record, ACELPP matches the record's line to the
//! union's comparing the shifted energy against the unshifted one, to 4e-9.
//! From the incident energy where the shift exceeds that (0.0253 eV for H1),
//! nothing matches and every probability is written as zero.
//! `tools/make_law2_photon_endf.py` reproduces it with NJOY 2016.80.
//!
//! H1 in JENDL-5 and JEFF-4.0 is the case that showed it: zero probability
//! from 0.0253 eV up, so `heating-local` lost 2.22 MeV per capture while
//! transport, falling through to the first line, emitted the right photon by
//! accident. The evaluation is unambiguous, so the photon's energy
//! distribution is taken from it rather than from ACER. The yield and angular
//! distribution ACER wrote are kept: neither goes through the union.

use std::error::Error;

use endf::angle_energy::AngleEnergy;
use endf::mf::mf5::EnergyDistribution;
use endf::{IncidentNeutron, Material};

/// ACE's primary flag for a line whose energy rises with the incident energy.
const PRIMARY: i64 = 2;

/// Replace each MF=6 LAW=2 photon's ACER tables with the line it is.
///
/// Refuses a reaction where that line cannot be matched to one photon product,
/// rather than leave ACER's tables in place to be published.
pub fn restore(data: &mut IncidentNeutron, material: &Material) -> Result<(), Box<dyn Error>> {
    for (mf, mt) in material.sections() {
        let Some(mf6) = (mf == 6).then(|| material.mf6(mt)).flatten() else {
            continue;
        };
        let photons: Vec<_> = mf6.products.iter().filter(|p| p.zap == 0).collect();
        let Some(line) = photons.iter().find(|p| p.law == 2) else {
            continue;
        };
        let Some(rx) = data.reactions.get_mut(&mt) else {
            continue;
        };
        let mut products = rx.products.iter_mut().filter(|p| p.name == "photon");
        let (Some(product), None, 1) = (products.next(), products.next(), photons.len()) else {
            return Err(format!(
                "MT {mt} gives a photon as MF=6 LAW=2 among {} photon subsections, \
                 which ACER does not convert correctly and which cannot be matched \
                 to one photon product to restore",
                photons.len()
            )
            .into());
        };
        let energy = EnergyDistribution::DiscretePhoton {
            primary_flag: PRIMARY,
            energy: line.awp,
            atomic_weight_ratio: mf6.awr,
        };
        for dist in &mut product.distribution {
            match dist {
                AngleEnergy::Uncorrelated(u) => u.energy = Some(energy.clone()),
                _ => {
                    return Err(format!(
                        "MT {mt}'s photon is not an uncorrelated distribution in the ACE table"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use endf::angle_energy::UncorrelatedAngleEnergy;
    use endf::product::Product;
    use endf::reaction::Reaction;
    use endf::univariate::{Discrete, Univariate};

    /// One ENDF line: six 11-character fields, then MAT 125, MF 6 and MT.
    fn line(fields: [&str; 6], mt: i32) -> String {
        let body: String = fields.iter().map(|f| format!("{f:>11}")).collect();
        format!("{body} 125 6{mt:>3}    1\n")
    }

    /// H1's MT 102 as JENDL-5 gives it: a LAW=2 photon at 2.2233 MeV.
    fn h1_capture() -> Material {
        let z = "0";
        // The tape identification line comes first.
        let mut text = format!("{:66}   1 0  0    0\n", "");
        text += &line(["1001.0", "0.9992", z, "1", "1", z], 102);
        text += &line([z, "2223300.0", z, "2", "1", "2"], 102);
        text += &line(["2", "2", "", "", "", ""], 102);
        text += &line(["1.0e-5", "1.0", "2.0e7", "1.0", "", ""], 102);
        text += &line([z, z, z, z, "1", "2"], 102);
        text += &line(["2", "2", "", "", "", ""], 102);
        for e in ["1.0e-5", "2.0e7"] {
            text += &line([z, e, z, z, "1", "1"], 102);
            text += &line([z, "", "", "", "", ""], 102);
        }
        text += &line(["", "", "", "", "", ""], 0);
        text +=
            "                                                                     0 0  0    0\n";
        Material::from_str(&text).unwrap()
    }

    /// What ACER wrote for it: two lines, both with zero probability.
    fn acer_photon() -> Product {
        let table = Univariate::Discrete(Discrete::new(vec![2223252.0, 2223300.0], vec![0.0; 2]));
        let mut photon = Product::new("photon");
        photon.distribution = vec![AngleEnergy::Uncorrelated(UncorrelatedAngleEnergy {
            angle: None,
            energy: Some(EnergyDistribution::ContinuousTabular {
                breakpoints: vec![2],
                interpolation: vec![2],
                energy: vec![1.0e-5, 2.0e7],
                energy_out: vec![table.clone(), table],
            }),
        })];
        photon
    }

    #[test]
    fn a_law_2_photon_becomes_its_primary_line() {
        let mut data = IncidentNeutron::new(1, 1, 0);
        let mut rx = Reaction::new(102);
        rx.products.push(acer_photon());
        data.reactions.insert(102, rx);

        restore(&mut data, &h1_capture()).unwrap();

        let AngleEnergy::Uncorrelated(u) = &data.reactions[&102].products[0].distribution[0] else {
            panic!("uncorrelated");
        };
        assert_eq!(
            u.energy,
            Some(EnergyDistribution::DiscretePhoton {
                primary_flag: 2,
                energy: 2223300.0,
                atomic_weight_ratio: 0.9992,
            })
        );
    }

    #[test]
    fn a_law_2_photon_with_no_single_product_is_refused() {
        let mut data = IncidentNeutron::new(1, 1, 0);
        let mut rx = Reaction::new(102);
        rx.products.extend([acer_photon(), acer_photon()]);
        data.reactions.insert(102, rx);
        assert!(restore(&mut data, &h1_capture()).is_err());
    }

    #[test]
    fn acer_tables_with_zero_probability_are_refused() {
        let dist = &acer_photon().distribution[0];
        let err = crate::distributions::check_cdfs(102, "photon", dist).unwrap_err();
        assert!(err.to_string().contains("CDF ending at 0"), "{err}");
    }
}
