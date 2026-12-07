//! The dominant contributors to a per-nuclide quantity over a series of steps.
//!
//! A breakdown by nuclide at every step (activity, decay heat, contact dose)
//! has far more entries than a plot can show. The reduction keeps the nuclides
//! that dominate at some step and sums the rest into one remainder, so the kept
//! series plus the remainder add up to the total at every step.
//!
//! A nuclide is ranked by its largest share of the step total, not by its
//! largest value. The value spans many decades over a cooling curve, so ranking
//! by it keeps only what is there at shutdown, and a long-lived nuclide that
//! carries all of the late dose, from a total decades below the start, would be
//! summed away.

use std::collections::HashMap;

use yamc_materials::material::Material;
use yani::ChainNuclide;
use yani_decay::DoseQuantity;

/// The kept nuclides, each with its value at every step, and the sum of the
/// rest at every step.
pub type Contributors = (Vec<(String, Vec<f64>)>, Vec<f64>);

/// The quantity a unit measures. `Gy` is J/kg, so a dose rate in `Gy/h` has
/// the dimensions of a decay heat per mass; a unit naming Gy or Sv is read as
/// a contact dose, and any other by its dimensions.
enum Quantity {
    Activity,
    DecayHeat,
    ContactDose(DoseQuantity),
}

impl Quantity {
    fn from_units(units: &str) -> Result<Self, String> {
        if units.contains("Sv") {
            Ok(Quantity::ContactDose(DoseQuantity::Effective))
        } else if units.contains("Gy") {
            Ok(Quantity::ContactDose(DoseQuantity::AbsorbedAir))
        } else if yamc_units::convert_extensive("Bq", units).is_ok() {
            Ok(Quantity::Activity)
        } else if yamc_units::convert_extensive("W", units).is_ok() {
            Ok(Quantity::DecayHeat)
        } else {
            Err(format!(
                "units {units:?} is not an activity (such as 'Bq', 'TBq', 'Ci', 'Bq/kg'), \
                 a decay heat (such as 'W', 'MeV/s', 'W/kg') or a contact dose rate \
                 (such as 'Gy/h', 'uSv/h')"
            ))
        }
    }

    /// `material`'s breakdown by nuclide in `units`, the values `activity`,
    /// `decay_heat` and `contact_dose` (default build-up of 2) give.
    fn by_nuclide(
        &self,
        material: &Material,
        units: &str,
        chain: &HashMap<String, ChainNuclide>,
    ) -> Result<HashMap<String, f64>, String> {
        let n = material.get_atoms_per_barn_cm()?;
        Ok(match self {
            Quantity::Activity => {
                let scale = material.unit_scale("Bq", units, "activity")?;
                yani_decay::activity_by_nuclide(&n, scale, chain)
            }
            Quantity::DecayHeat => {
                let scale = material.unit_scale("W", units, "decay_heat")?;
                yani_decay::decay_heat_by_nuclide(&n, scale, chain)
            }
            Quantity::ContactDose(q) => {
                let factor = q.unit_factor(Some(units))?;
                let mut doses = yani_decay::contact_dose_by_nuclide(&n, chain, *q, 2.0)?;
                doses.values_mut().for_each(|d| *d *= factor);
                doses
            }
        })
    }
}

/// The `count` dominant nuclides of `materials`, one per step, in the quantity
/// `units` measures (activity, decay heat or contact dose rate), ranked as
/// [`largest_contributors`] ranks them.
pub fn largest_contributors_in_units(
    materials: &[&Material],
    units: &str,
    chain: &HashMap<String, ChainNuclide>,
    count: usize,
) -> Result<Contributors, String> {
    let quantity = Quantity::from_units(units)?;
    let per_step = materials
        .iter()
        .map(|m| quantity.by_nuclide(m, units, chain))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(largest_contributors(&per_step, count))
}

/// The `count` nuclides with the largest share of the step total at any step
/// of `per_step`, each with its value at every step (0 where a step does not
/// list it), in descending order of that share, ties broken by name. The
/// second element is, at every step, the sum of every nuclide not kept.
pub fn largest_contributors(per_step: &[HashMap<String, f64>], count: usize) -> Contributors {
    let mut share: HashMap<&str, f64> = HashMap::new();
    for step in per_step {
        let total: f64 = step.values().sum();
        for (name, &v) in step {
            let s = if total > 0.0 { v / total } else { 0.0 };
            let p = share.entry(name).or_insert(0.0);
            *p = p.max(s);
        }
    }
    let mut ranked: Vec<(&str, f64)> = share.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked.truncate(count);

    let kept: Vec<(String, Vec<f64>)> = ranked
        .iter()
        .map(|&(name, _)| {
            let series = per_step
                .iter()
                .map(|s| s.get(name).copied().unwrap_or(0.0))
                .collect();
            (name.to_string(), series)
        })
        .collect();
    let other = per_step
        .iter()
        .map(|s| {
            s.iter()
                .filter(|(n, _)| !ranked.iter().any(|(k, _)| k == n))
                .map(|(_, v)| v)
                .sum()
        })
        .collect();
    (kept, other)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|&(n, v)| (n.to_string(), v)).collect()
    }

    #[test]
    fn ranks_by_share_and_sums_the_rest() {
        // A dominates the first step, C is small everywhere, and D carries the
        // whole of a second step a thousand times smaller than the first.
        let per_step = [
            step(&[("A", 900.0), ("B", 90.0), ("C", 10.0)]),
            step(&[("C", 0.001), ("D", 0.999)]),
        ];
        let (kept, other) = largest_contributors(&per_step, 2);
        assert_eq!(
            kept,
            vec![
                ("D".to_string(), vec![0.0, 0.999]),
                ("A".to_string(), vec![900.0, 0.0])
            ]
        );
        assert_eq!(other, vec![100.0, 0.001]);
    }

    #[test]
    fn ties_break_by_name_and_count_can_exceed_the_nuclides() {
        let per_step = [step(&[("Y", 1.0), ("X", 1.0)])];
        let (kept, other) = largest_contributors(&per_step, 10);
        let names: Vec<&str> = kept.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["X", "Y"]);
        assert_eq!(other, vec![0.0]);
    }
}
