//! Incident-proton cross sections, for the transmutation rate fold.
//!
//! A proton evaluation becomes a `{Nuclide}.arrow/` folder in the layout an
//! activation run reads for a neutron (`nuclide.arrow`, `energy.arrow`,
//! `reactions.arrow` and `version.json`), so the same loader and the same
//! fold read both. It is not a transport data set: yamc does not transport
//! protons, and the outgoing distributions of MF=6 are not converted.
//!
//! No NJOY runs. A charged particle's cross sections have no resonance
//! region to reconstruct and are not Doppler broadened at the energies an
//! evaluation gives them, so the evaluation's own MF=3 tables are the data:
//! each is resampled to linear-linear interpolation and laid on the union of
//! their energies, under the one temperature label `"0K"`.
//!
//! # What an evaluation's tables need before they share a grid
//!
//! - **Steps.** TENDL gives a reaction explicitly to 30 MeV and through MT=5
//!   above, so an explicit table ends at 30 MeV with a cross section still in
//!   barns and MT=5 begins there at one. On a shared lin-lin grid the first
//!   would decay to zero over the next interval, tens of keV to MeV wide, and
//!   the second would rise over the one before. Each table is therefore closed
//!   with a zero [`STEP`] beyond its end and opened with one before its
//!   start, and a jump inside a table (two points at one energy) is spread
//!   over the same width.
//! - **Level sums.** A light target is given as levels: JENDL-5's Li7 has
//!   MT=50, `(p,n)` to the ground state of Be7, and no MT=4. The fold reads a
//!   reaction under its own MT, so a sum the evaluation leaves out is written
//!   from its levels (see [`LEVEL_SUMS`]). A sum the evaluation gives stands.
//! - **Elastic scattering.** MF=3 MT=2 of a charged particle is not a cross
//!   section that stands alone: it is the nuclear and interference part of a
//!   law given in MF=6, and can be a placeholder. It is left out.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use arrow_array::ArrayRef;
use endf::{IncidentNeutron, Material, PROTON};

use crate::entry::Provenance;
use crate::sections::write_section_per_row;

/// The relative tolerance a cross section given under another interpolation
/// law is resampled to linear-linear within.
pub const LINEARIZE_TOLERANCE: f64 = 1e-3;

/// The relative width a step in a cross section is spread over.
pub const STEP: f64 = 1e-9;

/// The temperature label of a proton folder's one set of cross sections: the
/// evaluation's own, not broadened.
pub const TEMPERATURE: &str = "0K";

/// The sums the format defines over a run of level MTs, as `(sum, first
/// level, last level)`. The numbering is the same whatever the projectile:
/// what the reaction is called differs (MT=4 is a proton's `(p,n)`), not
/// which MTs add up to it.
pub const LEVEL_SUMS: [(i32, i32, i32); 7] = [
    (4, 50, 91),
    (16, 875, 891),
    (103, 600, 649),
    (104, 650, 699),
    (105, 700, 749),
    (106, 750, 799),
    (107, 800, 849),
];

/// What a proton conversion wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct ProtonSummary {
    /// The folder written, `<output>/<Nuclide>.arrow`.
    pub dir: PathBuf,
    /// The target's name, e.g. `"Mo100"`.
    pub name: String,
    /// The evaluation's own MF=3 reactions written, by MT.
    pub reactions: Vec<i32>,
    /// The level sums written because the evaluation gave only the levels.
    pub synthesized: Vec<i32>,
    /// The points of the union energy grid.
    pub energy_points: usize,
}

/// One reaction as a linear-linear table of its own, zero outside it.
struct Table {
    mt: i32,
    q: f64,
    x: Vec<f64>,
    y: Vec<f64>,
}

/// Convert one incident-proton ENDF evaluation into `<output>/<Nuclide>.arrow`.
///
/// Refuses an evaluation that is not a proton sublibrary's (NSUB 10010), one
/// with no usable MF=3 cross section, and a cross section that is negative,
/// not finite or not in ascending energy, naming the MT.
pub fn convert_proton_xs(
    input: &Path,
    output: &Path,
    provenance: &Provenance,
) -> Result<ProtonSummary, Box<dyn Error>> {
    let material = Material::from_file(input)?;
    let metadata = material
        .mf1_mt451()
        .ok_or("the evaluation has no MF=1 MT=451")?;
    if endf::Projectile::of_nsub(metadata.nsub) != Some(PROTON) {
        return Err(format!(
            "an incident-proton evaluation has NSUB={}, and this one has NSUB={}",
            PROTON.nsub(),
            metadata.nsub
        )
        .into());
    }
    let (z, a) = (metadata.za / 1000, metadata.za % 1000);
    let name = endf::gnds_name(z as u32, a as u32, metadata.liso as u32);

    let mut tables: Vec<Table> = Vec::new();
    for &(mf, mt) in material.section_text.keys() {
        if mf != 3 || mt == 2 {
            continue;
        }
        let section = material
            .mf3(mt)
            .ok_or_else(|| format!("{name}: MF=3 MT={mt} could not be read"))?;
        let sigma = &section.sigma;
        if sigma.x.len() != sigma.y.len()
            || sigma.x.iter().any(|v| !v.is_finite() || *v < 0.0)
            || sigma.y.iter().any(|v| !v.is_finite() || *v < 0.0)
            || sigma.x.windows(2).any(|pair| pair[1] < pair[0])
        {
            return Err(format!(
                "{name}: the cross section of MF=3 MT={mt} is negative, not finite or not \
                 in ascending energy"
            )
            .into());
        }
        let (x, y) = sigma.linearized(LINEARIZE_TOLERANCE);
        // A table with nothing in it, or nothing but zeros, is no reaction.
        if x.len() < 2 || y.iter().all(|&v| v == 0.0) {
            continue;
        }
        let (x, y) = closed(x, y);
        tables.push(Table {
            mt,
            q: section.qm,
            x,
            y,
        });
    }
    if tables.is_empty() {
        return Err(format!("{name}: the evaluation has no MF=3 cross section to convert").into());
    }

    // The union grid, over the range the evaluation's own tables cover: the
    // zero a table was closed with beyond the top of that range is dropped,
    // since there is nothing above for it to separate the table from.
    let lowest = tables.iter().map(|t| t.x[0]).fold(f64::INFINITY, f64::min);
    let highest = tables
        .iter()
        .map(|t| t.x[t.x.len() - 1] / (1.0 + STEP))
        .fold(0.0, f64::max);
    let mut grid: Vec<f64> = tables
        .iter()
        .flat_map(|t| t.x.iter().copied())
        .filter(|&e| e >= lowest && e <= highest * (1.0 + 0.5 * STEP))
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    if grid.len() < 2 {
        return Err(format!("{name}: the cross sections cover no range of energy").into());
    }

    let mut on_grid: BTreeMap<i32, (f64, Vec<f64>)> = tables
        .iter()
        .map(|t| (t.mt, (t.q, resample(t, &grid))))
        .collect();
    let reactions: Vec<i32> = on_grid.keys().copied().collect();

    // A sum the evaluation leaves to its levels.
    let mut synthesized = Vec::new();
    for (sum, first, last) in LEVEL_SUMS {
        if on_grid.contains_key(&sum) {
            continue;
        }
        let mut levels = on_grid.range(first..=last).peekable();
        let Some((_, (q, _))) = levels.peek() else {
            continue;
        };
        // QM, the reaction's mass-difference Q, is the same for every level.
        let q = *q;
        let mut total = vec![0.0; grid.len()];
        for (_, (_, values)) in levels {
            for (t, v) in total.iter_mut().zip(values) {
                *t += v;
            }
        }
        on_grid.insert(sum, (q, total));
        synthesized.push(sum);
    }

    let dir = output.join(format!("{name}.arrow"));
    std::fs::create_dir_all(&dir)?;
    // A folder is finished when its marker is there, so a conversion over an
    // old folder takes the marker away first.
    let marker = dir.join("version.json");
    if marker.exists() {
        std::fs::remove_file(&marker)?;
    }

    // The identity and the grid, in the neutron sections' own layout.
    let mut data = IncidentNeutron::new(z as u32, a as u32, metadata.liso as u32);
    data.atomic_weight_ratio = Some(metadata.awr);
    data.k_ts = vec![0.0];
    debug_assert_eq!(data.temperatures(), [TEMPERATURE]);
    data.energy.insert(TEMPERATURE.to_string(), grid.clone());
    crate::nuclide::write_nuclide(&data, &dir)?;
    crate::nuclide::write_energy(&data, &dir)?;

    let rows: Vec<Vec<ArrayRef>> = on_grid
        .iter()
        .map(|(&mt, (q, values))| {
            // The fold reads a reaction from its threshold index on, so the
            // leading zeros are not stored: all but the last of them, which
            // is the foot the cross section rises from.
            let first = values.iter().position(|&v| v != 0.0).unwrap_or(0);
            let threshold = first.saturating_sub(1);
            crate::reactions::row(
                mt,
                &PROTON.reaction_name(mt).unwrap_or_else(|| mt.to_string()),
                *q,
                true,
                synthesized.contains(&mt),
                TEMPERATURE,
                values[threshold..].to_vec(),
                threshold as i32,
            )
        })
        .collect();
    write_section_per_row(&dir.join("reactions.arrow"), "reactions.arrow", rows)?;
    crate::entry::write_version(&dir, provenance, &[], Some("proton"))?;

    Ok(ProtonSummary {
        dir,
        name,
        reactions,
        synthesized,
        energy_points: grid.len(),
    })
}

/// A linear-linear table made strictly ascending and zero at both ends: a
/// jump is spread over [`STEP`], and a table that begins or ends above zero
/// gets a zero one [`STEP`] outside it.
fn closed(x: Vec<f64>, y: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let mut out_x: Vec<f64> = Vec::with_capacity(x.len() + 2);
    let mut out_y: Vec<f64> = Vec::with_capacity(y.len() + 2);
    if y[0] != 0.0 && x[0] > 0.0 {
        out_x.push(x[0] * (1.0 - STEP));
        out_y.push(0.0);
    }
    for (i, (&e, &v)) in x.iter().zip(&y).enumerate() {
        // The lower side of a jump moves down by the step. Of three or more
        // points at one energy only the first and the last say anything.
        let jump = x.get(i + 1) == Some(&e);
        if jump && i > 0 && x[i - 1] == e {
            continue;
        }
        let e = if jump { e * (1.0 - STEP) } else { e };
        match out_x.last() {
            // A point the step would put at or below the one before it has no
            // room of its own: the jump starts from that one.
            Some(&last) if e <= last => {}
            _ => {
                out_x.push(e);
                out_y.push(v);
            }
        }
    }
    let last = out_x.len() - 1;
    if out_y[last] != 0.0 {
        out_x.push(out_x[last] * (1.0 + STEP));
        out_y.push(0.0);
    }
    (out_x, out_y)
}

/// A table's values at the points of `grid`: linear between its own points
/// and zero outside them.
fn resample(table: &Table, grid: &[f64]) -> Vec<f64> {
    let (x, y) = (&table.x, &table.y);
    let mut at = 0;
    grid.iter()
        .map(|&e| {
            if e < x[0] || e > x[x.len() - 1] {
                return 0.0;
            }
            while at + 2 < x.len() && x[at + 1] < e {
                at += 1;
            }
            let (x0, x1) = (x[at], x[at + 1]);
            if e <= x0 {
                y[at]
            } else if e >= x1 {
                y[at + 1]
            } else {
                y[at] + (e - x0) / (x1 - x0) * (y[at + 1] - y[at])
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(x: &[f64], y: &[f64]) -> Table {
        let (x, y) = closed(x.to_vec(), y.to_vec());
        Table {
            mt: 0,
            q: 0.0,
            x,
            y,
        }
    }

    #[test]
    fn a_table_that_ends_above_zero_is_closed_one_step_beyond() {
        let t = table(&[1.0e6, 2.0e6, 3.0e7], &[0.0, 0.5, 0.25]);
        assert_eq!(t.x, [1.0e6, 2.0e6, 3.0e7, 3.0e7 * (1.0 + STEP)]);
        assert_eq!(t.y, [0.0, 0.5, 0.25, 0.0]);
    }

    #[test]
    fn a_table_that_begins_above_zero_is_opened_one_step_before() {
        let t = table(&[3.0e7, 4.0e7], &[0.3, 0.0]);
        assert_eq!(t.x, [3.0e7 * (1.0 - STEP), 3.0e7, 4.0e7]);
        assert_eq!(t.y, [0.0, 0.3, 0.0]);
    }

    #[test]
    fn a_jump_is_spread_over_one_step_and_keeps_both_sides() {
        let t = table(&[1.0, 2.0, 2.0, 2.0, 3.0], &[0.0, 1.0, 7.0, 4.0, 0.0]);
        assert_eq!(t.x, [1.0, 2.0 * (1.0 - STEP), 2.0, 3.0]);
        assert_eq!(t.y, [0.0, 1.0, 4.0, 0.0]);
    }

    /// The reason for closing a table: on a grid with a point well beyond its
    /// end, the cross section is its own value up to the end and nothing
    /// after, with no ramp between.
    #[test]
    fn a_closed_table_does_not_leak_past_its_end_on_a_coarser_grid() {
        let t = table(&[1.0e6, 3.0e7], &[0.0, 0.25]);
        let grid = [1.0e6, 2.0e7, 3.0e7, 3.0e7 * (1.0 + STEP), 3.2e7, 4.0e7];
        let values = resample(&t, &grid);
        assert_eq!(values[2], 0.25);
        assert_eq!(&values[3..], [0.0, 0.0, 0.0]);
        // And inside it, the line between its own points.
        let expected = 0.25 * (2.0e7 - 1.0e6) / (3.0e7 - 1.0e6);
        assert!((values[1] - expected).abs() < 1e-15);
    }
}
