//! The largest (dominant) contributors to a per-nuclide quantity over a series
//! of steps.
//!
//! A breakdown by nuclide at every step (activity, decay heat, contact dose)
//! has far more entries than a plot can show. The usual reduction keeps the
//! nuclides with the largest peak over the series and sums the rest into one
//! remainder, so the kept series plus the remainder add up to the total at
//! every step.

use std::collections::HashMap;

/// The `count` nuclides with the largest peak over `per_step`, each with its
/// value at every step (0 where a step does not list it), in descending order
/// of peak, ties broken by name. The second element is, at every step, the sum
/// of every nuclide not kept.
pub fn largest_contributors(
    per_step: &[HashMap<String, f64>],
    count: usize,
) -> (Vec<(String, Vec<f64>)>, Vec<f64>) {
    let mut peak: HashMap<&str, f64> = HashMap::new();
    for step in per_step {
        for (name, &v) in step {
            let p = peak.entry(name).or_insert(f64::NEG_INFINITY);
            *p = p.max(v);
        }
    }
    let mut ranked: Vec<(&str, f64)> = peak.into_iter().collect();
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
    fn ranks_by_peak_and_sums_the_rest() {
        let per_step = [
            step(&[("A", 1.0), ("B", 5.0), ("C", 2.0)]),
            step(&[("A", 9.0), ("C", 1.0), ("D", 0.5)]),
        ];
        let (kept, other) = largest_contributors(&per_step, 2);
        assert_eq!(
            kept,
            vec![
                ("A".to_string(), vec![1.0, 9.0]),
                ("B".to_string(), vec![5.0, 0.0])
            ]
        );
        assert_eq!(other, vec![2.0, 1.5]);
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
