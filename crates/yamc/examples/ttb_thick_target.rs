//! The thick-target bremsstrahlung (TTB) photons yamc banks for one electron
//! of each kinetic energy in each material, as JSON on stdout, for
//! `tools/ttb_benchmark/compare.py` to set against a full electron-transport
//! reference.
//!
//! Per (element, energy): the photon yield above `K_MIN`, the energy they
//! carry, and their spectrum on `tools/ttb_benchmark`'s bins. TTB photons
//! leave along the electron's direction, so the angular distribution is a
//! delta at `cos = 1` and is not printed. Also the collision and radiative
//! stopping powers the tables are built with, in MeV cm2/g, at
//! `STOPPING_MEV`.
//!
//! Run with the photon fixtures fetched (`scripts/fetch_test_fixtures.py`
//! with C, Fe, W and Pb):
//! `cargo run --release -p yamc --example ttb_thick_target > ttb.json`

use std::collections::HashMap;

use rand::SeedableRng;
use yamc_materials::Material;
use yamc_physics::photon::bremsstrahlung::thick_target_bremsstrahlung;
use yamc_physics::util::bank::ParticleBank;

/// Lowest photon energy counted \[eV\].
const K_MIN: f64 = 1.0e4;
/// Log-spaced spectrum bins from `K_MIN` to 20 MeV.
const BINS: usize = 40;
const ELECTRONS: usize = 400_000;
/// (element, nuclide standing for it, density g/cm3)
const TARGETS: [(&str, &str, f64); 4] = [
    ("C", "C12", 2.0),
    ("Fe", "Fe56", 7.874),
    ("W", "W184", 19.3),
    ("Pb", "Pb208", 11.35),
];
const ENERGIES_MEV: [f64; 3] = [1.0, 5.0, 14.0];
const STOPPING_MEV: [f64; 6] = [0.1, 0.3, 1.0, 3.0, 5.0, 14.0];

/// The collision and radiative stopping powers of `m`'s one element, in
/// MeV cm2/g at each of `STOPPING_MEV`, interpolated log-log on the TTB grid.
fn stopping_powers(m: &Material, density: f64) -> (Vec<f64>, Vec<f64>) {
    let (_, el) = &m.cached_elements[0];
    let n = m.cached_atoms_per_barn_cm.as_ref().expect("densities")[&m.cached_elements[0].0];
    let grid = &el.ttb_electron_energy;
    let col = yamc_element::bremsstrahlung::collision_stopping_power(
        grid,
        &[(
            n,
            el.atomic_number,
            &el.n_electrons,
            &el.ionization_energy,
            el.mean_excitation_energy,
        )],
        &[1.0],
        false,
    );
    let rad: Vec<f64> = el.stopping_power_radiative.iter().map(|s| n * s).collect();
    let at = |s: &[f64], e: f64| {
        let i = grid.partition_point(|&g| g <= e).clamp(1, grid.len() - 1);
        let f = (e / grid[i - 1]).ln() / (grid[i] / grid[i - 1]).ln();
        let v = (s[i - 1].ln() + f * (s[i] / s[i - 1]).ln()).exp();
        v / density / 1.0e6
    };
    let pick = |s: &[f64]| STOPPING_MEV.iter().map(|&t| at(s, t * 1.0e6)).collect();
    (pick(&col), pick(&rad))
}

fn edges() -> Vec<f64> {
    let (lo, hi) = (K_MIN.ln(), 2.0e7_f64.ln());
    (0..=BINS)
        .map(|i| (lo + (hi - lo) * i as f64 / BINS as f64).exp())
        .collect()
}

fn material(element: &str, nuclide: &str, density: f64) -> Material {
    let path = yamc_test_cache::element(element)
        .unwrap_or_else(|| panic!("no {element} photon fixture: fetch it first"));
    let mut m = Material::new(
        HashMap::from([(nuclide.to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(density),
    )
    .expect("material");
    m.cached_atoms_per_barn_cm = Some(m.get_atoms_per_barn_cm().expect("densities"));
    m.init_photon_data(&HashMap::from([(element.to_string(), path)]))
        .expect("photon data");
    m
}

fn main() {
    let edges = edges();
    let mut materials: Vec<(&str, Material)> = TARGETS
        .iter()
        .map(|&(el, nuc, rho)| (el, material(el, nuc, rho)))
        .collect();
    // The grids are global and come from any element's data, linear first.
    let first = yamc_element::photon::get_element_by_index(0).expect("an element is loaded");
    yamc_element::photon::set_ttb_e_grid(first.ttb_electron_energy.clone());
    yamc_element::photon::set_ttb_k_grid(first.ttb_photon_energy.clone());
    for (_, m) in &mut materials {
        m.init_bremsstrahlung();
    }
    yamc_element::photon::ensure_ttb_e_grid_log();

    let mut out = Vec::new();
    let mut stopping = Vec::new();
    for ((el, m), &(_, _, rho)) in materials.iter().zip(&TARGETS) {
        let (col, rad) = stopping_powers(m, rho);
        let list = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:e}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        stopping.push(format!(
            "\"{el}\": {{\"collision\": [{}], \"radiative\": [{}]}}",
            list(&col),
            list(&rad)
        ));
        let ttb = m.ttb.as_ref().expect("tables built");
        for &t in &ENERGIES_MEV {
            let mut rng = rand::rngs::StdRng::seed_from_u64(1);
            let mut bank = ParticleBank::new();
            let mut counts = vec![0.0; BINS];
            let (mut n, mut energy) = (0.0, 0.0);
            for _ in 0..ELECTRONS {
                bank.clear();
                thick_target_bremsstrahlung(
                    t * 1.0e6,
                    false,
                    ttb,
                    [0.0; 3],
                    [0.0, 0.0, 1.0],
                    1.0,
                    K_MIN,
                    &mut bank,
                    &mut rng,
                );
                while let Some(p) = bank.pop_particle() {
                    let k = p.energy;
                    let b = edges.partition_point(|&e| e <= k);
                    if (1..=BINS).contains(&b) {
                        counts[b - 1] += 1.0;
                        n += 1.0;
                        energy += k;
                    }
                }
            }
            let per = ELECTRONS as f64;
            let spectrum: Vec<String> = counts.iter().map(|c| format!("{:e}", c / per)).collect();
            out.push(format!(
                "{{\"element\": \"{el}\", \"energy_mev\": {t}, \"yield\": {:e}, \
                 \"radiated_ev\": {:e}, \"spectrum\": [{}]}}",
                n / per,
                energy / per,
                spectrum.join(", ")
            ));
        }
    }
    let edges: Vec<String> = edges.iter().map(|e| format!("{e:e}")).collect();
    let at: Vec<String> = STOPPING_MEV.iter().map(|e| format!("{e}")).collect();
    println!(
        "{{\"k_min_ev\": {K_MIN:e}, \"edges_ev\": [{}], \"stopping_mev\": [{}], \
         \"stopping\": {{{}}}, \"cases\": [\n{}\n]}}",
        edges.join(", "),
        at.join(", "),
        stopping.join(", "),
        out.join(",\n")
    );
}
