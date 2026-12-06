//! A proton evaluation converts to a folder the neutron loader reads, and the
//! cross sections it reads back are the evaluation's own.
//!
//! The fixtures are the two the chain converter's proton tests use
//! (`yani-convert/tests/proton_reactions.rs`): TENDL-2025 Mo100, explicit
//! reactions to 30 MeV and MT=5 above, and JENDL-5 Li7, a light target given
//! as levels.

use std::collections::HashSet;
use std::path::PathBuf;

use endf::Material;
use yamc_convert::entry::Provenance;
use yamc_convert::proton::{convert_proton_xs, LINEARIZE_TOLERANCE, STEP, TEMPERATURE};
use yamc_nuclide::LoadScope;

const MO100: &[u8] =
    include_bytes!("../../yani-convert/tests/fixtures/p-042_Mo_100_tendl-2025_trimmed.endf.xz");
const LI7: &[u8] =
    include_bytes!("../../yani-convert/tests/fixtures/p-003_Li_007_jendl-5_trimmed.endf.xz");
const NEUTRON_NB93: &[u8] =
    include_bytes!("../../yani-convert/tests/fixtures/n-041_Nb_093_tendl-2025_trimmed.endf.xz");

/// The fixture as a file in a scratch directory, with the directory.
fn tape(name: &str, compressed: &[u8]) -> (tempfile::TempDir, PathBuf) {
    let mut text = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut text).expect("fixture decompresses");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = dir.path().join(name);
    std::fs::write(&path, text).expect("writes");
    (dir, path)
}

fn provenance() -> Provenance {
    Provenance {
        library: "test".to_string(),
        data_version: "test".to_string(),
        ..Provenance::default()
    }
}

/// The evaluation's own cross section at `energy`: its MF=3 table under its
/// own interpolation law, and nothing outside the table.
fn evaluated(material: &Material, mt: i32, energy: f64) -> f64 {
    let sigma = &material.mf3(mt).expect("the section").sigma;
    if energy < sigma.x[0] || energy > sigma.x[sigma.x.len() - 1] {
        0.0
    } else {
        sigma.eval(energy)
    }
}

/// Energies to compare at: every point of the evaluation's tables, the
/// midpoint of every interval, and a step's width either side of 30 MeV.
fn probes(material: &Material, mts: &[i32]) -> Vec<f64> {
    let mut out = vec![3.0e7 * (1.0 - 3.0 * STEP), 3.0e7 * (1.0 + 3.0 * STEP)];
    for &mt in mts {
        let x = &material.mf3(mt).expect("the section").sigma.x;
        out.extend(x.iter().copied());
        out.extend(x.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    }
    out
}

#[test]
fn the_loader_reads_back_the_evaluations_cross_sections() {
    let (_scratch, path) = tape("p-Mo100.endf", MO100);
    let out = tempfile::tempdir().unwrap();
    let summary = convert_proton_xs(&path, out.path(), &provenance()).expect("converts");
    assert_eq!(summary.name, "Mo100");
    assert_eq!(summary.reactions, [4, 5, 16, 102, 103]);
    assert!(summary.synthesized.is_empty(), "{:?}", summary.synthesized);
    assert_eq!(summary.dir, out.path().join("Mo100.arrow"));

    let material = Material::from_file(&path).unwrap();
    let mts: HashSet<i32> = summary.reactions.iter().copied().collect();
    let nuclide =
        yamc_nuclide::nuclide_loader::load_nuclide(&summary.dir, &LoadScope::activation(mts))
            .expect("the neutron loader reads a proton folder");
    assert_eq!(nuclide.name.as_deref(), Some("Mo100"));
    assert_eq!(
        nuclide.available_temperatures,
        [TEMPERATURE.trim_end_matches('K')]
    );
    let reactions = nuclide
        .reactions_for_temp(TEMPERATURE.trim_end_matches('K'))
        .expect("the one temperature");

    let energies = probes(&material, &summary.reactions);
    let mut compared = 0;
    for &mt in &summary.reactions {
        let reaction = &reactions[&mt];
        for &energy in &energies {
            // Inside a step the two are different by construction.
            let near_a_step = material.mf3(mt).unwrap().sigma.x.iter().any(|&x| {
                (energy - x).abs() <= 2.0 * STEP * x
                    && (evaluated(&material, mt, x * (1.0 - 2.0 * STEP))
                        - evaluated(&material, mt, x * (1.0 + 2.0 * STEP)))
                    .abs()
                        > 1e-6
            });
            if near_a_step {
                continue;
            }
            let expected = evaluated(&material, mt, energy);
            let read = reaction.cross_section_at(energy).unwrap_or(0.0);
            assert!(
                (read - expected).abs() <= LINEARIZE_TOLERANCE * expected.abs() + 1e-12,
                "MT={mt} at {energy} eV: read {read}, the evaluation gives {expected}"
            );
            compared += 1;
        }
    }
    assert!(compared > 500, "only {compared} points were compared");

    // The step at 30 MeV, which is the point of closing the tables: (p,2n) is
    // the evaluation's value just below and nothing just above, and MT=5 the
    // reverse.
    let (below, above) = (3.0e7 * (1.0 - 3.0 * STEP), 3.0e7 * (1.0 + 3.0 * STEP));
    let p2n = &reactions[&16];
    assert!(p2n.cross_section_at(below).unwrap() > 1e-3);
    assert_eq!(p2n.cross_section_at(above).unwrap_or(0.0), 0.0);
    assert_eq!(p2n.cross_section_at(3.5e7).unwrap_or(0.0), 0.0);
    let anything = &reactions[&5];
    assert_eq!(anything.cross_section_at(below).unwrap_or(0.0), 0.0);
    assert!(anything.cross_section_at(above).unwrap() > 0.1);
}

#[test]
fn a_reaction_given_only_as_levels_gets_its_sum() {
    let (_scratch, path) = tape("p-Li7.endf", LI7);
    let out = tempfile::tempdir().unwrap();
    let summary = convert_proton_xs(&path, out.path(), &provenance()).expect("converts");
    assert_eq!(summary.name, "Li7");
    assert_eq!(summary.reactions, [5, 50, 650, 800]);
    // (p,n), (p,d) and (p,a), each from its one level.
    assert_eq!(summary.synthesized, [4, 104, 107]);

    let mts: HashSet<i32> = [4, 50, 104, 650, 107, 800].into();
    let nuclide =
        yamc_nuclide::nuclide_loader::load_nuclide(&summary.dir, &LoadScope::activation(mts))
            .expect("loads");
    let reactions = nuclide
        .reactions_for_temp("0")
        .expect("the one temperature");
    for (sum, level) in [(4, 50), (104, 650), (107, 800)] {
        let (sum, level) = (&reactions[&sum], &reactions[&level]);
        assert!(sum.redundant && !level.redundant);
        assert_eq!(sum.q_value, level.q_value);
        let mut peak: f64 = 0.0;
        for i in 0..400 {
            let energy = 1.0e5 * 1.02f64.powi(i);
            let (s, l) = (
                sum.cross_section_at(energy).unwrap_or(0.0),
                level.cross_section_at(energy).unwrap_or(0.0),
            );
            assert_eq!(s, l, "at {energy} eV");
            peak = peak.max(s);
        }
        assert!(peak > 0.0);
    }
    // Li7(p,n)Be7 opens at 1.88 MeV.
    let pn = &reactions[&4];
    assert_eq!(pn.cross_section_at(1.8e6).unwrap_or(0.0), 0.0);
    assert!(pn.cross_section_at(2.3e6).unwrap() > 0.1);
}

#[test]
fn the_folder_says_whose_cross_sections_it_holds() {
    let (_scratch, path) = tape("p-Li7.endf", LI7);
    let out = tempfile::tempdir().unwrap();
    let summary = convert_proton_xs(&path, out.path(), &provenance()).expect("converts");
    let marker: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(summary.dir.join("version.json")).unwrap())
            .unwrap();
    assert_eq!(marker["particle"], "proton");
    assert_eq!(marker["library"], "test");
    assert!(marker["reaction_ranges"].is_object(), "{marker}");
}

#[test]
fn a_neutron_evaluation_is_refused() {
    let (_scratch, path) = tape("n-Nb93.endf", NEUTRON_NB93);
    let out = tempfile::tempdir().unwrap();
    let error = convert_proton_xs(&path, out.path(), &provenance())
        .expect_err("a neutron evaluation is not a proton's")
        .to_string();
    assert!(error.contains("has NSUB=10010"), "{error}");
    assert!(error.ends_with("this one has NSUB=10"), "{error}");
    assert!(std::fs::read_dir(out.path()).unwrap().next().is_none());
}
