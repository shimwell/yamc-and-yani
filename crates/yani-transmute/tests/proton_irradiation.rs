//! A proton irradiation, end to end: an evaluation converted to cross
//! sections and a chain, folded against a beam of one energy, and solved
//! through irradiation and decay.
//!
//! The case is the cyclotron route to Tc99m: Mo100(p,2n) at 16 MeV, from the
//! TENDL-2025 evaluation the converters' tests use, with ENDF/B-VIII.1's decay
//! data for Mo100, Tc99 and Tc99m. It is checked against what the evaluation
//! and the Bateman equations give directly:
//!
//! - the reaction rate is the evaluated cross section at the beam energy
//!   times the flux (a delta-function fold reproduces sigma(E));
//! - the split between Tc99 and Tc99m is the evaluation's MF=10 partials at
//!   that energy;
//! - the Tc99m inventory through one hour of beam and two of decay is the
//!   analytic solution for one production channel and one decay.
//!
//! One test, because the proton settings are the process's.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use yamc_materials::Material;
use yamc_nuclide::config::{Config, CrossSectionSource};
use yani_transmute::{MultigroupSpectrum, TransmuteCase, TransmuteStep};

const MO100: &[u8] =
    include_bytes!("../../yani-convert/tests/fixtures/p-042_Mo_100_tendl-2025_trimmed.endf.xz");
const DECAY: [(&str, &[u8]); 3] = [
    (
        "dec-042_Mo_100.endf",
        include_bytes!("../../endf/fixtures/dec-042_Mo_100.endf.xz"),
    ),
    (
        "dec-043_Tc_099.endf",
        include_bytes!("../../endf/fixtures/dec-043_Tc_099.endf.xz"),
    ),
    (
        "dec-043_Tc_099m1.endf",
        include_bytes!("../../endf/fixtures/dec-043_Tc_099m1.endf.xz"),
    ),
];

/// The beam: 16 MeV, 1e13 protons/cm2/s.
const ENERGY: f64 = 16.0e6;
const FLUX: f64 = 1.0e13;

fn write(dir: &Path, name: &str, compressed: &[u8]) -> String {
    let mut text = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut text).expect("fixture decompresses");
    let path = dir.join(name);
    std::fs::write(&path, text).expect("writes");
    path.to_string_lossy().into_owned()
}

/// The evaluation's proton cross sections and its chain, converted into
/// `dir`: `(proton folder of Mo100, chain root)`.
fn convert(dir: &Path) -> (PathBuf, PathBuf) {
    let proton = write(dir, "p-Mo100.endf", MO100);
    let decay: Vec<String> = DECAY
        .iter()
        .map(|(name, bytes)| write(dir, name, bytes))
        .collect();
    let summary = yamc_convert::proton::convert_proton_xs(
        Path::new(&proton),
        &dir.join("proton"),
        &yamc_convert::entry::Provenance::default(),
    )
    .expect("the cross sections convert");

    let chain = dir.join("chain");
    let provenance = yani_convert::Provenance {
        library: "test".to_string(),
        decay_library: "test".to_string(),
        data_version: "test".to_string(),
        created_utc: String::new(),
        converter: String::new(),
    };
    yani_convert::convert_transmutation_files(
        &decay,
        &[],
        std::slice::from_ref(&proton),
        &[],
        "",
        None,
        None,
        Some(&["decay".to_string(), "proton_reactions".to_string()]),
        &chain,
        &provenance,
    )
    .expect("the chain converts");
    yani_convert::convert_branching_files(
        std::slice::from_ref(&proton),
        endf::PROTON,
        &decay,
        &chain,
        &provenance,
        3000.0,
        1e-3,
    )
    .expect("the branching converts");
    (summary.dir, chain)
}

fn molybdenum() -> Material {
    let mut material = Material::new(
        HashMap::from([("Mo100".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(10.22),
    )
    .expect("a Mo100 material");
    material.set_material_id(7);
    material
}

/// One narrow group at the beam energy: a delta function, as far as a cross
/// section that is linear between its points can tell.
fn beam() -> MultigroupSpectrum {
    MultigroupSpectrum {
        boundaries: vec![ENERGY * (1.0 - 1e-6), ENERGY * (1.0 + 1e-6)],
        masses: vec![1.0],
        flux_error: None,
    }
}

fn schedule() -> Vec<TransmuteStep> {
    vec![
        TransmuteStep {
            dt: 3600.0,
            irradiation: Some((0, FLUX)),
        },
        TransmuteStep {
            dt: 7200.0,
            irradiation: None,
        },
    ]
}

fn atoms(material: &Material, nuclide: &str) -> f64 {
    material.nuclides.get(nuclide).copied().unwrap_or(0.0)
}

#[test]
fn a_proton_beam_makes_tc99m_at_the_evaluations_rate() {
    let scratch = tempfile::tempdir().unwrap();
    let (proton_dir, chain_root) = convert(scratch.path());
    Config::global()
        .set_proton_cross_section_data(CrossSectionSource::Mapping(HashMap::from([(
            "Mo100".to_string(),
            proton_dir.to_string_lossy().into_owned(),
        )])))
        .expect("the proton data is accepted");
    let loaded = yani::load_chain_parts(
        &chain_root.join("decay").to_string_lossy(),
        Some(&chain_root.join("proton_reactions").to_string_lossy()),
        None,
        &[(
            "test",
            &chain_root.join("proton_branching").to_string_lossy(),
        )],
    )
    .expect("the chain loads");

    // What the evaluation gives at the beam energy.
    let evaluation =
        endf::Material::from_file(scratch.path().join("p-Mo100.endf")).expect("parses");
    let sigma = evaluation.mf3(16).unwrap().sigma.eval(ENERGY);
    assert!(sigma > 0.1, "Mo100(p,2n) at 16 MeV is {sigma} b");
    let mf10 = evaluation.mf10(16).expect("the isomer partials");
    let partial = |lfs: i64| {
        mf10.levels
            .iter()
            .find(|level| level.lfs == lfs)
            .expect("the partial")
            .func
            .eval(ENERGY)
    };
    let (ground, isomer) = (partial(0), partial(2));
    let to_isomer = isomer / (ground + isomer);
    assert!(to_isomer > 0.05 && to_isomer < 0.95, "{to_isomer}");

    let mut material = molybdenum();
    material.set_temperature("294");
    let results = yani_transmute::transmute_materials_by(
        endf::PROTON,
        vec![TransmuteCase {
            material: &mut material,
            spectra: vec![beam()],
            steps: schedule(),
            shielding: None,
            product_threshold: yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
        }],
        Arc::clone(&loaded.chain),
        &loaded.branch,
        loaded.parts,
        None,
        None,
        None,
    )
    .expect("the proton irradiation solves");

    // The rate, per target atom per second, and its split.
    let rate = sigma * 1.0e-24 * FLUX;
    let edges = &results.reaction_rates[&7][0]["Mo100"]["(p,2n)"];
    let edge = |target: &str| {
        edges
            .iter()
            .find(|(t, _)| t.as_deref() == Some(target))
            .map(|(_, r)| *r)
            .unwrap_or_else(|| panic!("no (p,2n) edge to {target}: {edges:?}"))
    };
    let total: f64 = edges.iter().map(|(_, r)| r).sum();
    assert!(
        (total / rate - 1.0).abs() < 1e-3,
        "the (p,2n) rate is {total} per atom per second, and the evaluation gives {rate}"
    );
    assert!(
        (edge("Tc99_m1") / total / to_isomer - 1.0).abs() < 2e-3,
        "the share to Tc99m is {}, and the evaluation's partials give {to_isomer}",
        edge("Tc99_m1") / total
    );
    // No neutron reaction is named anywhere.
    for kinds in results.reaction_rates[&7][0].values() {
        assert!(
            kinds.keys().all(|kind| kind.starts_with("(p,")),
            "{kinds:?}"
        );
    }

    // The inventory. Mo100 is removed by every reaction it has at this
    // energy; Tc99m is made at `rate * to_isomer` and decays.
    let states = &results.materials[&7];
    let start = atoms(&states[0], "Mo100");
    let removal: f64 = results.reaction_rates[&7][0]["Mo100"]
        .values()
        .flat_map(|edges| edges.iter().map(|(_, r)| r))
        .sum();
    let half_life = 21624.12;
    let lambda = std::f64::consts::LN_2 / half_life;
    let production = rate * to_isomer;
    let after_beam = start * production / (lambda - removal)
        * ((-removal * 3600.0_f64).exp() - (-lambda * 3600.0_f64).exp());
    let after_decay = after_beam * (-lambda * 7200.0_f64).exp();
    for (state, expected, when) in [
        (&states[1], after_beam, "after the beam"),
        (&states[2], after_decay, "after two hours of decay"),
    ] {
        let found = atoms(state, "Tc99_m1");
        assert!(
            (found / expected - 1.0).abs() < 2e-3,
            "Tc99m {when}: {found} atoms/b-cm, and the Bateman solution gives {expected}"
        );
    }
    // Tc99 gains what Tc99m loses while the beam is off, less the 0.0037% of
    // Tc99m decays that are beta decays to Ru99.
    let gained = atoms(&states[2], "Tc99") - atoms(&states[1], "Tc99");
    let lost = atoms(&states[1], "Tc99_m1") - atoms(&states[2], "Tc99_m1");
    assert!(
        (gained / lost - 0.999963).abs() < 2e-6,
        "{gained} against {lost}"
    );

    // The material is as it was, with the proton data kept beside it for the
    // next run: no neutron data was read or replaced, and the temperature,
    // which does not select proton data, is the caller's.
    assert_eq!(material.temperature(), "294");
    assert!(material.nuclide_data.is_empty());
    assert!(material.proton_data.contains_key("Mo100"));
    for state in states {
        assert!(state.nuclide_data.is_empty());
        assert_eq!(state.temperature(), "294");
    }

    // A thick target: a slab that takes the beam from 16 MeV down to 10,
    // whose atoms see the slowing-down spectrum. The rate per atom is the
    // textbook thick-target integral, the flux over the thickness times the
    // integral of sigma over the stopping power, done here by Simpson's rule
    // on the evaluation's own cross section and the material's own stopping
    // power, with nothing of the group fold in it.
    let slab = material.proton_range(ENERGY).unwrap() - material.proton_range(10.0e6).unwrap();
    assert!(slab > 0.01 && slab < 0.05, "{slab} cm of molybdenum");
    let beam_on_slab =
        yani_transmute::ProtonBeam::new(yani_transmute::BeamEnergy::Single(ENERGY), Some(slab))
            .unwrap();
    let target = beam_on_slab
        .spectrum_in(|| material.element_atom_densities())
        .expect("the slowing-down spectrum");
    let exit = target.exit_energy.unwrap();
    assert!(
        (exit / 10.0e6 - 1.0).abs() < 1e-5,
        "the beam leaves at {exit} eV"
    );
    assert!((target.flux_factor - 1.0).abs() < 1e-5);
    let mf3 = evaluation.mf3(16).unwrap();
    let integrand =
        |e: f64| mf3.sigma.eval(e) * 1.0e-24 / material.proton_stopping_power(e).unwrap();
    let panels = 20_000;
    let h = (ENERGY - exit) / panels as f64;
    let mut integral = integrand(exit) + integrand(ENERGY);
    for i in 1..panels {
        integral += integrand(exit + h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    let thick_rate = FLUX / slab * integral * h / 3.0;
    let thick_results = yani_transmute::transmute_materials_by(
        endf::PROTON,
        vec![TransmuteCase {
            material: &mut material,
            spectra: vec![target.spectrum.clone()],
            steps: vec![TransmuteStep {
                dt: 3600.0,
                irradiation: Some((0, FLUX * target.flux_factor)),
            }],
            shielding: None,
            product_threshold: yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
        }],
        Arc::clone(&loaded.chain),
        &loaded.branch,
        loaded.parts,
        None,
        None,
        None,
    )
    .expect("the thick-target irradiation solves");
    let thick_total: f64 = thick_results.reaction_rates[&7][0]["Mo100"]["(p,2n)"]
        .iter()
        .map(|(_, r)| r)
        .sum();
    assert!(
        (thick_total / thick_rate - 1.0).abs() < 1e-4,
        "the thick-target (p,2n) rate is {thick_total} per atom per second, and the integral \
         of sigma over the stopping power gives {thick_rate}"
    );
    // The cross section peaks inside the window, so the slab's mean rate is
    // not the rate at either end.
    assert!(thick_total != total);

    // What a proton run does not do, and says so.
    let mut refuse = |spectra: Vec<MultigroupSpectrum>, projectile, shielded: bool| {
        yani_transmute::transmute_materials_by(
            projectile,
            vec![TransmuteCase {
                material: &mut material,
                spectra,
                steps: schedule(),
                shielding: shielded.then(|| yani_transmute::Shielding::new(1.0).unwrap()),
                product_threshold: yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
            }],
            Arc::clone(&loaded.chain),
            &loaded.branch,
            loaded.parts,
            None,
            None,
            None,
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
    };
    // A proton chain is not a neutron's.
    let error = refuse(vec![beam()], endf::NEUTRON, false).unwrap_err();
    assert!(
        error.contains("an irradiation by neutrons") && error.contains("(p,"),
        "{error}"
    );
    let error = refuse(vec![beam()], endf::PROTON, true).unwrap_err();
    assert!(error.contains("self-shielding is not supported"), "{error}");
    // Above the evaluation there is no cross section, and no rate is made up.
    let beyond = MultigroupSpectrum {
        boundaries: vec![2.5e8, 2.6e8],
        masses: vec![1.0],
        flux_error: None,
    };
    let error = refuse(vec![beyond], endf::PROTON, false).unwrap_err();
    assert!(error.contains("lies above"), "{error}");
}
