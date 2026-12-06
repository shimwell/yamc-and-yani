//! An incident-proton sublibrary converts to a reactions subsection of its
//! own: the reactions are the proton's, `(p,n)` and not `(n,p)`.
//!
//! The fixtures are two proton evaluations cut down with
//! `tools/trim_endf.py` and `tools/drop_mf6_distributions.py`, which leaves
//! each MF=6 product's yield and replaces its energy-angle distribution with
//! LAW=0:
//!
//! - TENDL-2025 Mo100, the layout of its neutron files: explicit reactions
//!   to 30 MeV (MT=4 `(p,n)`, 16, 102 and 103, the proton's inelastic
//!   scattering, are kept), MT=5 with MF=6 residual yields above, and the
//!   isomers of Tc99 from `(p,2n)` in MF=8 and MF=10.
//! - JENDL-5 Li7, a light target given as levels: MT=50 `(p,n0)`, 650
//!   `(p,d0)` and 800 `(p,a0)`, with MT=5 for the rest.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use arrow_array::{Array, Float64Array, StringArray};

const MO100: &[u8] = include_bytes!("fixtures/p-042_Mo_100_tendl-2025_trimmed.endf.xz");
const LI7: &[u8] = include_bytes!("fixtures/p-003_Li_007_jendl-5_trimmed.endf.xz");
const NEUTRON_NB93: &[u8] = include_bytes!("fixtures/n-041_Nb_093_tendl-2025_trimmed.endf.xz");

fn text(compressed: &[u8]) -> String {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut out).expect("fixture decompresses");
    String::from_utf8(out).expect("UTF-8")
}

/// A scratch directory holding the named fixtures as files.
fn scratch(test: &str, fixtures: &[(&str, &[u8])]) -> (PathBuf, Vec<String>) {
    let dir = std::env::temp_dir().join(format!("yani-proton-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files = fixtures
        .iter()
        .map(|(name, bytes)| {
            let path = dir.join(name);
            std::fs::write(&path, text(bytes)).unwrap();
            path.to_string_lossy().to_string()
        })
        .collect();
    (dir, files)
}

fn provenance() -> yani_convert::Provenance {
    yani_convert::Provenance {
        library: "test".to_string(),
        decay_library: String::new(),
        data_version: "test".to_string(),
        created_utc: String::new(),
        converter: String::new(),
    }
}

/// One reactions row: its kind, target and Q.
type Row = (String, Option<String>, f64);

/// The rows of a `reactions.arrow`, by parent.
fn reactions(file: &Path) -> BTreeMap<String, Vec<Row>> {
    let reader =
        arrow_ipc::reader::FileReader::try_new(std::fs::File::open(file).unwrap(), None).unwrap();
    let mut out: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for batch in reader {
        let batch = batch.unwrap();
        let strings = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .clone()
        };
        let (nuclide, kind, target) = (strings("nuclide"), strings("type"), strings("target"));
        let q = batch
            .column_by_name("Q")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .clone();
        for i in 0..batch.num_rows() {
            out.entry(nuclide.value(i).to_string()).or_default().push((
                kind.value(i).to_string(),
                (!target.is_null(i)).then(|| target.value(i).to_string()),
                q.value(i),
            ));
        }
    }
    out
}

fn convert_reactions(test: &str, fixtures: &[(&str, &[u8])]) -> (PathBuf, usize) {
    let (dir, files) = scratch(test, fixtures);
    let out = dir.join("out");
    let nuclides = yani_convert::convert_transmutation_files(
        &[],
        &[],
        &files,
        &[],
        "",
        None,
        None,
        Some(&["proton_reactions".to_string()]),
        &out,
        &provenance(),
    )
    .expect("converts");
    (out, nuclides)
}

/// Mo100's explicit reactions are the proton's: a neutron out makes
/// technetium, with the reaction's own Q, and nothing is named for a neutron.
/// MT=103, a proton out, leaves Mo100 as it was and is no reaction of the
/// chain.
#[test]
fn a_tendl_proton_evaluation_gives_the_protons_reactions() {
    let (out, _) = convert_reactions("mo100", &[("p-Mo100.endf", MO100)]);
    let rows = reactions(&out.join("proton_reactions/reactions.arrow"));
    let mo100 = &rows["Mo100"];

    let explicit: Vec<(&str, Option<&str>, f64)> = mo100
        .iter()
        .filter(|r| r.0 != "(p,X)")
        .map(|r| (r.0.as_str(), r.1.as_deref(), r.2))
        .collect();
    assert_eq!(
        explicit,
        [
            ("(p,n)", Some("Tc100"), -9.544251e5),
            ("(p,2n)", Some("Tc99"), -7.718823e6),
            ("(p,gamma)", Some("Tc101"), 7.440533e6),
        ]
    );
    assert!(mo100.iter().all(|r| r.0.starts_with("(p,")));

    // Above 30 MeV everything is MT=5, whose residuals MF=6 gives: the
    // products of a proton on Mo100 run from technetium down, and hydrogen
    // and helium are left in the inventory.
    let anything: Vec<&str> = mo100
        .iter()
        .filter(|r| r.0 == "(p,X)")
        .filter_map(|r| r.1.as_deref())
        .collect();
    for product in [
        "Tc99", "Tc97", "Mo99", "Nb97", "H1", "H2", "H3", "He3", "He4",
    ] {
        assert!(anything.contains(&product), "no (p,X) row for {product}");
    }
    // Nothing beyond the compound nucleus, Tc101: a product with more
    // charge or mass than the target and the proton have between them would
    // be a neutron's list read as a proton's, or the reverse.
    assert!(anything.contains(&"Tc101"));
    assert!(!anything.contains(&"Tc102") && !anything.contains(&"Ru101"));

    // The balance is of the target plus a proton, so a list that conserves is
    // not reported as losing a unit of charge.
    let record: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("proton_reactions/provenance.json")).unwrap(),
    )
    .unwrap();
    let mt5 = &record["mt5"];
    assert!(mt5["conservation"]["Mo100"].is_object(), "{mt5}");
    let listed = |key: &str| {
        mt5[key].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|e| e["nuclide"] == "Mo100" || e == "Mo100")
        })
    };
    assert!(!listed("not_conserving"), "{mt5}");
    assert!(!listed("residual_not_given"), "{mt5}");
}

/// JENDL-5 gives Li7's two-body reactions as levels, which are the reaction
/// their MT run belongs to: MT=50 is `(p,n)` to the ground state of Be7.
#[test]
fn a_light_targets_levels_are_the_reaction_they_are_levels_of() {
    let (out, _) = convert_reactions("li7", &[("p-Li7.endf", LI7)]);
    let rows = reactions(&out.join("proton_reactions/reactions.arrow"));
    let explicit: Vec<(&str, Option<&str>, f64)> = rows["Li7"]
        .iter()
        .filter(|r| r.0 != "(p,X)")
        .map(|r| (r.0.as_str(), r.1.as_deref(), r.2))
        .collect();
    assert_eq!(
        explicit,
        [
            ("(p,n)", Some("Be7"), -1.644258e6),
            ("(p,d)", Some("Li6"), -5.025447e6),
            ("(p,a)", Some("He4"), 1.734724e7),
        ]
    );
}

/// The isomers a proton reaction leaves are filed under the proton's name
/// for it: Mo100(p,2n) to Tc99 and Tc99m, the route to the medical isotope.
#[test]
fn a_proton_reactions_isomers_are_filed_under_its_own_name() {
    let (dir, files) = scratch("branching", &[("p-Mo100.endf", MO100)]);
    let out = dir.join("out");
    let stats = yani_convert::convert_branching_files(
        &files,
        endf::PROTON,
        &[],
        &out,
        &provenance(),
        3000.0,
        1e-3,
    )
    .expect("converts");
    assert_eq!(stats.parents, 1);

    let reader = arrow_ipc::reader::FileReader::try_new(
        std::fs::File::open(out.join("proton_branching/branching.arrow")).unwrap(),
        None,
    )
    .unwrap();
    let mut rows: Vec<(String, String, String)> = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let strings = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .clone()
        };
        let (nuclide, reaction, target) =
            (strings("nuclide"), strings("reaction"), strings("target"));
        for i in 0..batch.num_rows() {
            rows.push((
                nuclide.value(i).to_string(),
                reaction.value(i).to_string(),
                target.value(i).to_string(),
            ));
        }
    }
    assert!(!rows.is_empty());
    assert!(
        rows.iter().all(|r| r.0 == "Mo100" && r.1 == "(p,2n)"),
        "{rows:?}"
    );
    // The ground state and the second level, Tc99m at 142.7 keV, which is
    // written as the evaluation gives it: with no decay data here to name
    // the isomer, a run names it against the decay data it is given.
    let targets: Vec<&str> = rows.iter().map(|r| r.2.as_str()).collect();
    assert_eq!(targets, ["Tc99", "Tc99@L2"]);

    // Named as a neutron's, the same file is refused: its MT=16 would be
    // filed as `(n,2n)`.
    let error = yani_convert::convert_branching_files(
        &files,
        endf::NEUTRON,
        &[],
        &dir.join("as-neutron"),
        &provenance(),
        3000.0,
        1e-3,
    )
    .expect_err("a proton evaluation among a neutron's is refused")
    .to_string();
    assert!(
        error.contains("an incident proton evaluation among an incident neutron's"),
        "{error}"
    );
    assert!(!dir.join("as-neutron/branching").exists());
}

/// A proton's reactions are written to a subsection of their own, and the
/// neutron's name for its is refused rather than taken to mean it: a folder
/// named `reactions` is what a neutron irradiation reads.
#[test]
fn a_protons_reactions_are_not_written_under_the_neutrons_name() {
    let (dir, files) = scratch("named", &[("p-Mo100.endf", MO100)]);
    let convert = |subsections: Option<&[String]>| {
        yani_convert::convert_transmutation_files(
            &[],
            &[],
            &files,
            &[],
            "",
            None,
            None,
            subsections,
            &dir.join("out"),
            &provenance(),
        )
    };
    let message = convert(Some(&["reactions".to_string()]))
        .expect_err("the neutron's subsection is refused")
        .to_string();
    assert!(message.contains("incident neutron"), "{message}");
    assert!(message.contains("\"proton_reactions\""), "{message}");
    assert!(!dir.join("out/reactions").exists());
}

/// An MT means a different reaction to each projectile, so one subsection
/// cannot hold both: Nb93's MT=103 is `(n,p)` and Mo100's the proton's
/// inelastic scattering.
#[test]
fn neutron_and_proton_evaluations_are_not_mixed() {
    let (dir, files) = scratch(
        "mixed",
        &[("n-Nb93.endf", NEUTRON_NB93), ("p-Mo100.endf", MO100)],
    );
    let err = yani_convert::convert_transmutation_files(
        &[],
        &[],
        &files,
        &[],
        "",
        None,
        None,
        Some(&["proton_reactions".to_string()]),
        &dir.join("out"),
        &provenance(),
    )
    .expect_err("two projectiles are refused");
    let message = err.to_string();
    assert!(message.contains("more than one projectile"), "{message}");
    assert!(message.contains("n-Nb93.endf"), "{message}");
    assert!(message.contains("p-Mo100.endf"), "{message}");
}
