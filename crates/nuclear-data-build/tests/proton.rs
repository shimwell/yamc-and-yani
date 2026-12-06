//! The proton parts of a build on real evaluations: the cross-section
//! folders, their read back and index, and the reactions and isomeric
//! branching of an incident proton beside the library's decay data.
//!
//! ENDF/B-VIII.1's Be9 and H3, with their decay evaluations. No NJOY runs: a
//! proton's cross sections are converted as evaluated.

mod common;

use std::path::PathBuf;

use common::Scratch;
use nuclear_data_build::convert::{self, Options, Particle};
use nuclear_data_build::identify::identify;
use nuclear_data_build::recipe::{self, Part, Sublibrary};
use nuclear_data_build::{chain, gates, index, Material};

const BE9: &[u8] = include_bytes!("../../yani-convert/tests/fixtures/p-004_Be_009_endfb81.endf.xz");
const H3: &[u8] = include_bytes!("../../yani-convert/tests/fixtures/p-001_H_003_endfb81.endf.xz");
const DECAY_BE9: &[u8] = include_bytes!("../../yani-convert/tests/fixtures/dec-004_Be_009.endf.xz");
const DECAY_H3: &[u8] = include_bytes!("../../yani-convert/tests/fixtures/dec-001_H_003.endf.xz");

const RELEASE: &str = "2026-12-06";
const CONVERTER: &str = "yani-python 0.0.0.dev0 (core 0123abc)";

fn unxz(compressed: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    std::io::Read::read_to_end(&mut lzma_rust2::XzReader::new(compressed, true), &mut out).unwrap();
    out
}

/// The sources folder of a library with two proton evaluations and their
/// decay data, as the extract stage leaves it.
fn materials(scratch: &Scratch) -> Vec<Material> {
    let mut folders: Vec<(Sublibrary, PathBuf)> = Vec::new();
    for (sub, name, xz) in [
        (Sublibrary::Proton, "p-004_Be_009.endf", BE9),
        (Sublibrary::Proton, "p-001_H_003.endf", H3),
        (Sublibrary::Decay, "dec-004_Be_009.endf", DECAY_BE9),
        (Sublibrary::Decay, "dec-001_H_003.endf", DECAY_H3),
    ] {
        let dir = scratch.dir(&format!("sources/{}", sub.dir()));
        std::fs::write(dir.join(name), unxz(xz)).unwrap();
        if !folders.iter().any(|(s, _)| *s == sub) {
            folders.push((sub, dir));
        }
    }
    identify(&folders).unwrap()
}

fn options(particles: &[Particle]) -> Options<'_> {
    Options {
        library: "endf-b8.1",
        release: RELEASE,
        converter: CONVERTER,
        njoy_exec: "njoy",
        temperatures: &[293.6],
        particles,
        nuclides: None,
        tabulations: None,
        memory_budget: None,
        workers: Some(2),
        stop: None,
        progress: None,
    }
}

fn json(path: &std::path::Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn proton_evaluations_are_identified_by_their_sublibrary() {
    let scratch = Scratch::new("proton-identify");
    let found = materials(&scratch);
    let protons: Vec<&str> = found
        .iter()
        .filter(|m| m.sublibrary == Sublibrary::Proton)
        .map(|m| m.name.as_str())
        .collect();
    assert_eq!(protons, ["Be9", "H3"]);
    assert!(found
        .iter()
        .filter(|m| m.sublibrary == Sublibrary::Proton)
        .all(|m| m.header.nsub == 10010));
}

/// A proton evaluation in the neutron folder is another sublibrary's, and is
/// refused by its NSUB before anything reads its MTs as a neutron's.
#[test]
fn a_proton_evaluation_among_the_neutron_files_is_refused() {
    let scratch = Scratch::new("proton-misfiled");
    let dir = scratch.dir("sources/neutron");
    std::fs::write(dir.join("n-004_Be_009.endf"), unxz(BE9)).unwrap();
    let err = identify(&[(Sublibrary::Neutron, dir)]).unwrap_err();
    assert!(
        err.contains("is NSUB 10010, not the neutron sublibrary (NSUB 10)"),
        "{err}"
    );
}

#[test]
fn the_proton_folders_convert_read_back_and_index() {
    let scratch = Scratch::new("proton-convert");
    let found = materials(&scratch);
    let root = scratch.dir("lib");
    let particles = [Particle::Proton];
    let got = convert::convert(&found, &root, &options(&particles)).unwrap();
    let both: std::collections::BTreeSet<String> =
        ["proton/Be9", "proton/H3"].map(String::from).into();
    assert_eq!(got.converted, both);
    assert!(got.failed.is_empty() && got.reused.is_empty());

    for name in ["Be9", "H3"] {
        let dir = root.join(format!("proton/{name}.arrow"));
        for table in ["nuclide.arrow", "energy.arrow", "reactions.arrow"] {
            assert!(dir.join(table).is_file(), "{name}: {table} is missing");
        }
        // None of a neutron folder's transport tables.
        assert!(!dir.join("products.arrow").exists());
        let marker = json(&dir.join("version.json"));
        assert_eq!(marker["particle"], "proton");
        assert_eq!(marker["library"], "endf-b8.1");
        assert_eq!(marker["data_version"], RELEASE);
        assert_eq!(marker["converter"], CONVERTER);
    }

    // A rerun keeps what is finished.
    let again = convert::convert(&found, &root, &options(&particles)).unwrap();
    assert_eq!(again.reused, both);
    assert!(again.converted.is_empty());

    assert_eq!(gates::read_back(&root, &particles, 2, u64::MAX).unwrap(), 2);
    assert_eq!(
        index::write(&root, Particle::Proton, "endf-b8.1").unwrap(),
        2
    );
    let listed = json(&root.join("proton/index.json"));
    assert_eq!(listed["particle"], "proton");
    assert_eq!(listed["library"], "endf-b8.1");
    assert_eq!(listed["temperatures"], serde_json::json!(["0K"]));
    assert_eq!(listed["full_mask"], 1);
    let nuclides = listed["nuclides"].as_object().unwrap();
    assert_eq!(nuclides.keys().collect::<Vec<_>>(), ["Be9", "H3"]);
    // Elastic scattering (MT=2) is not a cross section a fold reads.
    for (name, entry) in nuclides {
        let mts = entry["mts"].as_array().unwrap();
        assert!(!mts.is_empty(), "{name}");
        assert!(!mts.contains(&serde_json::json!(2)), "{name}: {mts:?}");
        assert!(entry.get("masks").is_none(), "{name}");
    }
}

/// A folder that says nothing of its particle would be read as a neutron's,
/// so the read back refuses a proton folder without its marker.
#[test]
fn a_proton_folder_without_its_particle_marker_does_not_read_back() {
    let scratch = Scratch::new("proton-marker");
    let found = materials(&scratch);
    let root = scratch.dir("lib");
    let particles = [Particle::Proton];
    convert::convert(&found, &root, &options(&particles)).unwrap();
    let path = root.join("proton/Be9.arrow/version.json");
    let mut marker = json(&path);
    marker.as_object_mut().unwrap().remove("particle");
    std::fs::write(&path, marker.to_string()).unwrap();
    let err = gates::read_back(&root, &particles, 2, u64::MAX).unwrap_err();
    assert!(
        err.contains("Be9.arrow") && err.contains("\"proton\""),
        "{err}"
    );
}

#[test]
fn the_proton_chain_is_built_beside_the_decay_data_and_loads_with_it() {
    let scratch = Scratch::new("proton-chain");
    let found = materials(&scratch);
    let root = scratch.dir("lib");
    let recipe = recipe::recipe("endf-b8.1").unwrap();
    let parts = [Part::Decay, Part::ProtonReactions, Part::ProtonBranching];
    let built = chain::build(
        &found,
        &root,
        recipe,
        &parts,
        RELEASE,
        "2026-12-06T00:00:00Z",
        CONVERTER,
    )
    .unwrap();
    assert_eq!(built.subsections, parts);
    for (folder, table) in [
        ("decay", "nuclides.arrow"),
        ("proton_reactions", "reactions.arrow"),
        ("proton_branching", "branching.arrow"),
    ] {
        let path = root.join(format!("transmutation/{folder}.arrow/{table}"));
        assert!(path.is_file(), "{} is missing", path.display());
    }
    // A neutron's subsections are not written from proton evaluations.
    assert!(!root.join("transmutation/reactions.arrow").exists());
    assert!(!root.join("transmutation/branching.arrow").exists());

    let provenance = json(&root.join("transmutation/proton_reactions.arrow/provenance.json"));
    assert_eq!(provenance["subsection"], "proton_reactions");
    assert_eq!(provenance["library"], "endf-b8.1");
    gates::chain(&root, &parts).unwrap();
}

/// The proton parts alone: a library's proton parts are added to a release
/// that has none by building these three and carrying the rest.
#[test]
fn the_proton_chain_parts_build_without_the_neutron_ones() {
    let scratch = Scratch::new("proton-chain-alone");
    let found = materials(&scratch);
    let root = scratch.dir("lib");
    let recipe = recipe::recipe("endf-b8.1").unwrap();
    let parts = [Part::ProtonReactions, Part::ProtonBranching];
    let built = chain::build(
        &found,
        &root,
        recipe,
        &Part::PROTON,
        RELEASE,
        "2026-12-06T00:00:00Z",
        CONVERTER,
    )
    .unwrap();
    assert_eq!(built.subsections, parts);
    assert!(!root.join("transmutation/decay.arrow").exists());
    gates::chain(&root, &parts).unwrap();
}

#[test]
fn a_library_without_proton_evaluations_builds_no_proton_chain() {
    let scratch = Scratch::new("proton-chain-none");
    let found: Vec<Material> = materials(&scratch)
        .into_iter()
        .filter(|m| m.sublibrary != Sublibrary::Proton)
        .collect();
    let root = scratch.dir("lib");
    let recipe = recipe::recipe("endf-b8.1").unwrap();
    let err = chain::build(
        &found,
        &root,
        recipe,
        &[Part::ProtonReactions],
        RELEASE,
        "2026-12-06T00:00:00Z",
        CONVERTER,
    )
    .unwrap_err();
    assert!(
        err.contains("proton_reactions subsection is built from proton evaluations"),
        "{err}"
    );
}
