//! H1's capture photon through the real NJOY (issue #101).
//!
//! `synthetic-law2-photon.endf` gives the photon as JENDL-5 does, MF=6 LAW=2
//! at incident energies up to 200 MeV (see `tools/make_law2_photon_endf.py`).
//! ACER writes it with zero probability from 0.0253 eV up, which the converter
//! refuses to publish; the conversion takes the line from the evaluation
//! instead, so `heating-local` gets the 2.2233 MeV each capture emits. Skips
//! without `njoy` on PATH.

use std::collections::HashSet;

use yamc_convert::entry::{convert_neutron_transport, Provenance, Source};
use yamc_nuclide::heating_local::capture_photon_gap_at;
use yamc_nuclide::load_scope::LoadScope;
use yamc_nuclide::nuclide_arrow::read_nuclide_from_arrow;

const EVALUATION: &[u8] = include_bytes!("../../endf/fixtures/synthetic-law2-photon.endf.xz");

#[test]
fn a_law_2_capture_photon_carries_its_energy() {
    if std::process::Command::new("njoy")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("SKIP: no njoy on PATH; this test checked nothing");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("synthetic-law2-photon.endf");
    let mut text = Vec::new();
    lzma_rs::xz_decompress(&mut &EVALUATION[..], &mut text).expect("fixture decompresses");
    std::fs::write(&path, text).expect("fixture is written");

    let dir = convert_neutron_transport(
        &Source::Endf {
            path: &path,
            njoy_exec: "njoy",
            temperatures: vec![294.0],
        },
        tmp.path(),
        &Provenance::default(),
        false,
    )
    .expect("the conversion restores the photon ACER zeroed");

    let scope = LoadScope::full().with_temperatures(Some(HashSet::from(["294".to_string()])));
    let n = read_nuclide_from_arrow(&dir, &scope).expect("the conversion loads");
    let grid = n.energy.as_ref().unwrap()[&n.loaded_temperatures[0]]
        .as_slice()
        .to_vec();
    let awr = n.atomic_weight_ratio.unwrap();
    for e in [1e-5, 0.0253, 1.0, 1e3, 1e6] {
        let gap = capture_photon_gap_at(&n.reactions[0], &grid, awr, e).expect("capture");
        // The line at AWP + awr/(awr+1) E, at the grid point at or below e.
        let line = 2.2233e6 + awr / (awr + 1.0) * gap.energy;
        assert!(
            (gap.from_products - line).abs() < 1.0,
            "{} eV of photons per capture at {e} eV, not {line}",
            gap.from_products
        );
    }
}
