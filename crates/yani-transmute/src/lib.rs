//! Transmutation and activation driver over the [`yani`] solver.
//!
//! Takes a material, an irradiation schedule and a neutron spectrum (supplied
//! by the caller, or accumulated during transport by [`TransmutationTallies`])
//! and steps the inventory forward: collapse the spectrum against the
//! pointwise cross sections, build the reaction rates, hand the matrix to
//! CRAM, write the new composition back.
//!
//! Nothing here knows about transport, geometry or tallies as such. The
//! transport-coupled entry point (`Model::transmute`, which runs a transport
//! solve per timestep) stays in `yamc`, as does the MPI communicator whose
//! collectives [`TransmutationTallies::reduce_across_ranks`] drives through
//! [`CollectiveOps`].

pub mod branching_rule;
pub mod contributors;
pub mod cooling_time;
pub mod coupled_uncertainty;
pub mod covariance_fold;
pub mod covariance_provenance;
pub mod covariance_sample;
pub mod cross_material;
pub mod damage;
pub mod data_gaps;
mod decay_branching_uncertainty;
pub mod derived;
mod fission_yield_uncertainty;
pub mod flux_uncertainty;
mod gas;
mod history_statistics;
mod isomer_branching_uncertainty;
mod joint_fit;
mod material_transmute;
pub mod multigroup;
pub mod n1s_uncertainty;
pub mod nearest_correlation;
pub mod processing;
pub mod proton_beam;
pub mod quantity;
mod replica_inventories;
pub mod resonance_rates;
pub mod resonance_sampling;
mod results;
pub mod results_arrow;
mod schedule;
pub mod screening;
pub mod self_shielding;
mod serde_remote;
pub mod shielded_replicas;
pub mod statistical;
pub mod step_estimate;
mod transmutation;
mod transmutation_stepper;
mod transmutation_tallies;
pub mod uncertainty;
pub mod xs_perturbation;

/// The temperature label `material`'s cross sections are read at.
///
/// The material's own label. Every transmutation entry point resolves and
/// loads it before any rate is collapsed ([`preload_activation_data`]), by the
/// rule transport applies (`Material::try_resolve_temperature`): the
/// temperature the material was given, else the only one its data carries,
/// else 294 K. Each nuclide then holds reactions at it, blended from the two
/// temperatures either side where its data only brackets it, or the run is
/// refused naming the nuclide that cannot serve it. That is what makes the
/// choice the same on every run and backed by reactions.
///
/// A material handed straight to a collapse without going through an entry
/// point is read where the same rule puts it (`Material::resolved_temperature`),
/// and `None` where the rule cannot place it. There is no per-nuclide default.
/// The lowest temperature a nuclide had loaded used to stand in for an unset
/// one, which read ENDF/B-VIII.1 Fe56 and TENDL-2017 U235 at 250 K, the lowest
/// they carry, where transport runs the same material at 294 K.
pub(crate) fn temperature_of(material: &yamc_materials::Material) -> Option<String> {
    if material.temperature().is_empty() {
        material.resolved_temperature(None).ok()
    } else {
        Some(material.temperature().to_string())
    }
}
// Re-export from yani (cram, chain, matrix now live there)
pub use yani::{
    build_matrix, build_matrix_triplets, cram48, cram48_sparse, load_chain_parts, ChainNuclide,
    ChainReaction, FissionYieldWeights, LoadedChain, ReactionRates,
};

pub use branching_rule::{
    BranchingChannel, BranchingReport, BranchingState, DroppedChannel, UnmodelledRate,
    BRANCHING_RATE_TOLERANCE,
};
pub use isomer_branching_uncertainty::IsomerIntervalProductions;
pub use material_transmute::{
    activation_mts, apply_coupled_branching, data_releases_read, preload_activation_data,
    screen_activation_products, transmute_material, transmute_material_shielded,
    transmute_materials, transmute_materials_by, transport_cross_material, transport_replicas,
    CoupledDiagnostics, MultigroupSpectrum, TransmuteCase, TransmuteStep, TransportTallied,
};

/// Load the transmutation chain a calculation of `chain_use` reads, from the
/// configured per-subsection sources (`yamc.transmutation_decay_data` /
/// `_reactions` / `_fission_yields`).
///
/// There is no default library: a source `chain_use` reads that is unset is
/// refused before anything is resolved or downloaded, naming each such
/// setting (see [`yamc_nuclide::config::Config::transmutation_sources`]).
/// What loads is [`load_chain_sources`].
pub fn load_configured_chain(
    chain_use: yamc_nuclide::config::ChainUse,
) -> Result<yani::LoadedChain, Box<dyn std::error::Error>> {
    let sources = yamc_nuclide::config::Config::global().transmutation_sources(chain_use)?;
    load_chain_sources(&sources)
}

/// Load the transmutation chain assembled from `sources`. Each source (a
/// library keyword or a local path) is resolved independently (keyword ->
/// downloaded subsection), then the parts are merged.
///
/// A reactions or fission-yields source of `None` leaves that subsection out:
/// nothing is downloaded and the chain is built without it. That is the
/// honest setting (`False`) for a decay-only calculation and for a material
/// nothing in which fissions, and it is also the only way to run a library
/// that publishes no yields of its own without quietly folding another
/// library's in. `LoadedChain::parts` records what was left out, so a solve
/// that turns out to need it is refused rather than answered without it. The
/// decay data has no such state: half-lives come from it and a chain without
/// them is empty.
///
/// When `sources.branching` names branching sources
/// (`yamc.transmutation_branch_ratios`), each
/// one's `branching/` subsection is also resolved, and they are laid over the
/// chain in the order given and returned in `LoadedChain::branch`: each
/// `(parent, reaction)` channel takes its curves, and its MF=40 covariance,
/// from the first source that evaluates it (see
/// [`yani::parse_chain_parts_from_bytes`]), and the branching report names
/// that source per channel. The chain then carries grafted `(n,n')` and
/// metastable channels. On the coupled path the
/// verbatim energy-dependent curves are scored directly at the collision
/// energy during transport (see `transmutation_tallies`); the
/// flux-given `Material::transmute` path folds them against the user's
/// multigroup spectrum (see `material_transmute`). When none is named, the
/// overlay holds only the reactions subsection's own MT=5 `(n,X)`
/// multiplicities, which are folded the same way whatever branching source is
/// set, and every other reaction's product lands where the plain three-part
/// chain puts it.
pub fn load_chain_sources(
    sources: &yamc_nuclide::config::TransmutationSources,
) -> Result<yani::LoadedChain, Box<dyn std::error::Error>> {
    load_chain_sources_of(sources, false)
}

/// The chain a proton irradiation reads: the decay data, with the reactions
/// and isomeric branching of an incident proton in place of a neutron's, from
/// the configured sources (`transmutation_proton_reactions`,
/// `transmutation_proton_branch_ratios`). A schedule that only cools
/// (`irradiates` false) reads the decay data alone.
///
/// No fission yields: no library evaluates them for an incident proton, so a
/// material in which a proton's fission has a rate is refused by the solve
/// rather than burned with its products lost.
pub fn load_configured_proton_chain(
    irradiates: bool,
) -> Result<yani::LoadedChain, Box<dyn std::error::Error>> {
    let sources =
        yamc_nuclide::config::Config::global().proton_transmutation_sources(irradiates)?;
    load_proton_chain_sources(&sources)
}

/// [`load_chain_sources`] for an incident proton: `sources` as
/// [`yamc_nuclide::config::Config::proton_transmutation_sources`] gives
/// them, whose reactions and branching are read from a release's proton
/// subsections.
pub fn load_proton_chain_sources(
    sources: &yamc_nuclide::config::TransmutationSources,
) -> Result<yani::LoadedChain, Box<dyn std::error::Error>> {
    load_chain_sources_of(sources, true)
}

/// The names of the reactions and branching subsections of a release: a
/// neutron's, or an incident proton's.
pub(crate) fn chain_subsections(proton: bool) -> (&'static str, &'static str) {
    yani::reactions::subsection_names(if proton { endf::PROTON } else { endf::NEUTRON })
}

/// [`load_chain_sources`], reading the reactions and branching from a
/// neutron's subsections or, with `proton`, an incident proton's.
fn load_chain_sources_of(
    sources: &yamc_nuclide::config::TransmutationSources,
    proton: bool,
) -> Result<yani::LoadedChain, Box<dyn std::error::Error>> {
    let (reactions, branching_subsection) = chain_subsections(proton);
    let decay_dir = yamc_nuclide::url_cache::resolve_subsection(&sources.decay, "decay")?;
    // `None` here is a subsection the calculation does without: turned off,
    // or unset where it is not read. Nothing is downloaded and the chain is
    // built without it. What that costs is checked where the rates are known,
    // not here, because a material that never fissions is entitled to no
    // fission yields.
    let resolve = |src: &Option<String>, subsection: &str| {
        src.as_deref()
            .map(|src| yamc_nuclide::url_cache::resolve_subsection(src, subsection))
            .transpose()
    };
    let reactions_dir = resolve(&sources.reactions, reactions)?;
    let fpy_dir = resolve(&sources.fission_yields, "fission_yields")?;
    let branch_dirs: Vec<(&str, String)> = sources
        .branching
        .iter()
        .map(|src| {
            let dir = yamc_nuclide::url_cache::resolve_subsection(src, branching_subsection)?;
            Ok((src.as_str(), dir.to_string_lossy().into_owned()))
        })
        .collect::<Result<_, Box<dyn std::error::Error>>>()?;
    let branching: Vec<(&str, &str)> = branch_dirs
        .iter()
        .map(|(src, dir)| (*src, dir.as_str()))
        .collect();
    yani::load_chain_parts(
        &decay_dir.to_string_lossy(),
        reactions_dir
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref(),
        fpy_dir.as_ref().map(|p| p.to_string_lossy()).as_deref(),
        &branching,
    )
}
pub use damage::{DamageRequest, DisplacementDamage};
pub use derived::{Estimate, LineEstimate};
pub use gas::{GAS_KEYS, GAS_NUCLIDES};
pub use history_statistics::{HistoryCovariance, RateCovariance, RateLabel, YieldChannelLabel};
pub use multigroup::{
    compute_multigroup_reaction_rates, reaction_rate_spectrum, scale_rates, EnergyGroups,
};
pub use processing::{Member, Processing, ProcessingRun, Rate};
pub use proton_beam::{BeamEnergy, ProtonBeam, TargetSpectrum};
pub use results::{
    CollapseInputs, CollapseReuse, RateSpectrum, TransmutationResults, UncertaintyBreakdown,
};
pub use schedule::{cooldown_durations, duration_to_seconds, Schedule, ScheduleStep};
pub use screening::{ProductScreening, DEFAULT_PRODUCT_THRESHOLD};
pub use self_shielding::{Shape, Shielding, ShieldingInfo};
pub use step_estimate::{estimate_step, RateNoise, StepErrorEstimate};
pub use transmutation::TransmutationDriver;
pub use transmutation_stepper::{
    step_linear_rates, ForwardEulerStepper, RateEnd, TransmutationStepper, DENSITY_FLOOR,
    LINEAR_RATE_SUBSTEPS,
};
pub use transmutation_tallies::{
    CollectiveOps, PartialRates, RegionSplit, ReplicaChanges, ReplicaTallied, TransmutationTallies,
};

/// The chain reaction name to MT mapping, from its single definition in
/// [`yani::reactions`]. Re-exported at crate visibility so the modules here
/// keep referring to it as `crate::reaction_type_to_mt`.
pub(crate) use yani::reactions::{mt_to_reaction_type, reaction_type_to_mt};
