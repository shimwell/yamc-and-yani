//! Shutdown dose rate over a machine that changes along its schedule (D1S).
//!
//! The machine is one model. Its geometry may hold bodies
//! ([`crate::geometry::body`]), and each step of the schedule puts it in a
//! configuration: where each body sits, or whether it is there at all. A
//! step irradiates (a pulse, with a source and a rate) or not (a cooldown),
//! and every step is observed at its end.
//!
//! The calculation is one transport run. A history is one source neutron per
//! *irradiation stage* (a distinct pair of configuration and source among the
//! pulses), each transported in its stage's configuration with decay photons
//! on (D1S). A decay photon is not transported where it is made. For every
//! *observation view* (a configuration some step is observed in), its emitter
//! is carried to where it decays in that configuration ([`decay_site`]) and a
//! copy of the photon is transported from there, in that configuration. Each
//! copy is tagged with its class: (irradiation stage, observation view,
//! parent radionuclide).
//!
//! The dose at the end of step `s` is
//! `D(s) = sum_{c,p} TCF_{c,p}(s) x_{c,v(s),p}`, over the irradiation stages
//! `c` and parents `p`, where `x_{c,v,p}` is the tally of class `(c, v, p)`'s
//! copies, `v(s)` is the view step `s` is observed in, and `TCF_{c,p}(s)` is
//! parent `p`'s time correction factor at the end of step `s` under stage
//! `c`'s pulses alone. Each history's own `D_i(s)` is formed at the end of
//! the history (a [`ClassFold`] on its scores), and the statistics are those
//! of `D_i(s)` over the histories. So the standard error covers the neutron
//! and the photon transport, and every correlation one history carries:
//! between parents, irradiation stages and views. Nothing is stored between
//! irradiation and observation, so memory does not grow with the run.
//!
//! For a machine that never changes this is the single-model D1S estimator:
//! `use_decay_photons` with a `parent_nuclides` tally, time-corrected, has
//! the same expectation and the same standard error. Every copy of one decay
//! photon draws from the same random-number streams (its collisions from the
//! photon's own seed, its flights from one derived from it), so the copies in
//! several views see common random numbers, and the difference between two
//! configurations is estimated with less noise than independent runs give.
//!
//! What scores is what a `parent_nuclides` tally of single-model D1S scores:
//! the decay photons and the copies they bank of themselves (weight-window
//! splits). The photons a decay photon makes (fluorescence, annihilation,
//! bremsstrahlung) carry no parent there, so they are not transported here,
//! and neither are the prompt photons of the irradiation. The neutrons score
//! nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use yamc_nuclide::config::ChainUse;
use yamc_nuclide::nuclide_registry::{NuclideId, NuclideRegistry};
use yamc_particle::particle::{Particle, ParticleType, NO_CELL};
use yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData;
use yamc_physics::util::bank::ParticleBank;
use yamc_source::source::{ParticleSource, SourceSelector};
use yamc_tallies::filter::Filter;
use yamc_tallies::welford::{ClassFold, WelfordTallyStats};
use yamc_tallies::{ParentNuclideFilter, Tally};

use crate::geometry::backend::GeometryKind;
use crate::geometry::body::{Motion, Placement};
use crate::model::{Model, TransportSettings};

/// Where the named bodies sit in one configuration, each relative to where
/// it was built (its placement in the model's configuration 0): a rigid
/// move, or `None` for taken out. A body not named stays where it was built.
pub type Layout = BTreeMap<String, Option<Placement>>;

/// One schedule step: a source `rate` (n/s, 0 for cooling) held for
/// `duration` (s), the machine in configuration `configuration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub rate: f64,
    pub duration: f64,
    /// Index into the configurations ([`Layout`]s).
    pub configuration: usize,
    /// For a pulse, the index of the sources it irradiates with; `None` for
    /// the model's own.
    pub source: Option<usize>,
}

/// The time-corrected dose of one tally, one row per schedule step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DoseTally {
    pub mean: Vec<Vec<f64>>,
    pub std_dev: Vec<Vec<f64>>,
    /// Radionuclide -> its share of `mean`.
    pub by_nuclide: BTreeMap<String, Vec<Vec<f64>>>,
}

/// What [`simulate_shutdown_dose`] returns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShutdownDose {
    /// Elapsed time (s) at the end of each step.
    pub times: Vec<f64>,
    /// One per input tally, in order.
    pub tallies: Vec<DoseTally>,
    /// The radionuclides whose decay photons scored, sorted.
    pub radionuclides: Vec<String>,
}

/// `model` with its geometry's configurations set from `layouts`, in order
/// (configuration `i` is `layouts[i]`).
pub(crate) fn configure(model: &Model, layouts: &[Layout]) -> Result<Model, String> {
    if layouts.is_empty() {
        return Err("a schedule needs at least one configuration".into());
    }
    let mut model = model.clone();
    match &mut model.geometry {
        GeometryKind::Csg(g) => {
            let built: Vec<Option<Placement>> =
                g.bodies.iter().map(|b| b.placement(0).copied()).collect();
            let mut resolved = Vec::with_capacity(layouts.len());
            for layout in layouts {
                let mut placements = built.clone();
                for (name, step) in layout {
                    let b = g.body_index(name).ok_or_else(|| {
                        let names: Vec<&str> =
                            g.bodies.iter().filter_map(|b| b.name.as_deref()).collect();
                        format!(
                            "a layout moves body '{name}', but the geometry has no body of \
                             that name (its bodies: {names:?})"
                        )
                    })?;
                    placements[b] = match step {
                        None => None,
                        Some(m) => Some(m.after(&built[b].ok_or_else(|| {
                            format!("body '{name}' is not in the model as built, so it cannot move")
                        })?)),
                    };
                }
                resolved.push(placements);
            }
            g.set_configurations(resolved)?;
        }
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => {
            if layouts.len() > 1 || layouts.iter().any(|l| !l.is_empty()) {
                return Err("a mesh geometry has no bodies to move; give no layouts".into());
            }
        }
    }
    Ok(model)
}

/// A decay-photon emitter as it was made: where, in which configuration, by
/// which irradiation stage and which radionuclide emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Emitter {
    /// The cell it was made in (index into the geometry's cells).
    pub cell: usize,
    pub position: [f64; 3],
    /// The direction its photon was emitted in.
    pub direction: [f64; 3],
    /// The configuration it was made in.
    pub configuration: usize,
    /// The irradiation stage that made it, whose pulses set its history.
    pub stage: usize,
    /// Its radionuclide (index into the run's parents), whose decay chain
    /// sets when it decays.
    pub parent: usize,
}

/// Where `emitter` decays, and the direction its photon then has, when the
/// machine is observed in configuration `to`; `None` when it is not there
/// (its body is taken out).
///
/// The one place that says where activation goes between production and
/// decay:
/// - a cell fixed in the geometry (not part of a body): where it was made;
/// - a cell of a body: moved with the body, by `T_to . T_from^-1`.
///
/// Every decay photon of a shutdown dose run and every R2S source photon
/// goes through here, so another kind of emitter is added here alone. A
/// fluid cell on a flow path, say, would decay somewhere along the path,
/// sampled from the atom's age at decay. That age follows from
/// `emitter.parent`'s decay chain and from the time between
/// `emitter.stage`'s pulses and the step observed, so the copies of such an
/// emitter would be made per observed step (each step its own view) rather
/// than per configuration, with the position sampled on the photon's own
/// stream.
pub(crate) fn decay_site(
    geometry: &GeometryKind,
    emitter: &Emitter,
    to: usize,
) -> Option<([f64; 3], [f64; 3])> {
    match geometry.motion(emitter.cell, emitter.configuration, to) {
        Motion::Fixed => Some((emitter.position, emitter.direction)),
        Motion::Rigid(m) => Some((m.apply(emitter.position), m.rotate(emitter.direction))),
        Motion::Absent => None,
    }
}

/// An irradiation stage: one source neutron per history, from `sources`, in
/// configuration `configuration`.
pub(crate) struct IrradiationStage {
    pub configuration: usize,
    pub sources: Vec<ParticleSource>,
    selector: SourceSelector,
}

/// A schedule laid out for the run: its irradiation stages and views.
pub(crate) struct DosePlan {
    pub stages: Vec<IrradiationStage>,
    /// The configuration of each observation view.
    pub views: Vec<usize>,
    /// Per step: its irradiation stage (pulses only) and its view.
    stage_of_step: Vec<Option<usize>>,
    view_of_step: Vec<usize>,
    durations: Vec<f64>,
    rates: Vec<f64>,
    chain: Arc<std::collections::HashMap<String, yani::ChainNuclide>>,
}

/// The classes of a run: one per (irradiation stage, view, parent), each
/// with its time correction factor on the rows (steps) its view observes.
pub(crate) struct DoseClasses {
    n_views: usize,
    n_parents: usize,
    pub coeffs: Arc<Vec<Vec<(u32, f64)>>>,
}

impl DoseClasses {
    #[inline]
    pub(crate) fn class(&self, stage: usize, view: usize, parent: usize) -> u32 {
        ((stage * self.n_views + view) * self.n_parents + parent) as u32
    }

    /// Whether class `k` has a nonzero factor at any step.
    #[inline]
    pub(crate) fn scores(&self, k: u32) -> bool {
        !self.coeffs[k as usize].is_empty()
    }
}

impl DosePlan {
    /// Lay out `steps` over `model` (already configured) and its pulses'
    /// `sources`.
    fn new(model: &Model, sources: &[Vec<ParticleSource>], steps: &[Step]) -> Result<Self, String> {
        let mut stages: Vec<IrradiationStage> = Vec::new();
        let mut keys: Vec<(usize, Option<usize>)> = Vec::new();
        let mut views: Vec<usize> = Vec::new();
        let mut stage_of_step = Vec::with_capacity(steps.len());
        let mut view_of_step = Vec::with_capacity(steps.len());
        for s in steps {
            let v = match views.iter().position(|&c| c == s.configuration) {
                Some(v) => v,
                None => {
                    views.push(s.configuration);
                    views.len() - 1
                }
            };
            view_of_step.push(v);
            if s.rate == 0.0 {
                stage_of_step.push(None);
                continue;
            }
            let key = (s.configuration, s.source);
            let c = match keys.iter().position(|k| *k == key) {
                Some(c) => c,
                None => {
                    let list = match s.source {
                        Some(i) => sources.get(i).ok_or_else(|| {
                            format!("a pulse names source set {i}, which does not exist")
                        })?,
                        None => &model.sources,
                    };
                    if list.is_empty() {
                        return Err("a pulse irradiates with no source: give the pulse a \
                                    source, or the model one"
                            .into());
                    }
                    if list
                        .iter()
                        .any(|s| s.particle_type() != ParticleType::Neutron)
                    {
                        return Err("a pulse's sources must be neutron sources".into());
                    }
                    keys.push(key);
                    stages.push(IrradiationStage {
                        configuration: s.configuration,
                        selector: SourceSelector::new(list),
                        sources: list.clone(),
                    });
                    stages.len() - 1
                }
            };
            stage_of_step.push(Some(c));
        }
        let chain = yani_transmute::load_configured_chain(ChainUse::Activation)
            .map_err(|e| format!("Failed to load transmutation chain for decay photons: {e}"))?
            .chain;
        Ok(Self {
            stages,
            views,
            stage_of_step,
            view_of_step,
            durations: steps.iter().map(|s| s.duration).collect(),
            rates: steps.iter().map(|s| s.rate).collect(),
            chain,
        })
    }

    /// The classes over `parents`: each stage's time correction factors,
    /// from its own pulses, on the steps of each view.
    fn classes(&self, parents: &[String]) -> Result<DoseClasses, String> {
        let (n_views, n_parents) = (self.views.len(), parents.len().max(1));
        let mut coeffs = vec![Vec::new(); self.stages.len() * n_views * n_parents];
        for c in 0..self.stages.len() {
            let rates: Vec<f64> = self
                .rates
                .iter()
                .zip(&self.stage_of_step)
                .map(|(&r, &st)| if st == Some(c) { r } else { 0.0 })
                .collect();
            let tcf =
                yani_decay::time_correction_factors(parents, &self.durations, &rates, &self.chain)?;
            for (p, name) in parents.iter().enumerate() {
                let f = &tcf[name];
                for (s, &v) in self.view_of_step.iter().enumerate() {
                    if f[s + 1] != 0.0 {
                        coeffs[(c * n_views + v) * n_parents + p].push((s as u32, f[s + 1]));
                    }
                }
            }
        }
        Ok(DoseClasses {
            n_views,
            n_parents,
            coeffs: Arc::new(coeffs),
        })
    }

    /// Everything the transport loop needs. The parents are the decay-photon
    /// tags the run's D1S data `decay_data` (indexed by nuclide id) can stamp
    /// on a photon, as `registry` interned them.
    pub(crate) fn setup<'a>(
        &'a self,
        registry: &NuclideRegistry,
        decay_data: &[Vec<DecayPhotonNuclideData>],
        tallies: &[&Tally],
    ) -> Result<DoseSetup<'a>, String> {
        let targets: BTreeSet<u16> = decay_data
            .iter()
            .flatten()
            .flat_map(|d| d.channels.iter().map(|ch| ch.target_id.get()))
            .collect();
        let mut parent_of_id = vec![NO_PARENT; registry.len()];
        let parents: Vec<String> = targets
            .into_iter()
            .enumerate()
            .map(|(p, id)| {
                parent_of_id[id as usize - 1] = p as u32;
                registry
                    .name(NuclideId::new(id).expect("a nuclide id is nonzero"))
                    .to_string()
            })
            .collect();
        let classes = self.classes(&parents)?;
        let folds = tallies
            .iter()
            .map(|t| {
                ClassFold::new(t.num_bins(), self.rates.len(), Arc::clone(&classes.coeffs))
                    .map(Arc::new)
            })
            .collect::<Result<_, _>>()?;
        Ok(DoseSetup {
            plan: self,
            parents,
            parent_of_id,
            classes,
            folds,
        })
    }
}

/// [`DoseSetup::parent_of_id`] of a nuclide id no decay photon carries.
const NO_PARENT: u32 = u32::MAX;

/// A [`DosePlan`] set up for one run.
pub(crate) struct DoseSetup<'a> {
    pub plan: &'a DosePlan,
    /// The radionuclides (decay-photon tags) decay photons can carry, in
    /// nuclide id order.
    pub parents: Vec<String>,
    /// Index into `parents` of nuclide id `i + 1`, [`NO_PARENT`] for one no
    /// decay photon carries.
    pub parent_of_id: Vec<u32>,
    pub classes: DoseClasses,
    /// One per tally.
    pub folds: Vec<Arc<ClassFold>>,
}

impl DoseSetup<'_> {
    /// The source neutron of irradiation stage `stage`.
    pub(crate) fn source_particle<R: rand::Rng + ?Sized>(
        &self,
        model: &Model,
        stage: usize,
        rng: &mut R,
    ) -> Particle {
        let st = &self.plan.stages[stage];
        let mut p = model.sample_from(&st.sources, &st.selector, rng);
        p.configuration = st.configuration as u16;
        p
    }

    /// Put into `bank` a copy of decay photon `photon` (made by irradiation
    /// stage `stage`) for every view it scores in, where its emitter decays
    /// there, each on the photon's own stream `seed`.
    pub(crate) fn emit_copies(
        &self,
        geometry: &GeometryKind,
        photon: &Particle,
        parent: NuclideId,
        stage: usize,
        seed: u32,
        bank: &mut ParticleBank,
    ) {
        let parent = match self.parent_of_id.get(parent.get() as usize - 1) {
            Some(&p) if p != NO_PARENT => p as usize,
            _ => return,
        };
        let from = photon.configuration as usize;
        let cell = if photon.current_cell_index != NO_CELL {
            photon.current_cell_index as usize
        } else {
            let p = photon.position;
            match geometry.find_cell_index_in((p[0], p[1], p[2]), from) {
                Some(c) => c,
                None => return,
            }
        };
        let emitter = Emitter {
            cell,
            position: photon.position,
            direction: photon.direction,
            configuration: from,
            stage,
            parent,
        };
        for (v, &to) in self.plan.views.iter().enumerate() {
            let class = self.classes.class(emitter.stage, v, emitter.parent);
            if !self.classes.scores(class) {
                continue;
            }
            let Some((position, direction)) = decay_site(geometry, &emitter, to) else {
                continue;
            };
            let mut copy = photon.clone();
            if to != from {
                copy.position = position;
                copy.direction = direction;
                copy.current_cell_index = NO_CELL;
                copy.previous_cell_index = NO_CELL;
                copy.configuration = to as u16;
            }
            copy.decay_class = class;
            bank.add_source_particle(copy, seed);
        }
    }

    /// The stage count.
    pub(crate) fn n_stages(&self) -> usize {
        self.plan.stages.len()
    }
}

/// What a shutdown dose run hands back.
pub(crate) struct DoseRun {
    pub parents: Vec<String>,
    pub coeffs: Arc<Vec<Vec<(u32, f64)>>>,
    pub n_parents: usize,
    /// Per tally: the statistics of its folded bins, `steps x bins`.
    pub per_tally: Vec<WelfordTallyStats>,
    /// Per tally: each scoring class's raw per-bin sums.
    pub class_sums: Vec<Vec<(u32, Vec<f64>)>>,
}

impl DoseSetup<'_> {
    /// The run's result, from the folded statistics.
    pub(crate) fn finish(&self, per_tally: Vec<WelfordTallyStats>) -> DoseRun {
        DoseRun {
            parents: self.parents.clone(),
            coeffs: Arc::clone(&self.classes.coeffs),
            n_parents: self.classes.n_parents,
            per_tally,
            class_sums: self.folds.iter().map(|f| f.take_sums()).collect(),
        }
    }
}

/// What `Model::run_staged` does beyond a normal run.
pub(crate) enum StagedRun<'a> {
    /// A shutdown dose run over `plan`, its result handed back in `out`.
    ShutdownDose {
        plan: &'a DosePlan,
        out: &'a mut Option<DoseRun>,
    },
    /// Draw the source particles from activated regions' decay photons (R2S).
    Cells(&'a crate::r2s::CellDecaySource<'a>),
}

/// `tally` with a parent-nuclide filter over `classes` appended (the bin
/// layout `Tally(parent_nuclides=...)` builds), fresh of any accumulation.
pub(crate) fn binned(tally: &Tally, classes: &[String]) -> Result<Arc<Tally>, String> {
    let name = tally.name.as_deref().unwrap_or("unnamed");
    if tally.get_parent_nuclide_filter().is_some() {
        return Err(format!(
            "tally '{name}' already has parent_nuclides; leave them out, the shutdown dose \
             bins by every radionuclide the irradiations make"
        ));
    }
    if tally.covariance {
        return Err(format!(
            "tally '{name}' asks for its covariance, which the shutdown dose does not report"
        ));
    }
    let mut config = tally.to_serde();
    if !classes.is_empty() {
        config
            .filters
            .push(Filter::ParentNuclide(ParentNuclideFilter::new(
                classes.to_vec(),
            )));
    }
    let t = Tally::from(config);
    t.validate()?;
    Ok(Arc::new(t))
}

/// The elapsed time (s) at the end of each step.
pub(crate) fn step_times(steps: &[Step]) -> Vec<f64> {
    steps
        .iter()
        .scan(0.0, |t, s| {
            *t += s.duration;
            Some(*t)
        })
        .collect()
}

/// The wall-time left of `settings.max_runtime` for the whole calculation,
/// shared equally between the transports still to run, so each stops on its
/// share and the calculation ends near the budget.
pub(crate) struct Budget {
    start: crate::util::timer::Timer,
    total: Option<f64>,
}

impl Budget {
    pub(crate) fn new(settings: &TransportSettings) -> Self {
        Self {
            start: crate::util::timer::Timer::start(),
            total: settings.max_runtime,
        }
    }

    /// `settings` for the next of `runs_left` transports: its `max_runtime`
    /// is that transport's share of the time left.
    pub(crate) fn share(
        &self,
        settings: &TransportSettings,
        runs_left: usize,
    ) -> TransportSettings {
        let max_runtime = self.total.map(|total| {
            let left = (total - self.start.elapsed_secs()).max(0.0);
            // A transport needs some time to run at least one checkpoint.
            (left / runs_left.max(1) as f64).max(1e-3)
        });
        TransportSettings {
            max_runtime,
            ..settings.clone()
        }
    }
}

/// Check the schedule, tallies and settings before any transport.
pub(crate) fn check_inputs(
    n_configurations: usize,
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
) -> Result<(), String> {
    if steps.is_empty() {
        return Err("the schedule has no steps".into());
    }
    if tallies.is_empty() {
        return Err("give at least one tally to score the dose in".into());
    }
    if settings.total_particles.is_none() && settings.max_runtime.is_none() {
        return Err("the shutdown dose needs total_particles, max_runtime or both".into());
    }
    for t in tallies {
        binned(t, &[])?;
    }
    for (i, s) in steps.iter().enumerate() {
        if s.configuration >= n_configurations {
            return Err(format!(
                "step {i} names configuration {}, which does not exist",
                s.configuration
            ));
        }
        if !(s.rate.is_finite() && s.rate >= 0.0 && s.duration.is_finite() && s.duration >= 0.0) {
            return Err(format!(
                "step {i} needs a finite, non-negative rate and duration"
            ));
        }
    }
    if steps.iter().all(|s| s.rate == 0.0) {
        return Err("the schedule irradiates nothing: no pulse has a positive rate".into());
    }
    Ok(())
}

/// Simulate the shutdown dose rate over `steps` by D1S, the machine being
/// `model` put in `configurations` and irradiated by `sources` (or its own).
///
/// One transport run: `settings.total_particles` histories (each one source
/// neutron per irradiation stage), or as many as `settings.max_runtime`
/// allows. See the module docs for the method. `model` is not modified.
pub fn simulate_shutdown_dose(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
) -> Result<ShutdownDose, String> {
    check_inputs(configurations.len(), steps, tallies, settings)?;
    let mut model = configure(model, configurations)?;
    let plan = DosePlan::new(&model, sources, steps)?;
    // The sources are sampled per stage; the model holds them all so they
    // are checked like any run's.
    model.sources = plan
        .stages
        .iter()
        .flat_map(|s| s.sources.iter().cloned())
        .collect();
    model.use_decay_photons = true;
    model.transport_secondary_photons = true;
    model.tallies = tallies
        .iter()
        .map(|t| binned(t, &[]))
        .collect::<Result<_, _>>()?;
    model.convergence_targets = Vec::new();
    let mut out = None;
    model.run_staged(
        settings,
        StagedRun::ShutdownDose {
            plan: &plan,
            out: &mut out,
        },
    )?;
    let run = out.ok_or("the shutdown dose run returned no statistics")?;
    Ok(assemble(run, steps, &model.tallies))
}

/// Each step's row of every tally, and the per-radionuclide shares.
fn assemble(run: DoseRun, steps: &[Step], tallies: &[Arc<Tally>]) -> ShutdownDose {
    let n_steps = steps.len();
    let scored: BTreeSet<usize> = run
        .class_sums
        .iter()
        .flatten()
        .map(|(k, _)| *k as usize % run.n_parents)
        .collect();
    let mut out = Vec::with_capacity(tallies.len());
    for ((t, stats), sums) in tallies.iter().zip(&run.per_tally).zip(&run.class_sums) {
        let w = t.num_bins();
        let std = stats.std_err();
        let n = stats.n_histories.max(1) as f64;
        let mut by_nuclide: BTreeMap<String, Vec<Vec<f64>>> = scored
            .iter()
            .map(|&p| (run.parents[p].clone(), vec![vec![0.0; w]; n_steps]))
            .collect();
        for (k, x) in sums {
            let rows = by_nuclide
                .get_mut(&run.parents[*k as usize % run.n_parents])
                .expect("every scored parent");
            for &(s, c) in &run.coeffs[*k as usize] {
                for (m, v) in rows[s as usize].iter_mut().zip(x) {
                    *m += c * v / n;
                }
            }
        }
        out.push(DoseTally {
            mean: (0..n_steps)
                .map(|s| stats.mean[s * w..(s + 1) * w].to_vec())
                .collect(),
            std_dev: (0..n_steps)
                .map(|s| std[s * w..(s + 1) * w].to_vec())
                .collect(),
            by_nuclide,
        });
    }
    let mut radionuclides: Vec<String> =
        scored.into_iter().map(|p| run.parents[p].clone()).collect();
    radionuclides.sort();
    ShutdownDose {
        times: step_times(steps),
        tallies: out,
        radionuclides,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_is_its_stage_view_and_parent() {
        let classes = DoseClasses {
            n_views: 3,
            n_parents: 5,
            coeffs: Arc::new(vec![Vec::new(); 2 * 3 * 5]),
        };
        let mut seen = BTreeSet::new();
        for c in 0..2 {
            for v in 0..3 {
                for p in 0..5 {
                    let k = classes.class(c, v, p);
                    assert!(seen.insert(k));
                    assert_eq!(k as usize % 5, p);
                }
            }
        }
        assert_eq!(seen.len(), 30);
        assert_eq!(*seen.last().unwrap(), 29);
    }

    #[test]
    fn step_times_accumulate() {
        let step = |duration| Step {
            rate: 0.0,
            duration,
            configuration: 0,
            source: None,
        };
        assert_eq!(
            step_times(&[step(1.0), step(2.0), step(0.0)]),
            vec![1.0, 3.0, 3.0]
        );
    }
}
