//! `yamc.simulate_shutdown_dose`: the shutdown dose rate of one model over a
//! schedule whose steps may move or take out its bodies. A thin wrapper:
//! grouping the steps' layouts into configurations and their sources into
//! sets here, the methods in `yamc::shutdown_dose` (D1S) and `yamc::r2s`.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use yamc::geometry::body::Placement;
use yamc::shutdown_dose::{Layout, Step};
use yani_python::distribution::{PyDoseResult, PyNeutronSource, PyPulseSchedule};

use crate::geometry::{PyRegularCylindricalMesh, PyRegularRectangularMesh};
use crate::simulation::PyModel;
use crate::tally::PyTally;

/// Simulate the shutdown dose rate of a machine over its irradiation and
/// cooling schedule, in one transport run.
///
/// The machine is ``model``. Its components that move or are taken out
/// between steps are ``yamc.Body`` objects placed in host cells, and each
/// step of ``schedule`` says where they sit (``Pulse(layout=...)``,
/// ``Cooldown(layout=...)``; a step without a layout keeps the previous
/// step's). A pulse irradiates with its ``source``, or the model's own when it
/// has none. Every step is observed at its end.
///
/// Each history transports one source neutron per irradiation (a distinct
/// layout and source among the pulses) with decay photons (D1S). Every decay
/// photon is then carried, with its emitter, to where that emitter is in each
/// layout the schedule is observed in (moved with its body, or nowhere for a
/// body taken out) and transported there. The history's dose at the end of
/// every step is formed from the per-radionuclide time correction factors of
/// each irradiation's own pulses. Nothing is held between the irradiation and
/// the observation, so memory does not grow with the run.
///
/// ``std_dev`` is the standard error of the whole calculation: the spread of
/// those per-history doses, so it covers the neutron and the photon transport
/// and the correlation between radionuclides, irradiations and layouts that
/// one history carries. For a machine that never changes the estimate is
/// that of the single-model D1S run (``use_decay_photons`` with
/// ``schedule.time_correct_tally``): the same expectation and the same
/// standard error. As there, only the decay photons themselves score, not the
/// photons they make. The copies of one decay photon in different layouts use
/// the same random numbers, so differences between layouts are estimated with
/// less noise than separate runs give. Runs on the CPU, on one process.
///
/// With ``method="r2s"`` (cell-based rigorous two-step) the inventory of every
/// material-filled cell is solved instead, through the whole schedule with the
/// cell's own neutron spectrum, so activation products that are themselves
/// activated and burnup are included. Each step then gets a photon transport
/// of its own, every cell emitting its decay photons at that time uniformly
/// over its volume (split cells where the flux varies steeply), moved with its
/// body. The pulses must all irradiate one layout with one source. A cell's
/// volume is estimated by sampling unless ``Cell(volume=...)`` gives it.
///
/// With ``method="r2s"`` and a ``mesh`` (cell-under-mesh R2S), every part of
/// a material-filled cell under a voxel is solved instead, with reaction rates
/// scored during the transport from the flights inside it at the energies they
/// flew at, as a cell's are, and emits uniformly over that part, so the source
/// follows the flux gradient through thick cells without splitting them. The
/// parts' volumes are estimated by sampling each voxel. Voxels no neutron
/// reaches are not activated.
///
/// With R2S, ``std_dev`` is the photon transport's statistical error given
/// the solved inventories; the neutron transport's is not included.
///
/// Args:
///     model: The machine: geometry (with bodies to move), materials, and
///         the neutron source of pulses that give none. Its tallies are not
///         used; it is not modified.
///     schedule: A ``PulseSchedule`` of ``Pulse`` and ``Cooldown`` steps.
///     tallies: Photon tallies to score the dose in, without
///         ``parent_nuclides`` (the dose is split by radionuclide anyway).
///         Each needs a unique ``name``.
///     total_particles: Histories (each one source neutron per irradiation),
///         or ``None`` for no cap. With R2S, the neutron histories and each
///         step's photon histories.
///     max_runtime: Wall-time budget for the whole calculation: seconds, or a
///         ``(value, unit)`` tuple such as ``(10, "min")``. At least one of
///         ``total_particles`` and ``max_runtime`` is needed.
///     seed: Base random seed.
///     threads: Worker threads; ``None`` uses all cores.
///     method: ``"d1s"`` (one-step) or ``"r2s"`` (cell inventories, one
///         photon run per step).
///     mesh: With ``method="r2s"``, a mesh over the activated components for
///         cell-under-mesh R2S, each element's part of every material-filled
///         cell activated on the element's neutron spectrum: a
///         ``RegularRectangularMesh``, a ``RegularCylindricalMesh``, or a tet
///         ``MeshGeometry`` (every tet, each inside one cell, as the model's
///         own tet mesh is). ``None`` activates whole cells.
///
/// Returns:
///     ``{tally name: DoseResult}``, each with one row per schedule step:
///     ``.mean`` / ``.std_dev`` / ``.by_nuclide`` / ``.times``, in
///     ``.units`` (the tally's unit times the pulses' rate, per second);
///     ``.to("uSv/h")`` converts a mesh dose tally to a dose rate.
///
/// Examples:
///     >>> plug = yamc.Body(name="plug", cells=plug_cells)
///     >>> model = yamc.Model(geometry=yamc.Geometry([yamc.Cell(region=hall, bodies=[plug])]),
///     ...                    source=dt_source)
///     >>> schedule = yamc.PulseSchedule([
///     ...     yamc.Pulse(rate=1e18, duration=(1, "a")),
///     ...     yamc.Cooldown(duration=(1, "d"), layout={"plug": (0, 0, 300)}),
///     ...     yamc.Cooldown(duration=(7, "d"), layout={"plug": None}),
///     ... ])
///     >>> dose = yamc.simulate_shutdown_dose(model, schedule, tallies=[dose_tally],
///     ...                                    total_particles=100_000)
///     >>> dose["dose"].to("uSv/h").mean[-1]
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (model, schedule, tallies, total_particles=None, seed=1, threads=None, method="d1s", mesh=None, max_runtime=None))]
#[allow(clippy::too_many_arguments)]
pub fn simulate_shutdown_dose(
    py: Python<'_>,
    model: &PyModel,
    schedule: &PyPulseSchedule,
    tallies: Vec<PyRef<'_, PyTally>>,
    total_particles: Option<usize>,
    seed: u64,
    threads: Option<usize>,
    method: &str,
    #[gen_stub(override_type(
        type_repr = "RegularRectangularMesh | RegularCylindricalMesh | MeshGeometry | None"
    ))]
    mesh: Option<&Bound<'_, PyAny>>,
    #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))] max_runtime: Option<
        &Bound<'_, PyAny>,
    >,
) -> PyResult<BTreeMap<String, PyDoseResult>> {
    let mesh = mesh.map(r2s_mesh).transpose()?;
    match (method, &mesh) {
        ("r2s", _) | ("d1s", None) => {}
        ("d1s", Some(_)) => {
            return Err(PyValueError::new_err(
                "mesh is for method=\"r2s\" (cell-under-mesh); D1S photons are born where \
                 their reactions happen and need no mesh",
            ));
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "method must be \"d1s\" or \"r2s\", got \"{method}\""
            )));
        }
    }
    if total_particles == Some(0) {
        return Err(PyValueError::new_err(
            "total_particles must be positive (use None for no particle cap)",
        ));
    }
    let max_runtime = max_runtime
        .map(crate::distribution::parse_duration)
        .transpose()?;
    if total_particles.is_none() && max_runtime.is_none() {
        return Err(PyValueError::new_err(
            "simulate_shutdown_dose needs total_particles, max_runtime or both",
        ));
    }
    let mut names = Vec::with_capacity(tallies.len());
    for t in &tallies {
        let name = t.inner.name.clone().ok_or_else(|| {
            PyValueError::new_err("give each tally a name: the results are keyed by it")
        })?;
        if names.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "two tallies are named '{name}'"
            )));
        }
        names.push(name);
    }
    let py_tallies = tallies;
    let tallies: Vec<Arc<yamc_tallies::Tally>> =
        py_tallies.iter().map(|t| t.inner.clone()).collect();

    // Distinct layouts as configurations, distinct pulse sources (by
    // identity) as source sets.
    let mut configurations: Vec<Layout> = Vec::new();
    let mut source_objs: Vec<Py<PyAny>> = Vec::new();
    let mut sources: Vec<Vec<yamc_source::source::ParticleSource>> = Vec::new();
    let mut steps: Vec<Step> = Vec::new();
    for s in schedule.dose_steps(py) {
        let layout = s
            .layout
            .iter()
            .map(|(name, m)| {
                m.map(Placement::new)
                    .transpose()
                    .map(|p| (name.clone(), p))
                    .map_err(|e| PyValueError::new_err(format!("layout['{name}']: {e}")))
            })
            .collect::<PyResult<Layout>>()?;
        let configuration = match configurations.iter().position(|c| *c == layout) {
            Some(i) => i,
            None => {
                configurations.push(layout);
                configurations.len() - 1
            }
        };
        let source = match &s.source {
            None => None,
            Some(obj) => {
                let obj = obj.bind(py);
                Some(match source_objs.iter().position(|o| o.bind(py).is(obj)) {
                    Some(i) => i,
                    None => {
                        let src = obj.cast::<PyNeutronSource>().map_err(|_| {
                            PyTypeError::new_err("a pulse's source must be a NeutronSource")
                        })?;
                        sources.push(vec![src.borrow().inner.clone()]);
                        source_objs.push(obj.clone().unbind());
                        sources.len() - 1
                    }
                })
            }
        };
        steps.push(Step {
            rate: s.rate,
            duration: s.duration,
            configuration,
            source: if s.rate > 0.0 { source } else { None },
        });
    }

    let settings = yamc::model::TransportSettings {
        total_particles,
        seed,
        threads,
        max_runtime,
        data_uncertainty: None,
        convergence: Default::default(),
        weight_window_maps: false,
    };
    let model = &model.inner;
    let dose = py
        .detach(|| match method {
            "d1s" => yamc::shutdown_dose::simulate_shutdown_dose(
                model,
                &configurations,
                &sources,
                &steps,
                &tallies,
                &settings,
            ),
            _ => yamc::r2s::simulate_r2s(
                model,
                &configurations,
                &sources,
                &steps,
                &tallies,
                &settings,
                mesh.as_ref(),
            ),
        })
        .map_err(PyValueError::new_err)?;
    // The pulses' rates are particles per second, so the dose is each tally's
    // unit at a strength of one particle per second.
    let per_second = yamc_tallies::SourceStrength::new(1.0, yamc_tallies::StrengthPer::Second)
        .map_err(PyValueError::new_err)?;
    names
        .into_iter()
        .zip(&py_tallies)
        .zip(dose.tallies)
        .map(|((name, tally), d)| {
            PyDoseResult::from_rows(
                py,
                d.mean,
                d.std_dev,
                d.by_nuclide,
                dose.times.clone(),
                yamc_tallies::units::result_units(&tally.inner, Some(per_second)),
                tally.mesh_element_volumes(),
            )
            .map(|r| (name, r))
        })
        .collect()
}

/// The mesh R2S activates on, from the yamc mesh object given as `mesh=`.
fn r2s_mesh(mesh: &Bound<'_, PyAny>) -> PyResult<yamc::r2s::R2sMesh> {
    use yamc::r2s::R2sMesh;
    if let Ok(m) = mesh.extract::<PyRef<'_, PyRegularRectangularMesh>>() {
        return Ok(R2sMesh::Rectangular(m.internal.clone()));
    }
    if let Ok(m) = mesh.extract::<PyRef<'_, PyRegularCylindricalMesh>>() {
        return Ok(R2sMesh::Cylindrical(m.internal.clone()));
    }
    #[cfg(feature = "mesh")]
    if let Ok(m) = mesh.extract::<PyRef<'_, crate::geometry::PyMeshGeometry>>() {
        return Ok(R2sMesh::Tetrahedral(Arc::clone(&m.inner.mesh)));
    }
    Err(PyTypeError::new_err(
        "mesh must be a RegularRectangularMesh, RegularCylindricalMesh or MeshGeometry",
    ))
}
