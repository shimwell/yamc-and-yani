//! The dominant nuclides of a per-nuclide quantity over a series of steps.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use yamc_materials::material::Material;
use yamc_nuclide::config::ChainUse;
use yani::ChainNuclide;
use yani_decay::DoseQuantity;

use crate::material::PyMaterial;

/// The quantity a unit measures. `Gy` is J/kg, so a dose rate in `Gy/h` has
/// the dimensions of a decay heat per mass; a unit naming Gy or Sv is read as
/// a contact dose, and any other by its dimensions.
enum Quantity {
    Activity,
    DecayHeat,
    ContactDose(DoseQuantity),
}

impl Quantity {
    fn from_units(units: &str) -> PyResult<Self> {
        if units.contains("Sv") {
            Ok(Quantity::ContactDose(DoseQuantity::Effective))
        } else if units.contains("Gy") {
            Ok(Quantity::ContactDose(DoseQuantity::AbsorbedAir))
        } else if yamc_units::convert_extensive("Bq", units).is_ok() {
            Ok(Quantity::Activity)
        } else if yamc_units::convert_extensive("W", units).is_ok() {
            Ok(Quantity::DecayHeat)
        } else {
            Err(PyValueError::new_err(format!(
                "units {units:?} is not an activity (such as 'Bq', 'TBq', 'Ci', 'Bq/kg'), \
                 a decay heat (such as 'W', 'MeV/s', 'W/kg') or a contact dose rate \
                 (such as 'Gy/h', 'uSv/h')"
            )))
        }
    }

    /// `material`'s breakdown by nuclide in `units`.
    fn by_nuclide(
        &self,
        material: &Material,
        units: &str,
        chain: &HashMap<String, ChainNuclide>,
    ) -> PyResult<HashMap<String, f64>> {
        let n = material
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        Ok(match self {
            Quantity::Activity => {
                let scale = material
                    .unit_scale("Bq", units, "activity")
                    .map_err(PyValueError::new_err)?;
                yani_decay::activity_by_nuclide(&n, scale, chain)
            }
            Quantity::DecayHeat => {
                let scale = material
                    .unit_scale("W", units, "decay_heat")
                    .map_err(PyValueError::new_err)?;
                yani_decay::decay_heat_by_nuclide(&n, scale, chain)
            }
            Quantity::ContactDose(q) => {
                let factor = q.unit_factor(Some(units)).map_err(PyValueError::new_err)?;
                let mut doses = yani_decay::contact_dose_by_nuclide(&n, chain, *q, 2.0)
                    .map_err(PyValueError::new_err)?;
                doses.values_mut().for_each(|d| *d *= factor);
                doses
            }
        })
    }
}

/// The dominant nuclides over a series of steps, and the rest summed.
///
/// The dominant nuclides are the ``count`` with the largest share of the total,
/// at any of the steps, of the quantity ``units`` measures: activity for a unit
/// such as ``"Bq"``, ``"TBq"``, ``"Ci"`` or ``"Bq/kg"``, decay heat for ``"W"``,
/// ``"MeV/s"`` or ``"W/kg"``, and contact dose rate for ``"Gy/h"`` (absorbed
/// dose in air) or ``"Sv/h"`` (effective dose), with any SI prefix. Ranking by
/// share rather than by value keeps a long-lived nuclide that carries the late
/// tail of a cooling curve, however far below the starting total that tail is.
/// The values are those ``activity``, ``decay_heat`` and ``contact_dose`` give
/// in those units (contact dose with their default ``build_up``). Every other
/// nuclide is summed into ``"other"``, so at every step the values add up to
/// the total.
///
/// Args:
///     materials: One ``Material`` per step, such as
///         ``results.step_materials(material_id=...)`` or a slice of it.
///     units: The unit to rank and report in, which also picks the quantity.
///         A total (``"Bq"``, ``"W"``) needs the material's ``volume``; per
///         volume or per mass does not.
///     count: How many nuclides to keep. Defaults to 5.
///
/// Returns:
///     dict[str, list[float]]: Nuclide to its value in ``units`` at every
///     step, in descending order of largest share (ties by name), followed by
///     ``"other"``, the sum of every nuclide not kept, at every step.
///
/// Examples:
///     >>> steps = results.step_materials(material_id=foil.id)
///     >>> series = yani.largest_contributors(steps, units="Bq")
///     >>> list(series)   # the five dominant nuclides, then "other"
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (materials, units, count=5))]
pub fn largest_contributors<'py>(
    py: Python<'py>,
    materials: Vec<PyRef<'py, PyMaterial>>,
    units: &str,
    count: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let quantity = Quantity::from_units(units)?;
    let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
    let per_step = materials
        .iter()
        .map(|m| quantity.by_nuclide(&m.internal, units, &chain))
        .collect::<PyResult<Vec<_>>>()?;
    let (kept, other) = yani_transmute::contributors::largest_contributors(&per_step, count);
    let out = PyDict::new(py);
    for (name, series) in kept {
        out.set_item(name, series)?;
    }
    out.set_item("other", other)?;
    Ok(out)
}
