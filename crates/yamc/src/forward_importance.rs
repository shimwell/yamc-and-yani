//! The bins forward importances are estimated over (see
//! [`yamc_tallies::importance`]): per particle type, a window mesh and energy
//! groups, numbered one after another over the particle types.

use yamc_particle::particle::Particle;
use yamc_particle::ParticleType;

use crate::variance_reduction::WeightWindowBounds;

/// Importance bins: one window mesh and its energy groups per particle type,
/// the bins of the first type first. Only the windows' mesh and energy bins
/// are used, not their bounds.
#[derive(Debug, Clone)]
pub struct ImportanceBins {
    fields: Vec<(WeightWindowBounds, usize)>,
    n_bins: usize,
}

impl ImportanceBins {
    /// Bins over each of `fields`' (group, voxel) bins, in order; at most
    /// one per particle type.
    pub fn new(fields: Vec<WeightWindowBounds>) -> Result<Self, String> {
        let mut out = Vec::with_capacity(fields.len());
        let mut offset = 0usize;
        for (i, f) in fields.into_iter().enumerate() {
            if out
                .iter()
                .any(|(g, _): &(WeightWindowBounds, usize)| g.particle == f.particle)
            {
                return Err(format!(
                    "importance bins: two fields for {:?} (field {i})",
                    f.particle
                ));
            }
            let n = f.n_groups() * f.num_voxels();
            out.push((f, offset));
            offset += n;
        }
        if offset > u32::MAX as usize {
            return Err("importance bins: more bins than a ledger can number".to_string());
        }
        Ok(Self {
            fields: out,
            n_bins: offset,
        })
    }

    /// Bins over all the particle types.
    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// The field for `particle` and the number of its first bin.
    pub fn field(&self, particle: ParticleType) -> Option<(&WeightWindowBounds, usize)> {
        self.fields
            .iter()
            .find(|(f, _)| f.particle == particle)
            .map(|(f, o)| (f, *o))
    }

    /// The bin a `particle` at `position` with `energy` is in, `None`
    /// outside its field's mesh or energy groups.
    #[inline]
    pub fn locate(&self, particle: ParticleType, position: [f64; 3], energy: f64) -> Option<u32> {
        let (f, offset) = self.field(particle)?;
        f.locate(position, energy).map(|b| (offset + b) as u32)
    }

    /// Visit, in order, each bin `particle`'s flight of `distance` from where
    /// it is crosses into.
    #[inline]
    pub fn walk(&self, particle: &Particle, distance: f64, mut visit: impl FnMut(u32)) {
        let Some((f, offset)) = self.field(particle.particle_type) else {
            return;
        };
        f.walk_faces(
            particle.position,
            particle.direction,
            particle.energy,
            distance,
            |face| {
                if let Some(bin) = face.entered {
                    visit((offset + bin) as u32);
                }
                true
            },
        );
    }

    /// Split a flat array over all the bins into one per field, in order.
    pub fn split<'a, T>(&self, all: &'a [T]) -> Vec<(ParticleType, &'a [T])> {
        let mut out = Vec::with_capacity(self.fields.len());
        for (i, (f, offset)) in self.fields.iter().enumerate() {
            let end = self
                .fields
                .get(i + 1)
                .map_or(self.n_bins, |(_, next)| *next);
            out.push((
                f.particle,
                &all[(*offset).min(all.len())..end.min(all.len())],
            ));
        }
        out
    }
}

/// Forward importances to estimate in a run: over `bins`, crediting the
/// scores of the tallies `credit` names (by tally index; `None` for one not
/// credited, else the slot its scores go to and a weight per tally bin).
#[derive(Debug, Clone)]
pub struct ImportanceRequest {
    /// The bins.
    pub bins: ImportanceBins,
    /// Per tally of the run, the slot its scores are credited to and the
    /// weight each bin's scores are credited with.
    pub credit: Vec<Option<(usize, Vec<f64>)>>,
}
