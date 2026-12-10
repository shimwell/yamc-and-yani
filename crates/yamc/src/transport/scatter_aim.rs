//! Scatter aiming: photon scatters steered toward the tally regions a
//! scattered photon could reach uncollided.
//!
//! Photon weight windows see one voxel at a time. A photon scattered in a
//! duct wall into the narrow cone that streams up the duct crosses void
//! voxels whose windows (where checks never split, see `WindowChecks`) do
//! not know where it is heading, and reaches the tally unsplit, its weight
//! thousands of times the window there: one such history can carry a run's
//! variance. Scatter aiming draws [`CANDIDATES`] outcomes (cosine,
//! azimuth, energy) of a coherent or incoherent scatter from the physical
//! sampler, keeps one with a probability that grows with its importance,
//! and multiplies the weight by the candidates' mean importance over the
//! kept one's (defensively mixed, see [`pick`]). For any importance this
//! leaves the expectation of every score unchanged: the kept outcome with
//! its factor averages to the mean over the candidates, each drawn
//! physically.
//!
//! A candidate's importance is the larger of the inverse of its window
//! toward its direction and its streaming importance: the expected
//! uncollided track length in a target along its ray, over the target's
//! mean chord, times the inverse window at the target. Targets are the
//! cells of the photon cell tallies and the boxes of the photon mesh
//! tallies. A photon kept for its streaming importance passes the window
//! checks by until its next collision, so it reaches the target with the
//! weight the factor gave it instead of being rouletted on the way.
//!
//! A scatter aims only in a window bin from which a target is in sight
//! (an uncollided ray reaches it within [`SIGHT_TAU`] mean free paths at
//! [`SIGHT_ENERGY`]) and is at least [`MIN_GAIN`] times as important as
//! the bin: elsewhere the windows alone guide the photon.

use crate::geometry::backend::{GeometryKind, OnSurface};
use crate::variance_reduction::WeightWindowBounds;
use rand::RngExt;
use std::sync::atomic::{AtomicU8, Ordering};
use yamc_particle::particle::{Particle, ParticleType};
use yamc_physics::neutron::interaction::rotate_direction_fast;
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::Tally;

/// Outcomes drawn per aimed scatter. Sixteen did worse than eight on the
/// benchmark ducts: more draws find the rare streaming direction more
/// often, but each costs a ray trace.
pub(crate) const CANDIDATES: usize = 8;
/// Share of the selection spread evenly over the candidates (see [`pick`]).
pub(crate) const DEFENSIVE: f64 = 0.3;
/// Optical depth within which a target counts as in sight of a bin.
const SIGHT_TAU: f64 = 5.0;
/// Photon energy (eV) at which sight is judged.
const SIGHT_ENERGY: f64 = 1.0e5;
/// Optical depth past which a ray's track no longer counts.
const TRACE_TAU: f64 = 25.0;
/// Most targets taken from the tallies; more mean a tally spread over the
/// model, with nowhere in particular to aim.
const MAX_TARGETS: usize = 32;
/// A target box larger than this share of the geometry's box is too broad
/// to aim at.
const MAX_TARGET_SHARE: f64 = 0.25;
/// A bin aims only at a target at least this many times as important.
const MIN_GAIN: f64 = 2.0;
/// Most cell crossings a ray is followed through.
const MAX_SEGMENTS: usize = 128;
/// Total cross section tables: points on a log grid over
/// [`SIGMA_LO`, `SIGMA_HI`] eV.
const SIGMA_N: usize = 512;
const SIGMA_LO: f64 = 1.0e3;
const SIGMA_HI: f64 = 1.0e8;

/// Picks one of `importance.len()` candidates from a uniform `u` in [0, 1):
/// in proportion to `I_j + DEFENSIVE * mean(I)`, so a candidate of low
/// importance is still kept now and then, and returns its index and the
/// weight factor `(1 + DEFENSIVE) mean(I) / (I_j + DEFENSIVE mean(I))`,
/// at most `(1 + DEFENSIVE) / DEFENSIVE`. With q_j the chance of keeping j
/// the factor is `1 / (n q_j)`, so `sum_j q_j factor_j f_j` is the mean of
/// `f` over the candidates for every `f`: unbiased. Without any positive
/// importance it keeps one evenly with factor 1.
pub(crate) fn pick(importance: &[f64], u: f64) -> (usize, f64) {
    let n = importance.len();
    let total: f64 = importance.iter().sum();
    if n == 0 {
        return (0, 1.0);
    }
    if !(total > 0.0 && total.is_finite()) {
        return (((u * n as f64) as usize).min(n - 1), 1.0);
    }
    let mean = total / n as f64;
    let x = u * total * (1.0 + DEFENSIVE);
    let j = if x < total {
        let mut cum = 0.0;
        let mut j = n - 1;
        for (i, imp) in importance.iter().enumerate() {
            cum += imp;
            if x < cum {
                j = i;
                break;
            }
        }
        j
    } else {
        (((x - total) / (DEFENSIVE * total) * n as f64) as usize).min(n - 1)
    };
    (
        j,
        (1.0 + DEFENSIVE) * mean / (importance[j] + DEFENSIVE * mean),
    )
}

/// A region scatters are aimed at.
struct Target {
    /// The tally cell (its index), or `None` for a box (a mesh tally's).
    cell: Option<usize>,
    lo: [f64; 3],
    hi: [f64; 3],
    /// A point inside, where the target's window is read.
    point: [f64; 3],
    /// The mean distance from `point` to the target's edge over directions:
    /// a ray from inside travels about this far in it.
    chord: f64,
}

/// The aim's view of one photon window set.
struct WindowAim {
    /// The window set's address, to find it from the transport context.
    address: usize,
    /// Per target and energy group (`t * groups + g`): one over the chord
    /// times the lower bound at the target's point, 0 without a window.
    scale: Vec<f64>,
    /// Per group, the importance (inverse lower bound) of the most
    /// important target.
    best: Vec<f64>,
    /// Per voxel: 0 not yet known, 1 no target in sight, 2 one in sight.
    sight: Vec<AtomicU8>,
}

/// What a run's scatter aiming needs: its targets, photon total cross
/// sections per cell, and per photon window set the targets' windows and
/// which voxels see them.
pub(crate) struct ScatterAimSetup {
    targets: Vec<Target>,
    /// Per cell index, the row of `sigma` for its material (`u32::MAX`
    /// for a void cell).
    cell_sigma: Vec<u32>,
    /// Per material, the photon total macroscopic cross section on the
    /// log grid.
    sigma: Vec<Vec<f64>>,
    windows: Vec<WindowAim>,
}

/// The distances along a ray from `pos` heading `dir` at which it enters
/// and leaves the box `[lo, hi]`, from 0 on, or `None` when it misses.
fn ray_box(pos: [f64; 3], dir: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0_f64, f64::INFINITY);
    for a in 0..3 {
        if dir[a].abs() < 1e-300 {
            if pos[a] < lo[a] || pos[a] > hi[a] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[a];
            let (mut ta, mut tb) = ((lo[a] - pos[a]) * inv, (hi[a] - pos[a]) * inv);
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Walks the ray from `start` heading `dir` cell by cell (configuration
/// `config`), calling `segment(cell, s, d)` for each stretch of length `d`
/// starting `s` along it, until `segment` returns false, the ray leaves
/// the geometry or [`MAX_SEGMENTS`] stretches.
fn walk(
    geometry: &GeometryKind,
    config: usize,
    start: [f64; 3],
    dir: [f64; 3],
    mut segment: impl FnMut(usize, f64, f64) -> bool,
) {
    const NUDGE: f64 = 1e-8;
    let mut pos = start;
    let mut s = 0.0;
    let mut on_surface = None;
    let Some(mut cell) = geometry.find_cell_index_along_in((pos[0], pos[1], pos[2]), dir, config)
    else {
        return;
    };
    for _ in 0..MAX_SEGMENTS {
        let hit =
            geometry.closest_boundary_within(cell, pos, dir, on_surface, f64::INFINITY, config);
        let d = match &hit {
            Some(h) if h.distance.is_finite() => h.distance,
            _ => return,
        };
        on_surface = hit.and_then(|h| h.surface_id).map(|surface_id| OnSurface {
            surface_id,
            offset: NUDGE,
        });
        if !segment(cell, s, d) {
            return;
        }
        s += d + NUDGE;
        pos = [0, 1, 2].map(|a| pos[a] + dir[a] * (d + NUDGE));
        cell = match geometry.find_cell_index_in((pos[0], pos[1], pos[2]), config) {
            Some(c) => c,
            None => return,
        };
    }
}

/// Unit directions spread evenly over the sphere (a Fibonacci lattice).
fn spread_directions(n: usize) -> impl Iterator<Item = [f64; 3]> {
    (0..n).map(move |k| {
        let z = 1.0 - (2 * k + 1) as f64 / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = k as f64 * 2.399_963_229_728_653;
        [r * phi.cos(), r * phi.sin(), z]
    })
}

/// A deterministic stream of uniforms in [0, 1) from `seed`.
fn uniforms(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

impl Target {
    fn from_cell(geometry: &GeometryKind, cell: usize) -> Option<Self> {
        // A mesh geometry's cells have no region: their boxes are not
        // finite, so they give no target.
        let bbox = geometry.cells().get(cell)?.region.bounding_box();
        if !bbox.is_finite() {
            return None;
        }
        let (lo, hi) = (bbox.lower_left, bbox.upper_right);
        let inside = |p: [f64; 3]| geometry.find_cell_index((p[0], p[1], p[2])) == Some(cell);
        let mut next = uniforms(cell as u64);
        let centre = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let point = std::iter::once(centre)
            .chain((0..1024).map(|_| [0, 1, 2].map(|a| lo[a] + next() * (hi[a] - lo[a]))))
            .find(|&p| inside(p))?;
        let n = 256;
        let mut sum = 0.0;
        for dir in spread_directions(n) {
            walk(geometry, 0, point, dir, |c, _, d| {
                if c == cell {
                    sum += d;
                    true
                } else {
                    false
                }
            });
        }
        let chord = sum / n as f64;
        (chord > 0.0).then_some(Self {
            cell: Some(cell),
            lo,
            hi,
            point,
            chord,
        })
    }

    fn from_box(lo: [f64; 3], hi: [f64; 3]) -> Option<Self> {
        if (0..3).any(|a| !lo[a].is_finite() || !hi[a].is_finite() || hi[a] <= lo[a]) {
            return None;
        }
        let point = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let n = 256;
        let chord = spread_directions(n)
            .filter_map(|d| ray_box(point, d, lo, hi).map(|(_, t1)| t1))
            .sum::<f64>()
            / n as f64;
        Some(Self {
            cell: None,
            lo,
            hi,
            point,
            chord,
        })
    }

    fn volume(&self) -> f64 {
        (0..3).map(|a| self.hi[a] - self.lo[a]).product()
    }
}

/// Whether `tally` can score photons: none of its particle filters rules
/// them out.
fn scores_photons(tally: &Tally) -> bool {
    tally.filters.iter().all(|f| match f {
        Filter::ParticleType(p) => p.matches(ParticleType::Photon),
        _ => true,
    })
}

/// The targets `tallies` give: the cells of photon cell tallies, else the
/// boxes of photon mesh tallies. A tally binned by material or surface, or
/// with neither cells nor a mesh, gives none.
fn targets_from(geometry: &GeometryKind, tallies: &[&Tally]) -> Vec<Target> {
    let cells = geometry.cells();
    let mut targets: Vec<Target> = Vec::new();
    let mut seen_cells = std::collections::HashSet::new();
    for tally in tallies.iter().filter(|t| scores_photons(t)) {
        if tally
            .filters
            .iter()
            .any(|f| matches!(f, Filter::Material(_) | Filter::Surface(_)))
        {
            continue;
        }
        if let Some(cf) = tally.get_cell_filter() {
            for id in &cf.cell_ids {
                let Some(index) = cells.iter().position(|c| c.cell_id == Some(*id)) else {
                    continue;
                };
                if seen_cells.insert(index)
                    && let Some(t) = Target::from_cell(geometry, index)
                {
                    targets.push(t);
                }
            }
        } else if let Some(mf) = tally.get_mesh_filter() {
            let b = mf.bounding_box();
            if let Some(t) = Target::from_box([b[0], b[1], b[2]], [b[3], b[4], b[5]])
                && !targets
                    .iter()
                    .any(|o| o.cell.is_none() && o.lo == t.lo && o.hi == t.hi)
            {
                targets.push(t);
            }
        }
    }
    let world = geometry.bounding_box();
    let world_volume: f64 = (0..3)
        .map(|a| world.upper_right[a] - world.lower_left[a])
        .product();
    if world_volume.is_finite() && world_volume > 0.0 {
        targets.retain(|t| t.volume() <= MAX_TARGET_SHARE * world_volume);
    }
    if targets.len() > MAX_TARGETS {
        targets.clear();
    }
    targets
}

impl ScatterAimSetup {
    /// The aim for a run over `geometry` scoring `tallies`, for the photon
    /// window sets among `windows` that ask for it (see
    /// [`WeightWindowBounds::scatter_aim`]), or `None` when none does or
    /// the tallies give no target: `cache`'s, kept from the model's last
    /// run, while it still fits, else worked out afresh and kept there.
    pub(crate) fn for_run<'w>(
        cache: &crate::variance_reduction::ScatterAimCache,
        geometry: &GeometryKind,
        tallies: &[&Tally],
        windows: impl IntoIterator<Item = &'w WeightWindowBounds>,
    ) -> Option<std::sync::Arc<Self>> {
        let mut photon_windows: Vec<&WeightWindowBounds> = Vec::new();
        for ww in windows {
            if ww.particle == ParticleType::Photon
                && ww.scatter_aim
                && !photon_windows.iter().any(|w| std::ptr::eq(*w, ww))
            {
                photon_windows.push(ww);
            }
        }
        if photon_windows.is_empty() {
            return None;
        }
        let targets = targets_from(geometry, tallies);
        if targets.is_empty() {
            return None;
        }

        // Each cell's material, as a row of the cross-section tables; a run
        // prepares fresh copies of the materials, so they are told apart by
        // address within the run only.
        let mut materials: Vec<&std::sync::Arc<yamc_materials::material::Material>> = Vec::new();
        let cell_sigma: Vec<u32> = geometry
            .cells()
            .iter()
            .map(|cell| {
                let Some(m) = geometry.material_for(cell) else {
                    return u32::MAX;
                };
                match materials.iter().position(|k| std::sync::Arc::ptr_eq(k, m)) {
                    Some(row) => row as u32,
                    None => {
                        materials.push(m);
                        (materials.len() - 1) as u32
                    }
                }
            })
            .collect();

        // The last run's setup fits while the targets, the cells' materials
        // (by their cross sections at a few energies, so a changed density
        // or composition tells) and the photon windows (each by address and
        // content) are the same. One that no longer fit could only aim less
        // well: any importance leaves every result unbiased.
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for t in &targets {
                t.cell.hash(&mut h);
                for x in t.lo.iter().chain(&t.hi) {
                    x.to_bits().hash(&mut h);
                }
            }
            cell_sigma.hash(&mut h);
            for m in &materials {
                for e in [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7] {
                    m.calculate_photon_xs(e).total.to_bits().hash(&mut h);
                }
            }
            for ww in &photon_windows {
                (*ww as *const WeightWindowBounds as usize).hash(&mut h);
                ww.mesh.shape().hash(&mut h);
                for x in ww.mesh.lower_left().iter().chain(&ww.mesh.width()) {
                    x.to_bits().hash(&mut h);
                }
                for x in ww.energy_bins.iter().flatten().chain(&ww.lower_bounds) {
                    x.to_bits().hash(&mut h);
                }
            }
            h.finish()
        };
        let mut kept = cache.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, setup)) = kept.as_ref()
            && *k == key
        {
            return Some(setup.clone());
        }
        let setup = std::sync::Arc::new(Self::build(
            targets,
            cell_sigma,
            &materials,
            &photon_windows,
        ));
        *kept = Some((key, setup.clone()));
        Some(setup)
    }

    fn build(
        targets: Vec<Target>,
        cell_sigma: Vec<u32>,
        materials: &[&std::sync::Arc<yamc_materials::material::Material>],
        photon_windows: &[&WeightWindowBounds],
    ) -> Self {
        // Photon total cross sections per material, for optical depths.
        let step = (SIGMA_HI / SIGMA_LO).ln() / (SIGMA_N - 1) as f64;
        let sigma: Vec<Vec<f64>> = materials
            .iter()
            .map(|m| {
                (0..SIGMA_N)
                    .map(|i| {
                        m.calculate_photon_xs(SIGMA_LO * (step * i as f64).exp())
                            .total
                    })
                    .collect()
            })
            .collect();

        let windows = photon_windows
            .iter()
            .map(|ww| {
                let nv = ww.num_voxels();
                let groups = ww.n_groups();
                let mut scale = vec![0.0; targets.len() * groups];
                let mut best = vec![0.0f64; groups];
                for (t, target) in targets.iter().enumerate() {
                    let Some(voxel) = ww.mesh.get_bin(target.point) else {
                        continue;
                    };
                    for g in 0..groups {
                        if let Some((lower, _)) = ww.bounds_near(g * nv + voxel, target.point)
                            && lower > 0.0
                        {
                            scale[t * groups + g] = 1.0 / (target.chord * lower);
                            best[g] = best[g].max(1.0 / lower);
                        }
                    }
                }
                WindowAim {
                    address: *ww as *const WeightWindowBounds as usize,
                    scale,
                    best,
                    sight: (0..nv).map(|_| AtomicU8::new(0)).collect(),
                }
            })
            .collect();
        Self {
            targets,
            cell_sigma,
            sigma,
            windows,
        }
    }

    /// The photon total macroscopic cross section of `cell` at `energy`.
    #[inline]
    fn sigma_at(&self, cell: usize, energy: f64) -> f64 {
        let Some(&row) = self.cell_sigma.get(cell) else {
            return 0.0;
        };
        if row == u32::MAX {
            return 0.0;
        }
        let t = &self.sigma[row as usize];
        let step = (SIGMA_HI / SIGMA_LO).ln() / (SIGMA_N - 1) as f64;
        let x = ((energy.clamp(SIGMA_LO, SIGMA_HI) / SIGMA_LO).ln() / step)
            .min((SIGMA_N - 1) as f64 - 1e-9);
        let i = x as usize;
        let f = x - i as f64;
        t[i] * (1.0 - f) + t[i + 1] * f
    }

    /// The expected uncollided track length along the ray from `pos`
    /// heading `dir` at `energy` in each of `active`'s targets (index, and
    /// where the ray enters and leaves its box), added to `lengths`,
    /// following the ray no further than optical depth `max_tau` or the
    /// farthest box exit.
    #[allow(clippy::too_many_arguments)]
    fn track(
        &self,
        geometry: &GeometryKind,
        config: usize,
        pos: [f64; 3],
        dir: [f64; 3],
        energy: f64,
        max_tau: f64,
        active: &[(usize, f64, f64)],
        lengths: &mut [f64],
    ) {
        let reach = active.iter().map(|a| a.2).fold(0.0, f64::max);
        let mut tau = 0.0;
        walk(geometry, config, pos, dir, |cell, s, d| {
            let sigma = self.sigma_at(cell, energy);
            for (k, &(t, enter, leave)) in active.iter().enumerate() {
                let (u0, u1) = match self.targets[t].cell {
                    Some(c) if c == cell => (s, s + d),
                    Some(_) => continue,
                    None => (s.max(enter), (s + d).min(leave)),
                };
                if u1 <= u0 {
                    continue;
                }
                let len = u1 - u0;
                let through = if sigma * len > 1e-9 {
                    (1.0 - (-sigma * len).exp()) / sigma
                } else {
                    len
                };
                lengths[k] += (-(tau + sigma * (u0 - s))).exp() * through;
            }
            tau += sigma * d;
            tau <= max_tau && s + d < reach
        });
    }

    /// Whether some target is in sight of `voxel` of `wa`'s window set
    /// `ww`: an uncollided ray between one of eight points in the voxel and
    /// one of sixteen in the targets' boxes crosses a target within
    /// [`SIGHT_TAU`] at [`SIGHT_ENERGY`]. Worked out once per voxel, from
    /// points that depend only on the voxel.
    fn in_sight(
        &self,
        wa: &WindowAim,
        ww: &WeightWindowBounds,
        geometry: &GeometryKind,
        voxel: usize,
    ) -> bool {
        match wa.sight.get(voxel).map(|s| s.load(Ordering::Relaxed)) {
            None | Some(1) => return false,
            Some(2) => return true,
            _ => {}
        }
        let shape = ww.mesh.shape();
        let idx = [
            voxel % shape[0],
            (voxel / shape[0]) % shape[1],
            voxel / (shape[0] * shape[1]),
        ];
        let ll = ww.mesh.lower_left();
        let w = ww.mesh.width();
        let mut next = uniforms(voxel as u64);
        let mut seen = false;
        let mut lengths = [0.0];
        'search: for _ in 0..8 {
            let p = [0, 1, 2].map(|a| ll[a] + (idx[a] as f64 + next()) * w[a]);
            for k in 0..16 {
                let t = k % self.targets.len();
                let target = &self.targets[t];
                let q = [0, 1, 2].map(|a| target.lo[a] + next() * (target.hi[a] - target.lo[a]));
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if n <= 0.0 {
                    seen = true;
                    break 'search;
                }
                let dir = [d[0] / n, d[1] / n, d[2] / n];
                let Some((enter, leave)) = ray_box(p, dir, target.lo, target.hi) else {
                    continue;
                };
                lengths[0] = 0.0;
                self.track(
                    geometry,
                    0,
                    p,
                    dir,
                    SIGHT_ENERGY,
                    SIGHT_TAU,
                    &[(t, enter, leave)],
                    &mut lengths,
                );
                if lengths[0] > 0.0 {
                    seen = true;
                    break 'search;
                }
            }
        }
        wa.sight[voxel].store(if seen { 2 } else { 1 }, Ordering::Relaxed);
        seen
    }

    /// The aim for the scatter of the photon `particle` about to collide,
    /// when its window set (among `windows`) asks for one and its bin aims.
    pub(crate) fn for_collision<'a>(
        &'a self,
        windows: &[&'a WeightWindowBounds],
        geometry: &'a GeometryKind,
        particle: &Particle,
    ) -> Option<ScatterAim<'a>> {
        let ww = *windows
            .iter()
            .find(|w| w.particle == ParticleType::Photon && w.scatter_aim)?;
        let address = ww as *const WeightWindowBounds as usize;
        let wa = self.windows.iter().find(|w| w.address == address)?;
        let bin = ww.locate(particle.position, particle.energy)?;
        let nv = ww.num_voxels();
        let lower = ww.bounds_at(bin)?.0;
        if lower.is_nan() || lower <= 0.0 || wa.best[bin / nv] * lower < MIN_GAIN {
            return None;
        }
        if !self.in_sight(wa, ww, geometry, bin % nv) {
            return None;
        }
        Some(ScatterAim {
            setup: self,
            wa,
            ww,
            geometry,
            config: particle.configuration as usize,
        })
    }
}

/// The aim of one photon scatter (see the module docs).
pub(crate) struct ScatterAim<'a> {
    setup: &'a ScatterAimSetup,
    wa: &'a WindowAim,
    ww: &'a WeightWindowBounds,
    geometry: &'a GeometryKind,
    config: usize,
}

/// The outcome a [`ScatterAim`] kept.
pub(crate) struct Aimed {
    pub(crate) mu: f64,
    /// The azimuth drawn with it (the photon heads at azimuth + offset).
    pub(crate) phi: f64,
    /// Its energy (eV) as `draw` gave it.
    pub(crate) energy: f64,
    /// What the weight is multiplied by.
    pub(crate) factor: f64,
    /// Whether its streaming importance chose it: the photon then passes
    /// the window checks by until its next collision.
    pub(crate) streams: bool,
}

impl ScatterAim<'_> {
    /// The importance of leaving `pos` heading `dir` at `energy`: the
    /// larger of the inverse window toward `dir` and the streaming
    /// importance, and whether streaming set it. `None` without a window.
    fn importance(&self, pos: [f64; 3], dir: [f64; 3], energy: f64) -> Option<(f64, bool)> {
        let ww = self.ww;
        let bin = ww.locate(pos, energy)?;
        let windowed = ww
            .bounds_toward(bin, pos, dir)
            .and_then(|(lower, _)| (lower > 0.0).then(|| 1.0 / lower))?;
        let groups = self.wa.best.len();
        let g = bin / ww.num_voxels();
        // Targets whose box the ray crosses and whose whole crossing could
        // beat the window: the uncollided length in a target is at most
        // its box's chord.
        let mut active = [(0usize, 0.0f64, 0.0f64); MAX_TARGETS];
        let mut scales = [0.0f64; MAX_TARGETS];
        let mut n = 0;
        for (t, target) in self.setup.targets.iter().enumerate() {
            let scale = self.wa.scale[t * groups + g];
            if scale <= 0.0 {
                continue;
            }
            let Some((enter, leave)) = ray_box(pos, dir, target.lo, target.hi) else {
                continue;
            };
            if (leave - enter) * scale <= windowed {
                continue;
            }
            active[n] = (t, enter, leave);
            scales[n] = scale;
            n += 1;
        }
        if n == 0 {
            return Some((windowed, false));
        }
        let mut lengths = [0.0f64; MAX_TARGETS];
        self.setup.track(
            self.geometry,
            self.config,
            pos,
            dir,
            energy,
            TRACE_TAU,
            &active[..n],
            &mut lengths[..n],
        );
        let streamed = (0..n).map(|k| lengths[k] * scales[k]).fold(0.0, f64::max);
        Some(if streamed > windowed {
            (streamed, true)
        } else {
            (windowed, false)
        })
    }

    /// Draws [`CANDIDATES`] (cosine, outgoing energy) pairs from `draw`,
    /// each with an even azimuth (the photon heading at azimuth +
    /// `offset`), and keeps one (see [`pick`]).
    pub(crate) fn resample<R: rand::Rng + ?Sized>(
        &self,
        particle: &Particle,
        offset: f64,
        rng: &mut R,
        mut draw: impl FnMut(&mut R) -> (f64, f64),
    ) -> Aimed {
        let [ux, uy, uz] = particle.direction;
        let mut fallback = None;
        let mut drawn = [(0.0f64, 0.0f64, 0.0f64, false); CANDIDATES];
        let mut importance = [0.0f64; CANDIDATES];
        for (c, imp) in drawn.iter_mut().zip(importance.iter_mut()) {
            let (mu, energy) = draw(rng);
            let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let dir = rotate_direction_fast(ux, uy, uz, mu, phi + offset);
            // A candidate without a window (its energy outside the bins)
            // takes the importance of the photon before the scatter.
            let (i, streams) = self
                .importance(particle.position, dir, energy)
                .unwrap_or_else(|| {
                    let i = *fallback.get_or_insert_with(|| {
                        self.importance(particle.position, particle.direction, particle.energy)
                            .map_or(1.0, |(i, _)| i)
                    });
                    (i, false)
                });
            *c = (mu, phi, energy, streams);
            *imp = i;
        }
        let (j, factor) = pick(&importance, rng.random::<f64>());
        let (mu, phi, energy, streams) = drawn[j];
        Aimed {
            mu,
            phi,
            energy,
            factor,
            streams,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kept candidate's factor times any function of it averages, over
    /// the uniform the pick is made from, to the function's mean over the
    /// candidates, however lopsided their importances.
    #[test]
    fn pick_is_unbiased() {
        let cases: [&[f64]; 6] = [
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            &[1e-9, 1e-9, 1e-9, 1e4, 1e-9, 1e-9, 1e-9, 1e-9],
            &[0.0, 0.0, 3.0, 0.0, 7.0, 0.0, 0.0, 0.0],
            &[0.0; 8],
            &[2.5, 1e6, 3.0, 1e-3, 0.5, 9.0, 1e6, 4.0],
            &[1e300, 1e-300, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ];
        let f = [3.0, -1.0, 0.5, 7.0, 2.0, -4.0, 11.0, 0.25];
        let want = f.iter().sum::<f64>() / f.len() as f64;
        let steps = 2_000_000;
        for imp in cases {
            let mut got = 0.0;
            for k in 0..steps {
                let (j, factor) = pick(imp, (k as f64 + 0.5) / steps as f64);
                assert!(factor.is_finite() && factor > 0.0);
                assert!(factor <= (1.0 + DEFENSIVE) / DEFENSIVE + 1e-12);
                got += factor * f[j];
            }
            got /= steps as f64;
            assert!(
                (got - want).abs() < 1e-4 * want.abs().max(1.0),
                "{imp:?}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn ray_box_enters_and_leaves() {
        let (t0, t1) = ray_box([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], [-1.0; 3], [1.0; 3]).unwrap();
        assert!((t0 - 4.0).abs() < 1e-12 && (t1 - 6.0).abs() < 1e-12);
        assert!(ray_box([0.0, 0.0, -5.0], [0.0, 0.0, -1.0], [-1.0; 3], [1.0; 3]).is_none());
        assert!(ray_box([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0; 3], [1.0; 3]).is_none());
        let (t0, t1) = ray_box([0.0; 3], [1.0, 0.0, 0.0], [-1.0; 3], [1.0; 3]).unwrap();
        assert!(t0 == 0.0 && (t1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn box_target_chord_is_the_mean_distance_to_the_edge() {
        // From a cube's centre the mean distance to its faces over
        // directions lies between the inscribed and circumscribed radii.
        let t = Target::from_box([-1.0; 3], [1.0; 3]).unwrap();
        assert!(t.chord > 1.0 && t.chord < 3f64.sqrt(), "{}", t.chord);
        assert!(Target::from_box([0.0; 3], [0.0, 1.0, 1.0]).is_none());
    }
}
