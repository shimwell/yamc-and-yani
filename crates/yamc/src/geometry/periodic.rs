//! Periodic boundaries: planes with `boundary = Periodic` come in pairs, and
//! a particle leaving through one plane of a pair re-enters through the other,
//! moved by the rigid map that takes the first plane onto the second.
//!
//! Pairs are found when the geometry is built, from the planes themselves:
//! two periodic planes that are parallel, facing each other across the
//! cells they bound, are a translation.

use std::sync::Arc;

use crate::geo::{BoundaryType, Surface, SurfaceKind};
use crate::geometry::cell::Cell;

/// Where a particle leaving through surface `from` re-enters: through
/// surface `to`, at `rotation · x + translation`, its direction rotated
/// alike.
#[derive(Debug, Clone, PartialEq)]
pub struct Wrap {
    pub from: usize,
    pub to: usize,
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
}

impl Wrap {
    /// `v` rotated by the wrap (a direction).
    pub fn turn(&self, v: [f64; 3]) -> [f64; 3] {
        self.rotation
            .map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
    }

    /// `x` moved by the wrap (a position).
    pub fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        let r = self.turn(x);
        [0, 1, 2].map(|i| r[i] + self.translation[i])
    }
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// How close to 1 the cosine between two normals must be for the planes to
/// count as parallel (about 1e-6 rad).
const PARALLEL: f64 = 1.0 - 5e-13;

/// A periodic plane as its cells see it: its unit normal pointing into
/// them, and its offset along that normal.
struct Face<'a> {
    surface: &'a Arc<Surface>,
    id: usize,
    inward: [f64; 3],
    offset: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The wraps of every periodic surface of `cells`, both ways round each
/// pair, or an error saying which surface cannot be paired.
pub(crate) fn pair_periodic(cells: &[Cell]) -> Result<Vec<Wrap>, String> {
    let mut faces: Vec<Face> = Vec::new();
    for (surface, above) in cells.iter().flat_map(|c| c.cached_surfaces.iter()) {
        if surface.boundary != BoundaryType::Periodic {
            continue;
        }
        let name = |s: &Surface| s.surface_id.map_or("?".to_string(), |id| id.to_string());
        if let Some(face) = faces.iter().find(|f| Arc::ptr_eq(f.surface, surface)) {
            if (dot(face.inward, plane_normal(surface)) > 0.0) != *above {
                return Err(format!(
                    "periodic surface {} bounds cells on both of its sides: a periodic \
                     surface is an edge of the model",
                    name(surface)
                ));
            }
            continue;
        }
        let SurfaceKind::Plane { a, b, c, d } = surface.kind else {
            return Err(format!(
                "periodic surface {} is a {}: only planes can be periodic",
                name(surface),
                surface.kind.name()
            ));
        };
        let Some(id) = surface.surface_id else {
            return Err("a periodic surface needs a surface_id".to_string());
        };
        let norm = (a * a + b * b + c * c).sqrt();
        let sign = if *above { 1.0 } else { -1.0 } / norm;
        faces.push(Face {
            surface,
            id,
            inward: [a, b, c].map(|x| x * sign),
            offset: d * sign,
        });
    }
    let mut wraps = Vec::with_capacity(faces.len());
    for face in &faces {
        let facing: Vec<&Face> = faces
            .iter()
            .filter(|g| dot(face.inward, g.inward) < -PARALLEL)
            .collect();
        let [partner] = facing[..] else {
            return Err(format!(
                "periodic plane {} needs exactly one parallel periodic plane facing it \
                 across the model, and has {}",
                face.id,
                facing.len()
            ));
        };
        // `partner` lies where `inward · x = -partner.offset`; leaving through
        // `face` the particle moves along `inward` by the gap between them.
        let gap = -partner.offset - face.offset;
        wraps.push(Wrap {
            from: face.id,
            to: partner.id,
            rotation: IDENTITY,
            translation: face.inward.map(|x| x * gap),
        });
    }
    Ok(wraps)
}

/// The normal `(a, b, c)` of a plane (its `above` side), not normalised.
fn plane_normal(surface: &Surface) -> [f64; 3] {
    match surface.kind {
        SurfaceKind::Plane { a, b, c, .. } => [a, b, c],
        _ => [0.0; 3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{HalfspaceType, Region};

    fn plane(id: usize, n: [f64; 3], d: f64) -> Arc<Surface> {
        Arc::new(Surface::new_plane(
            n[0],
            n[1],
            n[2],
            d,
            Some(id),
            Some(BoundaryType::Periodic),
        ))
    }

    fn slab(lo: &Arc<Surface>, hi: &Arc<Surface>) -> Cell {
        let region = Region::new_from_halfspace(HalfspaceType::Above(lo.clone())).intersection(
            &Region::new_from_halfspace(HalfspaceType::Below(hi.clone())),
        );
        Cell::new(None, region, None, None)
    }

    #[test]
    fn parallel_planes_facing_each_other_wrap_by_their_gap() {
        let (lo, hi) = (
            plane(1, [1.0, 0.0, 0.0], -2.0),
            plane(2, [2.0, 0.0, 0.0], 6.0),
        );
        let wraps = pair_periodic(&[slab(&lo, &hi)]).unwrap();
        let out = wraps.iter().find(|w| w.from == 1).unwrap();
        assert_eq!(out.to, 2);
        // Leaving through x = -2, the particle comes in at x = 3.
        assert_eq!(out.apply([-2.0, 1.0, 1.0]), [3.0, 1.0, 1.0]);
        assert_eq!(out.turn([-0.6, 0.8, 0.0]), [-0.6, 0.8, 0.0]);
        let back = wraps.iter().find(|w| w.from == 2).unwrap();
        assert_eq!(back.apply([3.0, 0.0, 0.0]), [-2.0, 0.0, 0.0]);
    }

    #[test]
    fn an_unpaired_or_curved_periodic_surface_is_refused() {
        let lo = plane(1, [1.0, 0.0, 0.0], 0.0);
        let tilted = plane(2, [1.0, 0.1, 0.0], 5.0);
        let err = pair_periodic(&[slab(&lo, &tilted)]).unwrap_err();
        assert!(err.contains("exactly one parallel"), "{err}");
        let ball = Arc::new(Surface::new_sphere(
            0.0,
            0.0,
            0.0,
            1.0,
            Some(3),
            Some(BoundaryType::Periodic),
        ));
        let cell = Cell::new(
            None,
            Region::new_from_halfspace(HalfspaceType::Below(ball)),
            None,
            None,
        );
        let err = pair_periodic(&[cell]).unwrap_err();
        assert!(err.contains("only planes"), "{err}");
    }
}
