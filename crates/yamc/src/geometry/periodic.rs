//! Periodic boundaries: planes with `boundary = Periodic` come in pairs, and
//! a particle leaving through one plane of a pair re-enters through the other,
//! moved by the rigid map that takes the first plane onto the second.
//!
//! Pairs are found when the geometry is built, from the planes themselves:
//! - two periodic planes that are parallel, facing each other across the
//!   cells they bound, are a translation;
//! - the two periodic planes left without a parallel partner are a rotation
//!   about the line where they meet, by the angle of the sector between
//!   them, which must divide 360°.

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
    let mut unpaired: Vec<&Face> = Vec::new();
    for face in &faces {
        let facing: Vec<&Face> = faces
            .iter()
            .filter(|g| dot(face.inward, g.inward) < -PARALLEL)
            .collect();
        match facing[..] {
            [] => unpaired.push(face),
            [partner] => {
                // `partner` lies where `inward · x = -partner.offset`; leaving
                // through `face` the particle moves along `inward` by the gap.
                let gap = -partner.offset - face.offset;
                wraps.push(Wrap {
                    from: face.id,
                    to: partner.id,
                    rotation: IDENTITY,
                    translation: face.inward.map(|x| x * gap),
                });
            }
            _ => {
                return Err(format!(
                    "periodic plane {} has {} parallel periodic planes facing it: it \
                     pairs with exactly one",
                    face.id,
                    facing.len()
                ));
            }
        }
    }
    match unpaired[..] {
        [] => {}
        [a, b] => {
            let (forward, back) = rotation_pair(a, b)?;
            wraps.push(forward);
            wraps.push(back);
        }
        _ => {
            let ids: Vec<usize> = unpaired.iter().map(|f| f.id).collect();
            return Err(format!(
                "periodic planes {ids:?} have no parallel periodic plane facing them: \
                 planes without one pair as a rotation about the line where they meet, \
                 which takes exactly two"
            ));
        }
    }
    Ok(wraps)
}

/// The rotation taking periodic plane `a` onto `b` about the line where
/// they meet, and its inverse: a particle leaving the sector between them
/// through `a` comes back in through `b`.
fn rotation_pair(a: &Face, b: &Face) -> Result<(Wrap, Wrap), String> {
    let axis = normalised(cross(a.inward, b.inward));
    // The point of the line nearest the origin: on both planes and on the
    // plane through the origin across the line.
    let det = dot(a.inward, cross(b.inward, axis));
    let rhs = [0, 1, 2]
        .map(|i| a.offset * cross(b.inward, axis)[i] + b.offset * cross(axis, a.inward)[i]);
    let centre = rhs.map(|x| x / det);
    // Each plane's half that bounds the sector, as a direction from the
    // line: the one on the inner side of the other plane.
    let edge = |f: &Face, other: &Face| {
        let t = cross(axis, f.inward);
        if dot(t, other.inward) > 0.0 {
            t
        } else {
            t.map(|x| -x)
        }
    };
    let (ta, tb) = (edge(a, b), edge(b, a));
    let angle = dot(axis, cross(ta, tb)).atan2(dot(ta, tb));
    let copies = std::f64::consts::TAU / angle.abs();
    if (copies - copies.round()).abs() > 1e-6 {
        return Err(format!(
            "periodic planes {} and {} bound a sector of {:.6}°, which does not divide 360°",
            a.id,
            b.id,
            angle.abs().to_degrees()
        ));
    }
    let wrap = |from: &Face, to: &Face, angle: f64| {
        let rotation = rotation_about(axis, angle);
        let turned = rotation.map(|row| dot(row, centre));
        Wrap {
            from: from.id,
            to: to.id,
            rotation,
            translation: [0, 1, 2].map(|i| centre[i] - turned[i]),
        }
    };
    Ok((wrap(a, b, angle), wrap(b, a, -angle)))
}

/// The rotation by `angle` (radians, right-handed) about unit `axis`.
fn rotation_about(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle.sin_cos();
    let [x, y, z] = axis;
    let k = 1.0 - c;
    [
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalised(v: [f64; 3]) -> [f64; 3] {
    let n = dot(v, v).sqrt();
    v.map(|x| x / n)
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

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-12)
    }

    #[test]
    fn planes_meeting_at_a_line_wrap_by_the_sector_angle() {
        // The quarter x > 0, y > 0, as cut by y = 0 and x = 0.
        let (floor, wall) = (
            plane(1, [0.0, 1.0, 0.0], 0.0),
            plane(2, [1.0, 0.0, 0.0], 0.0),
        );
        let quarter = Region::new_from_halfspace(HalfspaceType::Above(floor))
            .intersection(&Region::new_from_halfspace(HalfspaceType::Above(wall)));
        let wraps = pair_periodic(&[Cell::new(None, quarter, None, None)]).unwrap();
        let out = wraps.iter().find(|w| w.from == 1).unwrap();
        assert_eq!(out.to, 2);
        // Leaving through y = 0 at x = 3, it comes in through x = 0 at y = 3,
        // its direction turned by 90° about z.
        assert!(close(out.apply([3.0, 0.0, 1.0]), [0.0, 3.0, 1.0]));
        assert!(close(out.turn([0.6, -0.8, 0.0]), [0.8, 0.6, 0.0]));
        let back = wraps.iter().find(|w| w.from == 2).unwrap();
        assert!(close(back.apply([0.0, 3.0, 1.0]), [3.0, 0.0, 1.0]));
    }

    #[test]
    fn a_sector_about_an_offset_axis_wraps_about_that_axis() {
        // A 60° sector about the vertical line through (1, 2), between the
        // plane y = 2 (cell above) and the plane at 60° to it.
        let s = 3.0_f64.sqrt() / 2.0;
        let floor = plane(1, [0.0, 1.0, 0.0], 2.0);
        let side = plane(2, [s, -0.5, 0.0], s * 1.0 - 0.5 * 2.0);
        let sector = Region::new_from_halfspace(HalfspaceType::Above(floor))
            .intersection(&Region::new_from_halfspace(HalfspaceType::Above(side)));
        let wraps = pair_periodic(&[Cell::new(None, sector, None, None)]).unwrap();
        let out = wraps.iter().find(|w| w.from == 1).unwrap();
        // 4 along the floor from the axis, it comes in 4 along the other side.
        assert!(close(
            out.apply([5.0, 2.0, 0.0]),
            [1.0 + 4.0 * 0.5, 2.0 + 4.0 * s, 0.0]
        ));
    }

    #[test]
    fn a_sector_that_does_not_divide_a_turn_is_refused() {
        let floor = plane(1, [0.0, 1.0, 0.0], 0.0);
        let (s, c) = 70f64.to_radians().sin_cos();
        let side = plane(2, [s, -c, 0.0], 0.0);
        let sector = Region::new_from_halfspace(HalfspaceType::Above(floor))
            .intersection(&Region::new_from_halfspace(HalfspaceType::Above(side)));
        let err = pair_periodic(&[Cell::new(None, sector, None, None)]).unwrap_err();
        assert!(err.contains("does not divide 360"), "{err}");
    }

    #[test]
    fn an_unpaired_or_curved_periodic_surface_is_refused() {
        let lo = plane(1, [1.0, 0.0, 0.0], 0.0);
        let hi = plane(2, [1.0, 0.0, 0.0], 5.0);
        let lone = plane(3, [0.0, 1.0, 0.0], 0.0);
        let cell = Cell::new(
            None,
            slab(&lo, &hi)
                .region
                .intersection(&Region::new_from_halfspace(HalfspaceType::Above(lone))),
            None,
            None,
        );
        let err = pair_periodic(&[cell]).unwrap_err();
        assert!(err.contains("exactly two"), "{err}");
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
