"""Check that every tet-meshed solid is conformal with its own surface, or refused.

    python tools/tet_conformity/harness.py DIR_OR_STEP [...] [--out results.jsonl]
        [--target-fraction 0.1] [--timeout 900] [--jobs 4]

Meshes each STEP file the way ``MeshGeometry.from_cadquery`` does (imprint,
surface mesh, tet mesh of every solid) and checks each solid's tets against
the surface triangles transport tracks against. After meshing they share
exact coordinates, so the check is exact:

- ``off_surface``: faces of the solid's tets that bound it (faces of one tet
  only) whose centroid is more than 1e-7 of the model's extent off its
  surface: what the legacy clip fallback leaves, or a face cut across two
  facets of a curved surface.
- ``unmatched_on_surface``: bounding faces that lie on the surface but are
  not its triangles: the tets refine the surface there and the surface was
  not refined to match (the conformal repair skips a solid with any face off
  its surface), so transport meets hanging nodes.
- ``hanging``: surface triangles that no tet presents.
- ``volume_error``: the tets' volume against the volume the surface encloses.
- ``fallback``: the mesher reported keeping a fallback mesh for the solid.

A model the mesher refuses is recorded as refused with the reason, which is
an acceptable outcome; a solid returned with ``off_surface`` or ``hanging``
above zero, or a volume error above 1e-6, is not. Each model runs in its own
process with a timeout, so one that hangs or crashes is recorded and the run
goes on. Runs by hand, not in CI: the zoo and GEOUNED models it is meant for
(``~/model_benchmark_zoo``, GEOUNED's ``testing/inputSTEP``) are not in this
repository.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

VOLUME_TOLERANCE = 1e-6


def _step_files(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in (".stp", ".step"))
        elif p.suffix.lower() in (".stp", ".step"):
            yield p


def _tet_volume(a, b, c, d):
    ab = [b[i] - a[i] for i in range(3)]
    ac = [c[i] - a[i] for i in range(3)]
    ad = [d[i] - a[i] for i in range(3)]
    return abs(
        ab[0] * (ac[1] * ad[2] - ac[2] * ad[1])
        - ab[1] * (ac[0] * ad[2] - ac[2] * ad[0])
        + ab[2] * (ac[0] * ad[1] - ac[1] * ad[0])
    ) / 6.0


def _enclosed_volume(points, triangles):
    """Signed volume by the divergence theorem, made positive."""
    v = 0.0
    for t in triangles:
        a, b, c = (points[i] for i in t)
        v += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
    return abs(v)


def _distance_to_surface(points, triangles, tol):
    """Distance from each of `points` to the nearest of `triangles` (corner
    coordinates, shape (n, 3, 3)) whose bounding box, grown by `tol`, holds
    it: the distance to the triangle's plane where the point projects inside
    it, infinite where no triangle qualifies. Enough to tell a face lying on
    the surface (within `tol`) from one off it."""
    import numpy as np

    tri = np.asarray(triangles, dtype=float)
    pts = np.asarray(points, dtype=float)
    out = np.full(len(pts), np.inf)
    if len(pts) == 0 or len(tri) == 0:
        return out
    lo, hi = tri.min(axis=1) - tol, tri.max(axis=1) + tol
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    unit = n / np.where(area2 > 0, area2, 1.0)[:, None]
    for start in range(0, len(pts), 256):
        chunk = pts[start:start + 256]
        hit = np.all((chunk[:, None, :] >= lo) & (chunk[:, None, :] <= hi), axis=2)
        for i, j in zip(*np.nonzero(hit)):
            p = chunk[i]
            d = float((p - a[j]) @ unit[j])
            q = p - d * unit[j]
            w = [np.cross(v1 - q, v2 - q) @ unit[j] for v1, v2 in ((b[j], c[j]), (c[j], a[j]), (a[j], b[j]))]
            if area2[j] > 0 and min(w) >= -1e-9 * area2[j]:
                out[start + i] = min(out[start + i], abs(d))
    return out


def _check_solid(mesh, solid_id, tet_v, tet_t, extent):
    """How one solid's tets meet its surface triangles, and their volume."""
    fids = set(mesh.solid_faces[solid_id])
    surface = [
        tri for tri, fid in zip(mesh.triangles, mesh.triangle_face_ids) if fid in fids
    ]
    key = lambda pts: frozenset(tuple(p) for p in pts)  # noqa: E731
    surface_keys = {key([mesh.vertices[i] for i in tri]) for tri in surface}
    faces = Counter()
    for t in tet_t:
        for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            faces[key([tet_v[t[i]] for i in f])] += 1
    boundary = {f for f, n in faces.items() if n == 1}
    unmatched = [f for f in boundary if f not in surface_keys]
    # Of those, the ones whose centroid is off the surface: what a clip
    # fallback leaves, or a face cut across two facets.
    centroids = [[sum(p[i] for p in f) / 3.0 for i in range(3)] for f in unmatched]
    corners = [[mesh.vertices[i] for i in tri] for tri in surface]
    distance = _distance_to_surface(centroids, corners, 1e-7 * extent)
    off = distance > 1e-7 * extent
    filled = sum(_tet_volume(*(tet_v[i] for i in t)) for t in tet_t)
    # Triangles follow their face's orientation; a face the solid holds
    # reversed points into it, so turn it round before summing.
    oriented = [
        tri[::-1] if mesh.face_solid_reversed.get((solid_id, fid)) else tri
        for tri, fid in zip(mesh.triangles, mesh.triangle_face_ids)
        if fid in fids
    ]
    enclosed = _enclosed_volume(mesh.vertices, oriented)
    return {
        "solid": solid_id,
        "tag": mesh.material_tags[solid_id - 1] if solid_id - 1 < len(mesh.material_tags) else None,
        "tets": len(tet_t),
        "surface_triangles": len(surface),
        "boundary_faces": len(boundary),
        "off_surface": int(off.sum()),
        "worst_off_surface": float(
            distance[off & (distance < float("inf"))].max(initial=0.0) / extent
        ) if off.any() else 0.0,
        "unmatched_on_surface": int(len(unmatched) - off.sum()),
        "hanging": sum(1 for f in surface_keys if f not in boundary),
        "volume_error": (filled - enclosed) / enclosed if enclosed > 0 else None,
    }


def _mesh_model(path, target_fraction, queue):
    """Mesh one model in this process and put its record on `queue`.
    The mesher's stderr goes to a file, read back for its fallback notes."""
    record = {"model": str(path)}
    with tempfile.TemporaryFile(mode="w+") as err:
        saved = os.dup(2)
        os.dup2(err.fileno(), 2)
        t0 = time.perf_counter()
        try:
            import cadquery as cq
            from yamc.cad.mesher import _CadMesher, _default_tet_edge_length

            solids = cq.importers.importStep(str(path)).solids().vals()
            tags = [f"s{i}" for i in range(len(solids))]
            assy = cq.Assembly()
            for tag, solid in zip(tags, solids):
                assy.add(solid, name=tag)
            mesher = _CadMesher()
            mesher.add_cadquery_object(assy, tags)
            surface = mesher.mesh()
            target = _default_tet_edge_length(surface.vertices) * target_fraction / 0.1
            mesher.mesh_volumes(volumes_to_tet=None, tet_target_edge_length=target)
            record["target_edge_length"] = target
            verts = mesher._surface_mesh.vertices
            extent = max(max(v[i] for v in verts) - min(v[i] for v in verts) for i in range(3))
            record["solids"] = [
                _check_solid(mesher._surface_mesh, sid, tv, tt, extent)
                for sid, (tv, tt) in sorted(mesher._tet_data.items())
            ]
            record["conform_stats"] = list(getattr(mesher, "_conform_stats", ()) or ())
            record["outcome"] = "meshed"
        except Exception as e:  # a refusal is a result, not a harness failure
            record["outcome"] = "refused"
            record["error"] = f"{type(e).__name__}: {e}"[:2000]
        record["seconds"] = time.perf_counter() - t0
        os.dup2(saved, 2)
        os.close(saved)
        err.seek(0)
        notes = [line.strip() for line in err if "[vol]" in line]
    record["mesher_notes"] = notes[:50]
    record["fallback"] = any("fallback" in n or "fell back" in n for n in notes)
    queue.put(record)


def _run(path, target_fraction, timeout):
    # Spawned, not forked: the models are started from a thread pool, and a
    # child forked while another thread holds a lock can hang before it runs.
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_mesh_model, args=(path, target_fraction, queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"model": str(path), "outcome": "timeout", "seconds": timeout}
    if queue.empty():
        return {"model": str(path), "outcome": "crashed", "exitcode": proc.exitcode}
    return queue.get()


def _verdict(record):
    if record["outcome"] != "meshed":
        return record["outcome"]
    bad = [
        s for s in record["solids"]
        if s["off_surface"] or s["unmatched_on_surface"] or s["hanging"]
        or (s["volume_error"] is not None and abs(s["volume_error"]) > VOLUME_TOLERANCE)
    ]
    return "NOT CONFORMAL" if bad else "conformal"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="STEP files, or directories searched for them")
    ap.add_argument("--out", default="tet_conformity.jsonl")
    ap.add_argument(
        "--target-fraction", type=float, default=0.1,
        help="tet edge length as a fraction of the model's bounding-box diagonal",
    )
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per model")
    ap.add_argument("--jobs", type=int, default=1, help="models meshed at once")
    a = ap.parse_args()
    files = list(_step_files(a.paths))
    if not files:
        sys.exit("no STEP files found")
    ctx_jobs = max(1, a.jobs)
    with open(a.out, "w") as out, mp.pool.ThreadPool(ctx_jobs) as pool:
        for record in pool.imap(lambda p: _run(p, a.target_fraction, a.timeout), files):
            record["verdict"] = _verdict(record)
            out.write(json.dumps(record) + "\n")
            out.flush()
            solids = record.get("solids", [])
            worst = max((abs(s["volume_error"] or 0.0) for s in solids), default=0.0)
            print(
                f"{record['verdict']:14s} {Path(record['model']).name:40s} "
                f"{len(solids):4d} solids  off-surface {sum(s['off_surface'] for s in solids):6d}  "
                f"unmatched {sum(s['unmatched_on_surface'] for s in solids):6d}  "
                f"hanging {sum(s['hanging'] for s in solids):6d}  worst volume error {worst:.1e}  "
                f"fallback {record.get('fallback', '-')}  {record.get('seconds', 0):.0f} s",
                flush=True,
            )
    counts = Counter(json.loads(line)["verdict"] for line in open(a.out))
    print(dict(counts))


if __name__ == "__main__":
    import multiprocessing.pool  # noqa: F401  (ThreadPool)

    main()
