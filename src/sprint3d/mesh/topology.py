"""Surface topology diagnostics (edge-connected triangles, not UV charts).

CPU-only and opt-in. UV seams are welded by exact position for measurement,
never by modifying the exported mesh. Area and boundary metrics are geometric
proxies, not a claim that a single image determines the true scene.
"""
from __future__ import annotations

import numpy as np

MAX_FACES = 20_000_000
INTERMEDIATE_MAX_FACES = 8_000_000
AREA_CHUNK = 500_000


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _mesh_arrays(vertices, faces, weld=False):
    if len(faces) > MAX_FACES:
        raise ValueError(f"topology diagnostic limit: {MAX_FACES} triangles")
    v = np.asarray(_numpy(vertices), dtype=np.float32)
    f = np.asarray(_numpy(faces), dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("topology requires Nx3 vertices and Mx3 triangles")
    if len(f) > MAX_FACES:
        raise ValueError(f"topology diagnostic limit: {MAX_FACES} triangles")
    if len(v) >= 2**32 or not np.isfinite(v).all():
        raise ValueError("invalid topology vertices")
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("invalid topology face index")
    if weld:
        v, inverse = np.unique(v, axis=0, return_inverse=True)
        f = inverse.reshape(-1)[f]
    return v, f


def _areas(v, f):
    area = np.empty(len(f), dtype=np.float64)
    for start in range(0, len(f), AREA_CHUNK):
        stop = min(start + AREA_CHUNK, len(f))
        tri = v[f[start:stop]]
        area[start:stop] = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        ) * 0.5
    return area


def _edge_groups(f):
    # One sortable uint64 key per undirected edge. Each block stores one
    # triangle edge; order % face_count recovers its incident triangle.
    n = len(f)
    keys = np.empty(3 * n, dtype=np.uint64)
    for k in range(3):
        a = f[:, k]
        b = f[:, (k + 1) % 3]
        keys[k*n:(k+1)*n] = (
            np.minimum(a, b).astype(np.uint64) << np.uint64(32)
        ) | np.maximum(a, b).astype(np.uint64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    del keys
    same = sorted_keys[1:] == sorted_keys[:-1]
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    counts = np.diff(np.r_[starts, len(sorted_keys)])
    boundary = order[starts[counts == 1]]
    return order, same, counts, boundary


def _analyze(v, f):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    original_count = len(f)
    area = _areas(v, f)
    valid = np.isfinite(area) & (area > 0)
    invalid = int((~valid).sum())
    if invalid:
        f, area = f[valid], area[valid]
    n = len(f)
    total = float(area.sum())
    result = {
        "vertices": int(len(v)), "faces": int(original_count),
        "degenerate_faces": invalid, "surface_area": total,
        "components": 0, "major_components": 0, "largest_area_fraction": 0.0,
        "small_component_area_fraction": 0.0, "boundary_edges": 0,
        "boundary_length": 0.0, "nonmanifold_edges": 0, "nonmanifold_fraction": 0.0,
    }
    if not n:
        return result

    order, same, counts, boundary = _edge_groups(f)
    links = np.flatnonzero(same)
    a = (order[links] % n).astype(np.int32)
    b = (order[links + 1] % n).astype(np.int32)
    graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n)).tocsr()
    del a, b, links, order, same
    num, labels = connected_components(graph, directed=False, return_labels=True)
    del graph
    component_area = np.bincount(labels, weights=area, minlength=num)
    major = component_area >= total * 0.01
    boundary_face = boundary % n
    boundary_corner = boundary // n
    ea = f[boundary_face, boundary_corner]
    eb = f[boundary_face, (boundary_corner + 1) % 3]
    length = 0.0
    for start in range(0, len(ea), AREA_CHUNK):
        sl = slice(start, start + AREA_CHUNK)
        length += float(np.linalg.norm(v[ea[sl]] - v[eb[sl]], axis=1).sum(dtype=np.float64))
    nonmanifold = int((counts > 2).sum())
    result.update(
        components=int(num), major_components=int(major.sum()),
        largest_area_fraction=float(component_area.max() / total),
        small_component_area_fraction=float(component_area[~major].sum() / total),
        boundary_edges=int(len(boundary)), boundary_length=length,
        nonmanifold_edges=nonmanifold,
        nonmanifold_fraction=nonmanifold / len(counts),
    )
    return result


def topology_metrics(vertices, faces, *, weld=False):
    v, f = _mesh_arrays(vertices, faces, weld)
    return _analyze(v, f)


def intermediate_topology(vertices, faces, *, weld=False):
    """Bound expensive intermediate audits before a GPU-to-host transfer.

    Record a visible size-based skip, not a synthetic topology result. The
    final GLB is still measured strictly with topology_metrics.
    """
    if len(faces) > INTERMEDIATE_MAX_FACES:
        return {"status": "skipped", "reason": "intermediate_face_limit",
                "vertices": len(vertices), "faces": len(faces), "limit": INTERMEDIATE_MAX_FACES}
    return topology_metrics(vertices, faces, weld=weld)


def glb_topology(path):
    """Read the actual exported asset. Exact position weld ignores UV seams."""
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    return topology_metrics(mesh.vertices, mesh.faces, weld=True)
