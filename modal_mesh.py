"""Request-scoped Modal fast paths; leave pinned Sprint3D kernels unchanged."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import time


def gpu_atlas_geometry(vertices, faces, grid_size, decimation_target, texture_size, *,
                       mesh_module, bvh_cls, remesh_divisor, fast_simplify,
                       gpu_charts, timings):
    """Same native geometry sequence, without the GPU atlas's host round trip."""
    import numpy as np
    import torch
    from sprint3d.mesh import bake
    from sprint3d.mesh.remesh import remesh
    from sprint3d.mesh.simplify import simplify

    aabb = torch.tensor(np.array(bake.AABB), dtype=torch.float32, device="cuda")
    grid = torch.tensor(np.array([grid_size] * 3), dtype=torch.int32, device="cuda")
    voxel_size = (aabb[1] - aabb[0]) / grid
    started = time.perf_counter()
    vertices, faces = vertices.cuda(), faces.cuda()
    mesh = mesh_module.CuMesh()
    mesh.init(vertices, faces)
    mesh.fill_holes(max_hole_perimeter=bake.FILL_HOLES_MAX_PERIMETER)
    vertices, faces = mesh.read()
    timings["fill_holes_s"] = round(time.perf_counter() - started, 3)

    # Preserve native synchronization boundaries until native stream behavior
    # has been verified. Only the redundant atlas transfers are removed here.
    torch.cuda.synchronize()
    started = time.perf_counter()
    bvh = bvh_cls(vertices, faces)
    torch.cuda.synchronize()
    timings["bvh_build_s"] = round(time.perf_counter() - started, 3)
    started = time.perf_counter()
    remesh_stats = {}
    center = aabb.mean(dim=0)
    scale_extent = (aabb[1] - aabb[0]).max().item()
    resolution = grid.max().item()
    mesh.init(*remesh(mesh_module.remeshing, vertices, faces, center, scale_extent,
                      resolution, bake.REMESH_BAND, bake.REMESH_PROJECT, bvh,
                      divisor=remesh_divisor, stats=remesh_stats))
    simplify(mesh, decimation_target, fast=fast_simplify)
    timings["simplify_remesh_s"] = round(time.perf_counter() - started, 3)
    timings["remesh"] = remesh_stats

    started = time.perf_counter()
    mesh.remove_degenerate_faces()
    chart_vertices, chart_faces = mesh.read()
    chart_vmap = torch.arange(chart_vertices.shape[0], dtype=torch.int64,
                              device=chart_faces.device)
    chart_faces = chart_faces.to(torch.int64)
    timings["cluster_s"] = round(time.perf_counter() - started, 3)
    timings["atlas_input_route"] = "gpu_resident"
    timings["atlas_input_bytes"] = sum(t.numel() * t.element_size()
                                      for t in (chart_vertices, chart_faces, chart_vmap))
    return {"mesh": mesh, "bvh": bvh, "vertices": vertices, "faces": faces,
            "aabb": aabb, "voxel_size": voxel_size, "grid_size": grid,
            "texture_size": texture_size, "new_vertices_gpu": chart_vertices,
            "chart_faces": chart_faces, "chart_vmap": chart_vmap}


def gpu_atlas_uv(ctx, timings):
    from sprint3d.mesh.uv_atlas import uv_phase

    # Both pinned pipeline branches synchronize the GPU phase before invoking
    # this function. The atlas itself joins its private CUDA stream.
    out = uv_phase(ctx["new_vertices_gpu"], ctx["chart_faces"], ctx["chart_vmap"],
                   ctx["texture_size"])
    timings["uv"] = out.pop("stats")
    return out


def run_side_stream(side, fn, *args, **kwargs):
    """Explicit producer -> texture -> consumer ordering."""
    import torch

    producer = torch.cuda.current_stream(side.stream.device)
    side.stream.wait_stream(producer)
    try:
        with torch.cuda.stream(side.stream):
            out = fn(*args, **kwargs)
            ready = torch.cuda.Event()
            ready.record(side.stream)
    except BaseException:
        side.stream.synchronize()
        raise
    producer.wait_event(ready)
    for name in ("feats", "coords"):
        tensor = getattr(out, name, None)
        if tensor is not None and hasattr(tensor, "record_stream"):
            tensor.record_stream(producer)
    return out


def texture_to_bytes(values):
    """Same FP32 multiply, clamp and truncation; transfer uint8 rather than FP32."""
    import torch

    scaled = values.mul(255).clamp_(0, 255)
    scaled.nan_to_num_(nan=0.0)
    return scaled.to(torch.uint8).cpu().numpy()


@contextmanager
def mesh_optimizations(*, device_atlas=True, stream_overlap=False,
                       gpu_texture_pack=False, audit=False):
    from unittest.mock import patch
    import torch
    from sprint3d.mesh import bake
    from sprint3d.runtime.streams import SideStream
    from sprint3d.runtime.timing import StageTimer

    stats = {"device_atlas": device_atlas, "stream_overlap": stream_overlap,
             "gpu_texture_pack": gpu_texture_pack, "texture_maps": 0,
             "texture_bytes_transferred": 0, "texture_reference_bytes": 0,
             "texture_audited_maps": 0, "texture_stage_stream_waits": 0}
    original_geometry = bake.geometry_gpu_phase
    original_uv = bake.geometry_uv_phase
    original_timed = StageTimer.timed
    original_pack = bake.texture_map_to_uint8

    def geometry(*args, **kwargs):
        if kwargs.get("gpu_charts") and kwargs.get("geometry") is None:
            return gpu_atlas_geometry(*args, **kwargs)
        return original_geometry(*args, **kwargs)

    def uv(ctx, timings):
        if "new_vertices_gpu" in ctx:
            return gpu_atlas_uv(ctx, timings)
        return original_uv(ctx, timings)

    def timed(timer, key, fn):
        if key not in ("tex_condition_s", "tex_rollout_s", "tex_decode_s"):
            return original_timed(timer, key, fn)
        # Keep stage wall-time measurement without fencing unrelated UV work.
        # The pinned _decode still synchronizes and joins before baking.
        stream = torch.cuda.current_stream()
        stream.synchronize()
        started = time.perf_counter()
        value = fn()
        stream.synchronize()
        timer.record(key, time.perf_counter() - started)
        stats["texture_stage_stream_waits"] += 1
        return value

    def pack(values):
        if not values.is_cuda or values.dtype != torch.float32:
            return original_pack(values)
        result = texture_to_bytes(values)
        stats["texture_maps"] += 1
        stats["texture_bytes_transferred"] += result.nbytes
        stats["texture_reference_bytes"] += values.numel() * values.element_size()
        if audit:
            import numpy as np
            reference = original_pack(values)
            if not np.array_equal(result, reference):
                raise RuntimeError("GPU texture byte conversion differs from CPU reference")
            stats["texture_audited_maps"] += 1
        return result

    with ExitStack() as stack:
        if device_atlas:
            stack.enter_context(patch.object(bake, "geometry_gpu_phase", geometry))
            stack.enter_context(patch.object(bake, "geometry_uv_phase", uv))
        if stream_overlap:
            stack.enter_context(patch.object(StageTimer, "timed", timed))
            stack.enter_context(patch.object(SideStream, "run", run_side_stream))
        if gpu_texture_pack:
            stack.enter_context(patch.object(bake, "texture_map_to_uint8", pack))
        yield stats
