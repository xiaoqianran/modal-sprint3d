"""Opt-in coarse occupancy repair using SciPy's standard 3D morphology.

Inspired by ComfyUI-Trellis2's sparse hole-fill nodes. Operates on the
model's actual coarse support before coarse shape conditioning. Unlike
the upstream experimental flood-fill option, it never discards components
or erodes the original surface. This is a candidate to evaluate, not a
guarantee that inferred geometry is semantically correct.
"""
from __future__ import annotations

import numpy as np

POLICIES = ("none", "fill_holes", "closing")


def repair_occupancy(occupancy, policy):
    from scipy.ndimage import binary_closing, binary_fill_holes, generate_binary_structure

    original = np.asarray(occupancy, dtype=bool)
    if original.ndim != 3 or any(n == 0 for n in original.shape):
        raise ValueError("occupancy must be a nonempty three-dimensional grid")
    if policy not in POLICIES:
        raise ValueError(f"unknown sparse_fill: {policy}")
    if policy == "none" or not original.any():
        return original.copy()
    if policy == "fill_holes":
        # Enclosed voids only. Face-connected exterior remains open.
        return binary_fill_holes(original)
    # A single local closing with a face-connected structuring element.
    # Padding protects the grid border; union preserves every input voxel.
    padded = np.pad(original, 1, constant_values=False)
    closed = binary_closing(padded, structure=generate_binary_structure(3, 1), iterations=1)
    return original | closed[1:-1, 1:-1, 1:-1]


def repair_support(coords, resolution, policy):
    """Return [batch,x,y,z] int32 coordinates and before/after counts.

    Keep ordering and tensors untouched for no-op repairs. Only the newly
    generated support is returned in the same lexicographic order as argwhere.
    """
    import torch

    if policy not in POLICIES:
        raise ValueError(f"unknown sparse_fill: {policy}")
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer Nx4 sparse coordinates")
    if type(resolution) is not int or not 1 <= resolution <= 128:
        raise ValueError("sparse repair requires a coarse grid (1..128)")
    before = int(coords.shape[0])
    report = {"policy": policy, "before": before, "after": before, "added": 0}
    if policy == "none" or not before:
        return coords.contiguous(), report
    cpu = coords.detach().cpu().numpy()
    if cpu[:, 0].min() != 0 or cpu[:, 0].max() != 0:
        raise ValueError("Sprint3D sparse repair supports a single-image batch")
    xyz = cpu[:, 1:]
    if xyz.min() < 0 or xyz.max() >= resolution:
        raise ValueError("sparse coordinates outside coarse grid")
    occupied = np.zeros((resolution,) * 3, dtype=bool)
    occupied[tuple(xyz.T)] = True
    if int(occupied.sum()) != before:
        raise ValueError("duplicate sparse coordinates")
    repaired = repair_occupancy(occupied, policy)
    added = int(repaired.sum()) - before
    if added == 0:
        return coords.contiguous(), report
    xyz = np.argwhere(repaired).astype(np.int32, copy=False)
    result = np.column_stack((np.zeros(len(xyz), dtype=np.int32), xyz))
    report.update(after=len(xyz), added=added)
    # argwhere/column_stack can produce Fortran-order arrays; as_tensor
    # preserves strides. FlexGEMM requires a row-major Nx4 buffer.
    return torch.as_tensor(np.ascontiguousarray(result), device=coords.device,
                           dtype=coords.dtype).contiguous(), report
