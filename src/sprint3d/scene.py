"""Assemble masked single-image generations in a shared camera frame."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def load_scene_input(manifest_path, manifest):
    root = Path(manifest_path).resolve().parent
    with Image.open(root / manifest["image"]) as source:
        image = source.convert("RGB")
    parts = {}
    for entry in manifest["parts"]:
        name = entry["id"]
        if not isinstance(name, str) or not name.strip() or name == "world" or name in parts:
            raise ValueError(f"part ID must be nonempty and unique: {name!r}")
        with Image.open(root / entry["mask"]) as source:
            mask = source.convert("L").point(lambda value: 255 if value >= 128 else 0)
        try:
            validate_mask(image, mask)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        parts[name] = mask
    if not parts:
        raise ValueError("scene requires at least one masked part")
    return image, parts


def validate_mask(image, mask):
    if mask.mode != "L" or mask.size != image.size:
        raise ValueError("expected a grayscale mask at the original image size")
    box = mask.getbbox()
    if box is None or max(box[2] - box[0], box[3] - box[1]) < 2:
        raise ValueError("mask is empty or too small")
    return box


def masked_crop(image, mask):
    left, top, right, bottom = validate_mask(image, mask)
    side = max(right - left, bottom - top)
    x = (left + right - side) // 2
    y = (top + bottom - side) // 2
    box = (x, y, x + side, y + side)
    crop = image.crop(box).convert("RGBA")
    crop.putalpha(mask.crop(box))
    return crop, box


def part_to_scene_camera(camera, box, prepared_size, scene_size, intrinsics, raw_size):
    """Map product vertices to +Z-forward scene camera coordinates, preserving their image rays."""
    side = box[2] - box[0]
    resized = min(side, 1024)
    width, height = prepared_size
    if width != height or width != int(resized * 1.1) or side < 2:
        raise ValueError("unexpected geometry from square-crop preserve preprocessing")
    focal = width / (2 * math.tan(camera["camera_angle_x"] / 2))
    local_k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    factor = side / resized
    offset = (width - resized) // 2
    raw_from_local = np.array([[factor, 0, box[0] - offset * factor],
                               [0, factor, box[1] - offset * factor], [0, 0, 1]])
    scene_from_raw = np.diag([scene_size[0] / raw_size[0], scene_size[1] / raw_size[1], 1.0])
    # MoGe reports normalized intrinsics. Coordinates here are pixel edges, with centers at i + 0.5.
    scene_k = np.diag([*scene_size, 1.0]) @ intrinsics
    ray_map = np.linalg.solve(scene_k, scene_from_raw @ raw_from_local @ local_k)
    transform = np.eye(4)
    transform[:3, :3] = ray_map @ np.diag([-1, -1, 1]) / camera["mesh_scale"]
    transform[:3, 3] = ray_map @ [0, 0, camera["distance"]]
    return transform, scene_k


def align_depth(rendered, reference, mask):
    rendered, reference, mask = np.asarray(rendered), np.asarray(reference), np.asarray(mask, dtype=bool)
    if rendered.shape != reference.shape or rendered.shape != mask.shape or rendered.ndim != 2:
        raise ValueError("rendered depth, reference depth and mask must share a two-dimensional shape")
    visible = np.isfinite(rendered) & (rendered > 0)
    matches = visible & mask & np.isfinite(reference) & (reference > 0)
    if matches.sum() < 16:
        raise ValueError("insufficient shared valid depth pixels")
    ratios = reference[matches].astype(np.float64) / rendered[matches]
    scale = float(np.median(ratios))
    return scale, {
        "depth_matches": int(matches.sum()),
        "mask_recall": float((visible & mask).sum() / mask.sum()),
        "silhouette_iou": float((visible & mask).sum() / (visible | mask).sum()),
        "median_relative_depth_error": float(np.median(np.abs(scale / ratios - 1))),
    }


class DepthRenderer:
    def __init__(self, device):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.device = device
        self.context = dr.RasterizeCudaContext(device=device)

    def __call__(self, mesh, transform, intrinsics, size):
        import torch

        width, height = size
        v = torch.as_tensor(np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3],
                            dtype=torch.float32, device=self.device)
        k = torch.as_tensor(intrinsics, dtype=v.dtype, device=self.device)
        x, y, z = (v @ k.T).unbind(dim=1)
        if not bool(torch.all(torch.isfinite(v))) or float(z.min()) <= 0:
            raise ValueError("invalid mesh or mesh intersects the inferred camera plane")
        near, far = float(z.min()) * 0.5, float(z.max()) * 2
        clip = torch.stack((2 * x / width - z, z - 2 * y / height,
                            (far + near) / (far - near) * z - 2 * near * far / (far - near), z), dim=1)
        faces = torch.as_tensor(np.asarray(mesh.faces), device=self.device, dtype=torch.int32).contiguous()
        raster, _ = self.dr.rasterize(self.context, clip[None].contiguous(), faces, (height, width), grad_db=False)
        depth, _ = self.dr.interpolate(z.reshape(1, -1, 1).contiguous(), raster, faces)
        return torch.where(raster[0, :, :, 3] > 0, depth[0, :, :, 0], float("nan")).flip(0).cpu().numpy()


def scene_depth(model, image):
    import torch

    view = image.copy()
    view.thumbnail((768, 768), Image.Resampling.LANCZOS)
    pixels = torch.as_tensor(np.array(view), dtype=torch.float32, device=model.config.device)
    with torch.inference_mode():
        output = model.moge.infer(pixels.permute(2, 0, 1) / 255)
    depth = output["depth"].detach().cpu().numpy()
    mask = output["mask"].detach().cpu().numpy()
    intrinsics = output["intrinsics"].detach().cpu().numpy()
    return np.where(mask, depth, np.nan), intrinsics


def assemble_scene(model, image, masks, output, seed, *, estimate_depth=scene_depth, render_depth=None):
    import trimesh

    from .export.glb import export_glb

    if not masks:
        raise ValueError("scene requires at least one masked part")
    if model.config.background_mode != "preserve":
        raise ValueError("scene alignment requires preserve preprocessing for masked crops")
    reference, intrinsics = estimate_depth(model, image)
    height, width = reference.shape
    if render_depth is None:
        render_depth = DepthRenderer(model.config.device)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    report = {}
    expected, nearest = {}, np.full(reference.shape, np.inf)
    owners = np.full(reference.shape, -1, dtype=np.int32)
    cv_to_gltf = np.diag([1, -1, -1, 1])
    with TemporaryDirectory(prefix="sprint3d-scene-", dir=output.parent) as directory:
        work = Path(directory)
        for index, (name, mask) in enumerate(masks.items()):
            crop, box = masked_crop(image, mask)
            input_path, mesh_path = work / f"{index}.png", work / f"{index}.glb"
            crop.save(input_path)
            crop_id = hashlib.sha256(input_path.read_bytes()).hexdigest()
            try:
                stats = model.run(input_path, mesh_path, object_id=crop_id, seed=seed, work_dir=work)["stats"]
                mesh = trimesh.load_scene(mesh_path, process=False).to_mesh()
                transform, scene_k = part_to_scene_camera(stats["camera"], box, stats["prepared_size"],
                                                          (width, height), intrinsics, image.size)
                local_depth = render_depth(mesh, transform, scene_k, (width, height))
                target = np.asarray(mask.resize((width, height), Image.Resampling.NEAREST)) > 0
                scale, metrics = align_depth(local_depth, reference, target)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"scene part {name!r}: {exc}") from exc
            transform[:3] *= scale
            transform = cv_to_gltf @ transform
            # Off-center crops introduce shear. Bake the linear map so viewers that
            # decompose node matrices into translation, rotation and scale display it correctly.
            linear = transform.copy()
            linear[:3, 3] = 0
            mesh.apply_transform(linear)
            node = np.eye(4)
            node[:3, 3] = transform[:3, 3]
            scene.add_geometry(mesh, node_name=name, geom_name=f"part_{index}", transform=node)
            closest = np.isfinite(local_depth) & (local_depth > 0) & (local_depth * scale < nearest)
            nearest[closest] = local_depth[closest] * scale
            owners[closest] = index
            expected[name] = target
            report[name] = {"crop": box, "depth_scale": scale, **metrics}
        for index, (name, target) in enumerate(expected.items()):
            report[name]["composited_mask_recall"] = float(((owners == index) & target).sum() / target.sum())
        scene.metadata["sprint3d_scene"] = {"parts": report, "seed": seed}
        staged = work / "scene.glb"
        export_glb(scene, staged, lean=False, rotation=None)
        staged.replace(output)
    return report
