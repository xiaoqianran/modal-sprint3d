import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from sprint3d.pipeline import full_frame_image
from sprint3d.scene import align_depth, assemble_scene, load_scene_input, masked_crop, part_to_scene_camera


@pytest.mark.parametrize("crop_side", (101, 1251))
def test_off_center_crop_preserves_projection(crop_side):
    box = (-11, 135, crop_side - 11, crop_side + 135)
    size = min(crop_side, 1024)
    prepared = int(size * 1.1)
    camera = {"camera_angle_x": 0.6, "mesh_scale": 1.25, "distance": 2.0}
    intrinsics = np.array([[0.8, 0, 0.48], [0, 0.9, 0.51], [0, 0, 1]])
    vertex = np.array([0.12, -0.31, 0.19, 1.0])
    transform, scene_k = part_to_scene_camera(camera, box, (prepared, prepared), (640, 500),
                                              intrinsics, (1280, 1000))
    result = scene_k @ (transform @ vertex)[:3]
    local = vertex[:3] * [-1, -1, 1] / camera["mesh_scale"] + [0, 0, camera["distance"]]
    local_px = local[:2] / local[2] * (prepared / (2 * np.tan(0.3))) + prepared / 2
    expected = ((local_px - (prepared - size) // 2) * crop_side / size + box[:2]) * 0.5
    np.testing.assert_allclose(result[:2] / result[2], expected)


def test_fit_ignores_bad_depth_and_reports_missing_support():
    rendered = np.ones((10, 10))
    rendered[0] = np.nan
    reference = np.full((10, 10), 2.5)
    reference[1] = 100
    reference[2] = 0
    scale, metrics = align_depth(rendered, reference, np.ones((10, 10), dtype=bool))
    assert scale == 2.5
    assert metrics["mask_recall"] == 0.9
    assert metrics["depth_matches"] == 80
    with pytest.raises(ValueError, match="insufficient"):
        align_depth(rendered, np.zeros_like(reference), np.ones((10, 10), dtype=bool))


def test_assemble_writes_distinct_nodes_and_keeps_output_on_failure(tmp_path):
    image = Image.new("RGB", (40, 30), "red")
    masks = {
        "tram": Image.new("L", image.size),
        "building": Image.new("L", image.size),
    }
    masks["tram"].paste(255, (3, 8, 15, 22))
    masks["building"].paste(255, (19, 0, 39, 16))
    original = trimesh.creation.box()

    def run(source, output, **kwargs):
        with Image.open(source) as crop:
            prepared = full_frame_image(crop, "test")
        original.export(output)
        return {"stats": {"prepared_size": prepared.size,
                          "camera": {"camera_angle_x": 0.6, "mesh_scale": 1.0, "distance": 2.0}}}

    def render(mesh, transform, intrinsics, size):
        return np.ones((size[1], size[0]))

    model = SimpleNamespace(config=SimpleNamespace(background_mode="preserve"), run=run)
    depth = lambda *_: (np.full((30, 40), 2.0), np.diag([0.8, 0.9, 1.0]))
    output = tmp_path / "scene.glb"
    report = assemble_scene(model, image, masks, output, 0, estimate_depth=depth, render_depth=render)
    result = trimesh.load_scene(output, process=False)
    assert set(result.graph.nodes_geometry) == set(masks)
    assert report["tram"]["composited_mask_recall"] == 1.0
    assert report["building"]["composited_mask_recall"] == 0.0
    for name, mask in masks.items():
        crop, box = masked_crop(image, mask)
        assert crop.width == crop.height
        node, geometry = result.graph[name]
        assert len(result.geometry[geometry].faces) == len(original.faces)
        assert np.count_nonzero(node[:3, :3] - np.eye(3)) == 0
    previous = output.read_bytes()
    with pytest.raises(RuntimeError, match="scene part 'tram'"):
        assemble_scene(model, image, masks, output, 1, estimate_depth=depth,
                       render_depth=lambda *_: np.full((30, 40), np.nan))
    assert output.read_bytes() == previous

def test_manifest_validation_and_cli_without_gpu(tmp_path):
    image = Image.new("RGB", (12, 10))
    image.save(tmp_path / "image.png")
    mask = Image.new("L", image.size)
    mask.paste(255, (2, 3, 5, 7))
    mask.save(tmp_path / "mask.png")
    manifest = {"image": "image.png", "parts": [{"id": "object", "mask": "mask.png"}]}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "infer_scene.py"
    result = subprocess.run([sys.executable, str(script), "--manifest", str(path), "--validate-only"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["object"] == [1, 3, 5, 7]
    manifest["parts"].append(manifest["parts"][0])
    with pytest.raises(ValueError, match="unique"):
        load_scene_input(path, manifest)
    manifest["parts"].pop()
    mask = Image.new("L", image.size)
    mask.putpixel((3, 3), 255)
    mask.save(tmp_path / "mask.png")
    with pytest.raises(ValueError, match="too small"):
        load_scene_input(path, manifest)
    with pytest.raises(ValueError, match="shape"):
        align_depth(np.ones((2, 3)), np.ones((3, 2)), np.ones((2, 3), dtype=bool))
