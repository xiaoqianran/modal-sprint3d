"""Cloud-only CPU regression on the production dependency image.

Run from the repository: python -m modal run scripts/cloud_acceptance.py
No persistent deployment, model mount, or local numerical dependencies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("modal-sprint3d-cloud-acceptance")
BASE = "/opt/sprint3d-acceptance"
if modal.is_local():
    sys.path.insert(0, str(ROOT))
    import modal_app as production

    image = production.runtime_image.uv_pip_install("pytest>=8,<10", "modal==1.6.4")
    for directory in ("src", "tests", "scripts", "experiments", "eval", "train", "data", "env", "native", "docs", "assets"):
        image = image.add_local_dir(ROOT / directory, BASE + "/" + directory,
            ignore=["**/__pycache__", "**/*.pyc", "**/build", "**/*.pt", "**/*.safetensors", "**/*.glb", "**/.git"])
    for name in ("modal_app.py", "modal_mesh.py", "modal_wheels.py", "delivery.py", "hf_bucket.py",
                 "pyproject.toml", "README.md", "weights/sources.json", "weights/students.json"):
        if (ROOT / name).is_file():
            image = image.add_local_file(ROOT / name, BASE + "/" + name)
else:
    # The hydrated worker already has its image and source mounts. Do not
    # reconstruct the local deployment recipe inside the container.
    image = modal.Image.debian_slim()


@app.function(image=image, cpu=4, memory=16384, timeout=900, block_network=True)
def cpu_regression(baseline: bytes = b"", selection: str = "all"):
    import os
    import subprocess
    import time
    import ast
    import importlib.util
    import importlib.metadata

    env = dict(os.environ, PYTHONPATH=BASE + "/src:" + BASE, PYTHONUNBUFFERED="1")
    # Run against the mounted source tree, not the production image's package.
    started = time.monotonic()
    cwd = BASE
    if baseline:
        import io
        import tarfile
        import tempfile
        cwd = tempfile.mkdtemp(prefix="sprint3d-baseline-")
        with tarfile.open(fileobj=io.BytesIO(baseline), mode="r:gz") as archive:
            archive.extractall(cwd, filter="data")
        env["PYTHONPATH"] = cwd + "/src:" + cwd
    command = [sys.executable, "-m", "pytest", "-q", "-m", "not gpu",
               "--disable-warnings", "--tb=short", "tests"]
    if baseline:
        command[-1:] = ["tests/test_train_consistency.py::test_updates_match_original_training_code",
                        "tests/test_train_objective.py::test_texture_updates_match_original_training_code"]
    elif selection == "geometry":
        command[-1:] = ["tests/test_landscape_geometry.py", "tests/test_landscape_collection.py",
                        "tests/test_config.py", "tests/test_modal_app.py", "tests/test_preprocess_fallback.py",
                        "tests/test_autotune_policy.py", "tests/test_glb_writer.py"]
    elif selection != "all":
        raise ValueError("unknown CPU test selection")
    result = subprocess.run(command, cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=780)
    print(result.stdout, flush=True)
    upstream = {}
    try:
        spec = importlib.util.find_spec("o_voxel")
        source = Path(next(iter(spec.submodule_search_locations))) / "postprocess.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "to_glb")
        upstream["to_glb_signature"] = ast.unparse(fn.args)
    except Exception as exc:
        upstream["import_error"] = repr(exc)
    return {"exit_code": result.returncode, "seconds": time.monotonic()-started,
            "output": result.stdout, "upstream": upstream,
            "versions": {k: importlib.metadata.version(k) for k in
                         ("torch", "numpy", "scipy", "trimesh", "pytest")}}


@app.local_entrypoint()
def main(output: str = "outputs/cloud-acceptance/cpu.json", baseline_ref: str = "", selection: str = "all"):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    import subprocess
    baseline = subprocess.check_output(["git", "archive", "--format=tar.gz", baseline_ref], cwd=ROOT) if baseline_ref else b""
    receipt = cpu_regression.remote(baseline, selection)
    receipt["baseline_ref"] = baseline_ref
    receipt["selection"] = selection
    path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("CPU_RECEIPT", path, receipt["exit_code"], receipt["seconds"], flush=True)
    if receipt["exit_code"]:
        raise RuntimeError("cloud CPU regression failed; inspect receipt")
