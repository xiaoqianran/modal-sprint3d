"""Modal-native Sprint3D: build once, load once, generate on one GPU."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

LOCAL = Path(__file__).resolve().parent
REMOTE = "/opt/sprint3d"
ROOT = LOCAL if (LOCAL / "weights/sources.json").is_file() else Path(REMOTE)
MANIFEST = json.loads((ROOT / "weights/sources.json").read_text(encoding="utf-8"))
RELEASE = hashlib.sha256(json.dumps(MANIFEST, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
SUBPATH = f"sprint3d/{RELEASE}"
PIXAL_COMMIT = "28efad66fdcbd8174a8538d9baf71fe34fe4b6d2"
NAF_COMMIT = next(s["code"]["commit"] for s in MANIFEST["sources"] if s["name"] == "naf")
from modal_wheels import (
    GPU, GPU_ARCH, CLOUD_PYTHON, CUDA_IMAGE, FA2_WHEEL, NATTEN_WHEEL,
    NVDIFFRAST_WHEEL, COMMUNITY_WHEELS, COMMUNITY_DEFAULT, BINARY_ONLY,
    published_urls, wheel_hashes, url_hashes, TORCH_UPGRADE, TORCH_INDEX, TORCH, TRITON,
)
CPU = 8
MAX_IMAGE_BYTES = 20 * 1024 * 1024

app = modal.App("modal-sprint3d")
# A separate, ephemeral app avoids hydrating the expensive GPU image for downloads.
prepare_app = modal.App("modal-sprint3d-prepare")
model_store = modal.Volume.from_name("model-store", create_if_missing=True, version=2)
artifacts = modal.Volume.from_name("sprint3d-artifacts", create_if_missing=True, version=2)


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def weights_ready(root: Path) -> bool:
    try:
        if json.loads((root / ".ready.json").read_text(encoding="utf-8"))["release"] != RELEASE:
            return False
        return all(
            (p := root / s["local_dir"] / f["path"]).is_file() and p.stat().st_size == f["size"]
            for s in MANIFEST["sources"] for f in s["files"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


# 1. Download on CPU only, using the upstream pinned manifest and verifier.
download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub[hf_xet]==0.36.2")
    .add_local_file(ROOT / "weights/sources.json", f"{REMOTE}/weights/sources.json")
    .add_local_python_source("modal_wheels")
    .add_local_file(ROOT / "scripts/download_weights.py", f"{REMOTE}/scripts/download_weights.py")
    .add_local_file(ROOT / "scripts/verify_weights.py", f"{REMOTE}/scripts/verify_weights.py")
)


@prepare_app.function(
    image=download_image, cpu=4, memory=8192, timeout=7200, max_containers=1,
    volumes={"/data": model_store}, secrets=[modal.Secret.from_name("huggingface-secret")],
)
def prepare_weights(force: bool = False, check_only: bool = False) -> dict:
    root = Path("/data") / SUBPATH
    root.mkdir(parents=True, exist_ok=True)
    if not force and not check_only and weights_ready(root):
        return {"release": RELEASE, "path": SUBPATH, "cached": True}
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    for source in MANIFEST["sources"]:
        if source["kind"] == "huggingface":
            filename = source["files"][0]["path"]
            get_hf_file_metadata(hf_hub_url(source["repo"], filename, revision=source["revision"]))
    if check_only:
        return {"release": RELEASE, "access": "ok", "cached": weights_ready(root)}
    (root / ".ready.json").unlink(missing_ok=True)
    model_store.commit()
    # The downloader hashes each existing/new file against the pinned source.
    subprocess.run([sys.executable, f"{REMOTE}/scripts/download_weights.py", "--root", str(root)], check=True)
    subprocess.run([sys.executable, f"{REMOTE}/scripts/verify_weights.py", "--root", str(root), "--size-only"], check=True)
    model_store.commit()
    atomic_json(root / ".ready.json", {"release": RELEASE, "verified_at": time.time()})
    model_store.commit()
    return {"release": RELEASE, "path": SUBPATH, "cached": False}


# 2. Build CUDA dependencies in immutable Modal Image layers, without Conda.
# The commits match env/install.sh; preserve upstream build scripts for patched kernels.
def source_install(name: str, repo: str, commit: str, subdir: str = "") -> str:
    directory = f"/tmp/build-{name}"
    return (
        f"git clone --quiet --no-checkout https://github.com/{repo}.git {directory}"
        f" && git -C {directory} checkout --quiet {commit}"
        f" && git -C {directory} submodule update --init --recursive --quiet"
        f" && python -m pip install --no-deps --no-build-isolation {directory}/{subdir}"
        f" && rm -rf {directory}"
    )


image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python=CLOUD_PYTHON)
    .entrypoint([])
    .apt_install("git", "ca-certificates", "build-essential", "ninja-build", "libgl1", "libglib2.0-0", "libegl1")
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "TORCH_CUDA_ARCH_LIST": GPU_ARCH,
        "MAX_JOBS": "4",
        "NVCC_THREADS": "2",
    })
    .uv_pip_install(
        "setuptools>=77", "wheel",
        requirements=[str(ROOT / "env/requirements-runtime.lock")],
        extra_options="--index-strategy unsafe-best-match",
    )
    .uv_pip_install(FA2_WHEEL, extra_options="--no-deps --only-binary=:all:")
    .uv_pip_install(
        NATTEN_WHEEL, find_links="https://whl.natten.org",
        extra_options="--no-deps --only-binary=:all:",
    )
    # Test actual CUDA kernels before spending time on custom extensions.
    .run_commands(
        "python - <<'PY'\n"
        "import torch, flash_attn, natten\n"
        "assert torch.cuda.get_device_capability() == (12, 0)\n"
        "assert torch.version.cuda == '12.8' and torch._C._GLIBCXX_USE_CXX11_ABI\n"
        "q = torch.randn(1, 64, 2, 64, device='cuda', dtype=torch.bfloat16)\n"
        "out = flash_attn.flash_attn_func(q, q, q)\n"
        "assert out.shape == q.shape and torch.isfinite(out).all().item()\n"
        "cu = torch.tensor([0, 64], device='cuda', dtype=torch.int32)\n"
        "out = flash_attn.flash_attn_varlen_func(q[0], q[0], q[0], cu, cu, 64, 64)\n"
        "assert out.shape == q[0].shape and torch.isfinite(out).all().item()\n"
        "x = q.reshape(1, 8, 8, 2, 64)\n"
        "out = natten.na2d(x, x, x, kernel_size=3)\n"
        "assert out.shape == x.shape and torch.isfinite(out).all().item()\n"
        "torch.cuda.synchronize()\n"
        "print('SM120_WHEEL_CHECK_OK', torch.cuda.get_device_name(), torch.__version__, flash_attn.__version__, natten.__version__, flush=True)\n"
        "PY",
        gpu=GPU,
    )
    .uv_pip_install(NVDIFFRAST_WHEEL, extra_options="--no-deps --only-binary=:all:")
    .run_commands(
        "python - <<'PY'\n"
        "import torch, nvdiffrast.torch as dr\n"
        "ctx = dr.RasterizeCudaContext()\n"
        "pos = torch.tensor([[[-.8,-.8,0.,1.],[.8,-.8,0.,1.],[0.,.8,0.,1.]]], device='cuda')\n"
        "tri = torch.tensor([[0,1,2]], dtype=torch.int32, device='cuda')\n"
        "rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64,64])\n"
        "assert rast.shape == (1,64,64,4) and (rast[...,3] > 0).any().item()\n"
        "torch.cuda.synchronize()\n"
        "print('SM120_RASTER_WHEEL_CHECK_OK', flush=True)\n"
        "PY",
        gpu=GPU,
    )
    # Modal's Python sysconfig can name clang++ as the default linker.
    # Use the installed GCC toolchain for subsequent custom CUDA extensions.
    .env({"CC": "gcc", "CXX": "g++", "LDSHARED": "g++ -shared", "LDCXXSHARED": "g++ -shared"})
)
# SM120 Triton matmul requires the patch release paired with Torch 2.7.1.
# Keep upstream requirements-runtime.lock intact.
image = image.uv_pip_install(
    *TORCH_UPGRADE, extra_index_url=TORCH_INDEX,
    extra_options="--index-strategy unsafe-best-match --only-binary=:all:",
)
wheel_base = image
for name, repo, commit, subdir in (
    ("flexgemm", "JeffreyXiang/FlexGEMM", "6dd94a859c26ee8246888502eada3dd8ad85532e", ""),
    ("cumesh", "JeffreyXiang/CuMesh", "12289e1062f0603f2f0d0771b02e1395d247f26f", ""),
    ("o-voxel", "microsoft/TRELLIS.2", "de38fdd4082638cb4e6d2285f2e215280bd3f485", "o-voxel"),
    ("pipeline", "EasternJournalist/pipeline", "866f059d2a05cde05e4a52211ec5051fd5f276d6", ""),
    ("moge", "microsoft/MoGe", "07444410f1e33f402353b99d6ccd26bd31e469e8", ""),
):
    if COMMUNITY_DEFAULT and name in ("flexgemm", "cumesh", "o-voxel"):
        continue
    image = image.run_commands(source_install(name, repo, commit, subdir))

if COMMUNITY_DEFAULT:
    image = image.uv_pip_install(*COMMUNITY_WHEELS, extra_options=BINARY_ONLY)

image = (
    image.add_local_file(ROOT / "env/patches/utils3d-moge2-compat.patch", "/tmp/utils3d.patch", copy=True)
    .run_commands(
        "git clone --quiet https://github.com/EasternJournalist/utils3d /tmp/utils3d"
        " && git -C /tmp/utils3d checkout --quiet 9a4eb15e4021b67b12c460c7057d642626897ec8"
        " && sed -i 's/\\r$//' /tmp/utils3d.patch && git -C /tmp/utils3d apply /tmp/utils3d.patch"
        " && python -m pip install --no-deps --no-build-isolation /tmp/utils3d"
        " && rm -rf /tmp/utils3d"
    )
)
native_directory = os.environ.get("SPRINT3D_NATIVE_WHEEL_DIR") if modal.is_local() else None
if native_directory:
    directory = Path(native_directory)
    hashes = wheel_hashes(directory)
    image = (image.add_local_dir(directory, "/tmp/sprint3d-wheels", copy=True,
                                ignore=["*.json", "*.txt"])
             .run_commands(
                 "cd /tmp/sprint3d-wheels && printf '%s\\n' "
                 + " ".join(f"'{digest}  {name}'" for name, digest in sorted(hashes.items()))
                 + " | sha256sum -c - && python -m pip install --no-index --no-deps ./*.whl"
             )
             .env({"SPRINT3D_NATIVE_WHEEL_HASHES": json.dumps(hashes, sort_keys=True)}))
elif (urls := published_urls() if modal.is_local() else ()):
    image = (image.uv_pip_install(*urls, extra_options=BINARY_ONLY)
             .env({"SPRINT3D_NATIVE_WHEEL_HASHES": json.dumps(url_hashes(urls), sort_keys=True)}))
else:
    image = (image
        .add_local_dir(ROOT / "native", "/tmp/native", copy=True, ignore=["build", "**/__pycache__"])
        .run_commands("find /tmp/native -type f \\( -name '*.sh' -o -name '*.patch' \\) -exec sed -i 's/\\r$//' {} + && WORK_DIR=/tmp/native-build bash /tmp/native/build_native.sh && rm -rf /tmp/native-build /tmp/native")
    )

image = (image
    .run_commands(
        f"git clone --quiet --no-checkout https://github.com/TencentARC/Pixal3D.git {REMOTE}/third_party/Pixal3D"
        f" && git -C {REMOTE}/third_party/Pixal3D checkout --quiet {PIXAL_COMMIT}"
        f" && git -C {REMOTE}/third_party/Pixal3D submodule update --init --recursive --quiet"
        f" && rm -rf {REMOTE}/third_party/Pixal3D/.git"
    )
    .run_commands(
        f"git clone --quiet --no-checkout https://github.com/valeoai/NAF.git /opt/torch/hub/valeoai_NAF_{NAF_COMMIT}"
        f" && git -C /opt/torch/hub/valeoai_NAF_{NAF_COMMIT} checkout --quiet {NAF_COMMIT}"
        f" && rm -rf /opt/torch/hub/valeoai_NAF_{NAF_COMMIT}/.git"
    )
    .run_commands(
        "python -c \"import torch, flex_gemm, cumesh, o_voxel, nvdiffrast.torch, moge, utils3d, flash_attn, natten, fpng, sprint3d_cumesh, sprint3d_cubvh; assert torch.version.cuda == '12.8'; assert hasattr(utils3d.pt, 'depth_map_to_point_map')\"",
        gpu=GPU,
    )
    .env({
        "PYTHONPATH": f"{REMOTE}/src",
        "SPRINT3D_WEIGHTS": "/data",
        "SPRINT3D_PIXAL3D_SRC": f"{REMOTE}/third_party/Pixal3D",
        "TORCH_HOME": "/opt/torch",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    # Only these cheap runtime mounts change during ordinary inference-code edits.
    .add_local_dir(ROOT / "src/sprint3d", f"{REMOTE}/src/sprint3d", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(ROOT / "weights/sources.json", f"{REMOTE}/weights/sources.json")
    .add_local_python_source("modal_wheels")
)


def validate_job_id(job_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        raise ValueError("job_id must contain 1-80 ASCII letters, digits, underscores or hyphens")
    return job_id


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_glb(path: Path) -> None:
    with path.open("rb") as f:
        header = f.read(12)
    if len(header) != 12:
        raise ValueError("truncated GLB")
    magic, version, size = struct.unpack("<4sII", header)
    if magic != b"glTF" or version != 2 or size != path.stat().st_size or size <= 12:
        raise ValueError("invalid GLB header or length")


# 3. The model stays resident. The whole request runs inside one GPU container.
@app.cls(
    image=image, gpu=GPU, cpu=CPU, memory=65536, timeout=1800, startup_timeout=1800,
    min_containers=0, max_containers=3, scaledown_window=60, block_network=True,
    volumes={"/data": model_store.with_mount_options(sub_path=SUBPATH, read_only=True),
             "/artifacts": artifacts},
)
class Sprint3DModel:
    @modal.enter()
    def load(self):
        entered = time.perf_counter()
        self.instance_id = uuid.uuid4().hex
        self.request_index = 0
        if not weights_ready(Path("/data")):
            raise RuntimeError("weights not prepared or incomplete; run prepare_weights first")
        from sprint3d.pipeline import Sprint3D, configure_process
        from sprint3d.config import Config
        from sprint3d.weights import WeightPaths

        configure_process(threads=CPU, autotune_cache="/tmp/flexgemm-autotune.json")
        started = time.perf_counter()
        import torch
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError(f"expected SM120, got {torch.cuda.get_device_capability()}")
        self.model = Sprint3D.load(
            Config(threads=CPU, attention_fallback="fa2"), WeightPaths.from_env(offline=True),
        )
        self.load_s = time.perf_counter() - started
        if self.model.info.get("fast_attention_backend") != "flash_attn":
            raise RuntimeError("RTX PRO 6000 requires the upstream FA2 backend")
        self.enter_s = time.perf_counter() - entered
        print(f"model loaded in {self.load_s:.3f}s, enter={self.enter_s:.3f}s instance={self.instance_id}", flush=True)

    def _generate(self, image_bytes: bytes, job_id: str, seed: int) -> dict:
        from PIL import Image
        from sprint3d.pipeline import camera_record
        from io import BytesIO

        request_started = time.perf_counter()
        self.request_index += 1
        validate_job_id(job_id)
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("image must contain 1 byte to 20 MiB")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        with Image.open(BytesIO(image_bytes)) as source:
            if source.width * source.height > 16_000_000:
                raise ValueError("image exceeds 16 million pixels")
            source.verify()

        input_sha = hashlib.sha256(image_bytes).hexdigest()
        request = {"input_sha256": input_sha, "seed": seed, "release": RELEASE}
        validated = time.perf_counter()
        artifacts.reload()
        reloaded = time.perf_counter()
        dest = Path("/artifacts/jobs") / job_id
        receipt = dest / "result.json"
        if receipt.is_file():
            existing = json.loads(receipt.read_text(encoding="utf-8"))
            if existing["request"] != request:
                raise ValueError("job_id already used with a different request")
            verify_glb(dest / "output.glb")
            if sha256_file(dest / "output.glb") != existing["sha256"]:
                raise RuntimeError("existing GLB does not match its receipt")
            return existing

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Preserve alpha, normalize decoded content to PNG for the upstream pipeline.
            with Image.open(BytesIO(image_bytes)) as source:
                mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
                source.convert(mode).save(root / "input.png")
            output = root / "output.glb"
            started = time.perf_counter()
            result = self.model.run(root / "input.png", output, object_id=input_sha, seed=seed, work_dir=root)
            pipeline_done = time.perf_counter()
            verify_glb(output)
            hash_started = time.perf_counter()
            output_sha = sha256_file(output)
            hash_done = time.perf_counter()
            stats = dict(result["stats"])
            stats["glb"] = f"jobs/{job_id}/output.glb"
            report = {
                "job_id": job_id, "request": request, "path": stats["glb"],
                "size": output.stat().st_size, "sha256": output_sha,
                "timings": result["timings"], "stats": stats, "load_s": self.load_s,
                "attention": self.model.info.get("fast_attention_backend"),
                "gpu": GPU, "gpu_arch": GPU_ARCH, "python": CLOUD_PYTHON,
                "torch": TORCH, "triton": TRITON,
                "native_wheel_hashes": json.loads(os.environ.get("SPRINT3D_NATIVE_WHEEL_HASHES", "{}")),
                "pipeline_wall_s": pipeline_done - started,
                "instance_id": self.instance_id, "request_index": self.request_index,
                "enter_s": self.enter_s,
                "delivery_timings": {
                    "input_validation_sha256_s": validated - request_started,
                    "volume_reload_s": reloaded - validated,
                    "input_prepare_s": started - reloaded,
                    "glb_header_check_s": hash_started - pipeline_done,
                    "glb_sha256_s": hash_done - hash_started,
                },
            }
            copy_started = time.perf_counter()
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "input.png", dest / "input.png")
            shutil.copyfile(output, dest / "output.glb")
            camera = camera_record(result, job_id, "input.png")
            atomic_json(dest / "camera.json", camera)
            copied = time.perf_counter()
            artifacts.commit()
            committed = time.perf_counter()
            report["delivery_timings"].update(
                artifact_copy_s=copied - copy_started,
                artifact_commit_s=committed - copied,
                remote_before_receipt_s=committed - request_started,
            )
            atomic_json(receipt, report)
            artifacts.commit()
            report["delivery_timings"]["receipt_publish_s"] = time.perf_counter() - committed
            report["delivery_timings"]["remote_total_s"] = time.perf_counter() - request_started
            return report

    @modal.method()
    def generate(self, image_bytes: bytes, job_id: str, seed: int = 0) -> dict:
        return self._generate(image_bytes, job_id, seed)

    def _samples(self):
        from PIL import Image

        source = Path(os.environ["SPRINT3D_PIXAL3D_SRC"]) / "assets/images"
        samples = []
        for sample in sorted(source.glob("*.png")):
            if sample.stat().st_size > MAX_IMAGE_BYTES:
                continue
            with Image.open(sample) as source_image:
                if source_image.width * source_image.height <= 16_000_000:
                    samples.append(sample)
        if not samples:
            raise RuntimeError("no bundled Pixal3D sample within input limits")
        return samples

    def _smoke_sample(self, sample, job_id, seed):
        import trimesh

        print(f"smoke image: {sample.name}", flush=True)
        result = self._generate(sample.read_bytes(), job_id, seed)
        started = time.perf_counter()
        mesh = trimesh.load(Path("/artifacts") / result["path"], force="mesh", process=False)
        material = mesh.visual.material
        assert 0 < len(mesh.faces) <= 1_010_000
        assert material.baseColorTexture is not None and material.baseColorTexture.size == (4096, 4096)
        assert material.metallicRoughnessTexture is not None
        result["smoke"] = {"passed": True, "sample": sample.name, "faces": len(mesh.faces),
                           "texture_size": list(material.baseColorTexture.size),
                           "validation_s": time.perf_counter() - started}
        print(f"SMOKE_GLB_OK sample={sample.name} index={result['request_index']} "
              f"faces={len(mesh.faces)} e2e={result['timings']['e2e_s']:.3f}s", flush=True)
        return result

    @modal.method()
    def smoke(self, job_id: str, seed: int = 0) -> dict:
        return self._smoke_sample(self._samples()[0], job_id, seed)

    @modal.method()
    def benchmark(self, batch_id: str, same: int = 6, varied: int = 10, seed: int = 0) -> list:
        # One remote call, one model instance, fresh job IDs, no result-cache hits.
        validate_job_id(batch_id)
        if not 1 <= same <= 10 or not 0 <= varied <= 10:
            raise ValueError("same must be 1..10 and varied 0..10")
        samples = self._samples()
        distinct = samples[1:varied + 1]
        print(f"BENCHMARK instance={self.instance_id} same={same} varied={len(distinct)} "
              f"available_distinct={len(samples)-1}", flush=True)
        results = []
        for i, sample in enumerate([samples[0]] * same + distinct):
            result = self._smoke_sample(sample, f"{batch_id}_{i:02d}", seed)
            result["benchmark_group"] = "cold" if i == 0 else ("same" if i < same else "varied")
            results.append(result)
            print(json.dumps({"benchmark_index": i, "group": result["benchmark_group"],
                              "sample": sample.name, "timings": result["timings"],
                              "delivery": result["delivery_timings"]}), flush=True)
        return results


# 4. Local CLI: SDK only, no ML/CUDA packages.
def download_result(result: dict, output: str, submitted: float) -> dict:
    dest = Path(output) / result["job_id"]
    dest.mkdir(parents=True, exist_ok=True)
    temporary = dest / "output.glb.part"
    started = time.perf_counter()
    with temporary.open("wb") as f:
        for chunk in artifacts.read_file(result["path"]):
            f.write(chunk)
    downloaded = time.perf_counter()
    verify_glb(temporary)
    if sha256_file(temporary) != result["sha256"]:
        raise RuntimeError("downloaded GLB SHA-256 mismatch")
    checked = time.perf_counter()
    os.replace(temporary, dest / "output.glb")
    result["local_timings"] = {"download_s": downloaded - started,
                               "download_validation_s": checked - downloaded,
                               "submit_to_verified_s": checked - submitted}
    atomic_json(dest / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


@app.local_entrypoint()
def main(image_path: str = "", output: str = "outputs", seed: int = 0, count: int = 1,
         same: int = 0, varied: int = 0):
    if not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    model = Sprint3DModel()
    submitted = time.perf_counter()
    if same:
        if image_path or count != 1:
            raise ValueError("benchmark requires bundled samples and count=1")
        results = model.benchmark.remote(uuid.uuid4().hex, same, varied, seed)
        returned = time.perf_counter()
        for result in results:
            download_result(result, output, submitted)
        summary = {
            "same_requested": same, "varied_requested": varied,
            "same_completed": sum(r["benchmark_group"] in ("cold", "same") for r in results),
            "varied_completed": sum(r["benchmark_group"] == "varied" for r in results),
            "instance_ids": sorted({r["instance_id"] for r in results}),
            "submit_to_all_returned_s": returned - submitted,
            "download_all_s": time.perf_counter() - returned,
            "results": [{"job_id": r["job_id"], "group": r["benchmark_group"],
                         "sample": r["smoke"]["sample"], "e2e_s": r["timings"]["e2e_s"],
                         "pipeline_wall_s": r["pipeline_wall_s"],
                         "load_s": r["load_s"], "local_timings": r["local_timings"]}
                        for r in results],
        }
        atomic_json(Path(output) / "benchmark.json", summary)
        print("BENCHMARK_COMPLETE " + json.dumps(summary), flush=True)
        return
    ids = [uuid.uuid4().hex for _ in range(count)]
    if image_path:
        data = Path(image_path).read_bytes()
        calls = [model.generate.spawn(data, job_id, seed) for job_id in ids]
    else:
        calls = [model.smoke.spawn(job_id, seed) for job_id in ids]
    for call in calls:
        download_result(call.get(), output, submitted)
