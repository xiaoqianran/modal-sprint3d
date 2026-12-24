"""Modal-native Sprint3D: build once, load once, generate on one GPU."""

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, fields
from tempfile import TemporaryDirectory

import modal
import delivery as delivery_service
import hf_bucket
from hf_bucket import DEFAULT_BUCKET

LOCAL = Path(__file__).resolve().parent
REMOTE = "/opt/sprint3d"
ROOT = LOCAL if (LOCAL / "weights/sources.json").is_file() else Path(REMOTE)
MANIFEST = json.loads((ROOT / "weights/sources.json").read_text(encoding="utf-8"))
RELEASE = hashlib.sha256(json.dumps(MANIFEST, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
SUBPATH = f"sprint3d/{RELEASE}"
PIXAL_COMMIT = "28efad66fdcbd8174a8538d9baf71fe34fe4b6d2"
NAF_COMMIT = next(s["code"]["commit"] for s in MANIFEST["sources"] if s["name"] == "naf")
from modal_wheels import (
    GPU, GPU_ARCH, GPU_CAPABILITY, GPU_CONFIG, GPU_PROFILE, CLOUD_PYTHON, CUDA_IMAGE, FA2_WHEEL, NATTEN_WHEEL,
    NVDIFFRAST_WHEEL, COMMUNITY_WHEELS, COMMUNITY_DEFAULT, BINARY_ONLY,
    published_urls, wheel_hashes, url_hashes, kernel_cache_key, native_key, native_wheel_image, read_manifest, TORCH_UPGRADE, TORCH_INDEX, TORCH, TRITON,
)
CPU = GPU_CONFIG["cpu"]
GPU_PROFILE_ENV = {
    "SPRINT3D_GPU_PROFILE": GPU_PROFILE,
    "SPRINT3D_GPU_CONFIG": json.dumps(GPU_CONFIG, sort_keys=True),
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
GPU_LOAD_MODES = ("gpu", "gpu_stream")
# Only the explicit emergency production rollback changes this default.
DEFAULT_MODE = os.environ.get("SPRINT3D_DEFAULT_MODE", "gpu")
if DEFAULT_MODE not in ("fast", *GPU_LOAD_MODES):
    raise ValueError("invalid production default mode")
DEFAULT_AUTOTUNE_POLICY = os.environ.get("SPRINT3D_AUTOTUNE_POLICY", "one")
if DEFAULT_AUTOTUNE_POLICY not in ("full", "one"):
    raise ValueError("invalid production autotune policy")


@dataclass(frozen=True)
class RuntimeConfig:
    """One immutable configuration per Modal parameterized container."""
    mode: str = "gpu"
    audit: bool = False
    memory_profile: bool = False
    cpu: int = CPU
    memory_mib: int = 16384
    optimize_request: bool = False
    retain_allocator: bool = True
    converted_cache: str = "off"
    aux_gpu: bool = False
    student_gpu: bool = False
    prefetch_base: bool = False
    share_naf: bool = False
    device_atlas: bool = False
    stream_overlap: bool = False
    gpu_texture_pack: bool = False
    stream_direct: bool = False
    autotune_policy: str = DEFAULT_AUTOTUNE_POLICY
    model_quality: str = "student"

    def __post_init__(self):
        if self.model_quality not in ("student", "structure_teacher", "shape_teacher", "teacher"):
            raise ValueError("unknown model_quality")
        if self.autotune_policy not in ("full", "one"):
            raise ValueError("autotune_policy must be full or one")
        if self.mode not in ("fast", *GPU_LOAD_MODES):
            raise ValueError(f"unknown load mode: {self.mode}")
        if (self.cpu, self.memory_mib) not in ((4, 16384), (2, 8192)):
            raise ValueError("only 4H16G and experimental 2H8G are supported")
        if self.cpu == 2 and self.mode == "fast":
            raise ValueError("2H8G requires GPU loading")
        if self.converted_cache not in ("off", "read", "build"):
            raise ValueError("converted cache must be off, read or build")
        if self.converted_cache == "build" and self.mode != "fast":
            raise ValueError("converted cache build requires CPU-reference loading")
        if self.converted_cache == "read" and self.mode not in GPU_LOAD_MODES:
            raise ValueError("converted cache read requires GPU loading")
        if self.mode == "fast" and (self.aux_gpu or self.student_gpu or self.share_naf or self.optimize_request):
            raise ValueError("GPU optimizations require a GPU loader")
        if (self.device_atlas or self.stream_overlap or self.gpu_texture_pack) and not self.optimize_request:
            raise ValueError("mesh optimizations require optimized request")
        if self.stream_direct and self.mode != "gpu_stream":
            raise ValueError("direct streaming requires gpu_stream")
        if self.prefetch_base and (self.mode != "gpu" or self.audit or self.converted_cache != "off"):
            raise ValueError("base prefetch requires gpu, no audit and converted cache off")

    def parameters(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def experiment(self):
        return {key: getattr(self, key) for key in ("mode", "audit", "memory_profile", "cpu", "memory_mib")}

    def policy(self):
        experiment = self.experiment()
        return {key: value for key, value in self.parameters().items() if key not in experiment}

    @classmethod
    def from_instance(cls, instance):
        return cls(**{field.name: getattr(instance, field.name) for field in fields(cls)})


def bind_runtime(model_class, runtime):
    """Bind one canonical parameter set; resource overrides only for 2H8G."""
    if (runtime.cpu, runtime.memory_mib) != (CPU, 16384):
        model_class = model_class.with_options(cpu=runtime.cpu, memory=runtime.memory_mib)
    return model_class(**runtime.parameters())


# Only promote an immutable seed after exact-runtime cross-container validation.
KERNEL_CACHE_SEED = {'key': '4d47fc6c92c29fb60b8e96cc252b136ff488c5e245605ae0da0f46ceb2e64ea9', 'sha256': '269f71d9052dbdf4f04e8d7c957f95e0923e0ed562869d5585c23c77dd9a9ba1'}
CACHE_NAMES = ("sprint3d-triton", "sprint3d-cuda", "flexgemm-autotune.json")

APP_NAME = os.environ.get("SPRINT3D_APP_NAME", "modal-sprint3d")
TRIAL_MAX_CONTAINERS = int(os.environ.get("SPRINT3D_TRIAL_MAX_CONTAINERS", "1")) if APP_NAME.startswith("modal-sprint3d-trial-") else 1
if not 1 <= TRIAL_MAX_CONTAINERS <= 4:
    raise ValueError("trial max containers must be in 1..4")
app = modal.App(APP_NAME)
HF_BUCKET = os.environ.get("SPRINT3D_HF_BUCKET", DEFAULT_BUCKET)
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
    .env(GPU_PROFILE_ENV)
    .add_local_file(ROOT / "weights/sources.json", f"{REMOTE}/weights/sources.json")
    .add_local_python_source("modal_wheels", "delivery", "hf_bucket")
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
        "MAX_JOBS": "4",
        "NVCC_THREADS": "2",
    })
    .uv_pip_install(
        "setuptools>=77", "wheel",
        requirements=[str(ROOT / "env/requirements-runtime.lock")],
        extra_options="--index-strategy unsafe-best-match",
    )
    .uv_pip_install(FA2_WHEEL, extra_options="--no-deps --only-binary=:all:")
    .uv_pip_install(NATTEN_WHEEL, extra_options="--no-deps --only-binary=:all:")
    .uv_pip_install(NVDIFFRAST_WHEEL, extra_options="--no-deps --only-binary=:all:")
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
for name, repo, commit in (
    ("pipeline", "EasternJournalist/pipeline", "866f059d2a05cde05e4a52211ec5051fd5f276d6"),
    ("moge", "microsoft/MoGe", "07444410f1e33f402353b99d6ccd26bd31e469e8"),
):
    image = image.run_commands(source_install(name, repo, commit))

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
)

# Shared parent image: no GPU name, compute capability, GPU checks or native binaries.
common_image = image
image = common_image.env({
    "TORCH_CUDA_ARCH_LIST": GPU_ARCH,
    "SPRINT3D_GPU_PROFILE": GPU_PROFILE,
    "SPRINT3D_GPU_CONFIG": json.dumps(GPU_CONFIG, sort_keys=True),
})
if not COMMUNITY_DEFAULT:
    for name, repo, commit, subdir in (
        ("flexgemm", "JeffreyXiang/FlexGEMM", "6dd94a859c26ee8246888502eada3dd8ad85532e", ""),
        ("cumesh", "JeffreyXiang/CuMesh", "12289e1062f0603f2f0d0771b02e1395d247f26f", ""),
        ("o-voxel", "microsoft/TRELLIS.2", "de38fdd4082638cb4e6d2285f2e215280bd3f485", "o-voxel"),
    ):
        image = image.run_commands(source_install(name, repo, commit, subdir))
wheel_base = image
native_directory = os.environ.get("SPRINT3D_NATIVE_WHEEL_DIR") if modal.is_local() else None
if native_directory:
    directory = Path(native_directory)
    hashes = read_manifest(directory, native_key())["sha256"]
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
    # Keep the two exact wheel files in the immutable image rather than throwing
    # away pip's build artifacts. modal_wheels build reuses these same layers.
    image = native_wheel_image(wheel_base).run_commands(
        "python - <<'PY'\n"
        "import hashlib, json; from pathlib import Path\n"
        "wheels = sorted(Path('/opt/wheels').glob('*/*.whl'))\n"
        "assert len(wheels) == 2\n"
        "hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in wheels}\n"
        "Path('/opt/wheels/sha256.json').write_text(json.dumps(hashes, sort_keys=True))\n"
        "PY"
    )


def installed_native_hashes():
    locked = os.environ.get("SPRINT3D_NATIVE_WHEEL_HASHES")
    if locked:
        return json.loads(locked)
    path = Path("/opt/wheels/sha256.json")
    return json.loads(path.read_text()) if path.is_file() else {}


def selected_kernel_seed() -> dict:
    if (not modal.is_local() or native_directory or not published_urls()
            or os.environ.get("SPRINT3D_DISABLE_KERNEL_CACHE") == "1" or not KERNEL_CACHE_SEED):
        return {}
    key = kernel_cache_key()
    trial_sha = os.environ.get("SPRINT3D_TRIAL_KERNEL_SEED_SHA", "")
    if trial_sha:
        if not APP_NAME.startswith("modal-sprint3d-trial-") or not re.fullmatch(r"[a-f0-9]{64}", trial_sha):
            raise ValueError("invalid trial kernel seed override")
        return {"key": key, "sha256": trial_sha}
    if KERNEL_CACHE_SEED.get("key") != key:
        return {}
    return KERNEL_CACHE_SEED


image = (image
    # Test actual CUDA kernels against the final production dependency versions.
    .run_commands(
        "python - <<'PY'\n"
        "import torch, flash_attn, natten\n"
        f"assert torch.cuda.get_device_capability() == {GPU_CAPABILITY!r}\n"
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
        "print('GPU_WHEEL_CHECK_OK', torch.cuda.get_device_name(), torch.__version__, flash_attn.__version__, natten.__version__, flush=True)\n"
        "PY",
        gpu=GPU,
    )
    .run_commands(
        "python - <<'PY'\n"
        "import torch, nvdiffrast.torch as dr\n"
        "ctx = dr.RasterizeCudaContext()\n"
        "pos = torch.tensor([[[-.8,-.8,0.,1.],[.8,-.8,0.,1.],[0.,.8,0.,1.]]], device='cuda')\n"
        "tri = torch.tensor([[0,1,2]], dtype=torch.int32, device='cuda')\n"
        "rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64,64])\n"
        "assert rast.shape == (1,64,64,4) and (rast[...,3] > 0).any().item()\n"
        "torch.cuda.synchronize()\n"
        "print('GPU_RASTER_WHEEL_CHECK_OK', flush=True)\n"
        "PY",
        gpu=GPU,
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
        "SPRINT3D_KERNEL_CACHE_SEED": json.dumps(selected_kernel_seed(), sort_keys=True),
    })
)
# Reuse this exact dependency image for isolated cloud acceptance tests.
runtime_image = image
image = (runtime_image
    # Only these cheap runtime mounts change during ordinary inference-code edits.
    .add_local_dir(ROOT / "src/sprint3d", f"{REMOTE}/src/sprint3d", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(ROOT / "weights/sources.json", f"{REMOTE}/weights/sources.json")
    .add_local_python_source("modal_wheels", "modal_mesh", "delivery", "hf_bucket")
)


def validate_job_id(job_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        raise ValueError("job_id must contain 1-80 ASCII letters, digits, underscores or hyphens")
    return job_id


def runtime_source_sha256() -> str:
    """Fingerprint the actual uploaded adapter, independent of checkout newlines."""
    digest = hashlib.sha256()
    for source in (Path(__file__), Path(delivery_service.__file__), Path(hf_bucket.__file__)):
        digest.update(source.name.encode("utf-8") + b"\0")
        digest.update(source.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_glb_header(header: bytes, actual_size: int) -> None:
    if len(header) != 12:
        raise ValueError("truncated GLB")
    magic, version, size = struct.unpack("<4sII", header)
    if magic != b"glTF" or version != 2 or size != actual_size or size <= 12:
        raise ValueError("invalid GLB header or length")


def verify_glb(path: Path) -> None:
    with path.open("rb") as f:
        verify_glb_header(f.read(12), os.fstat(f.fileno()).st_size)


def inspect_glb(path: Path) -> tuple[int, str]:
    """Validate the header, length and SHA-256 in one sequential read."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        header = f.read(12)
        verify_glb_header(header, size)
        digest.update(header)
        actual = len(header)
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
            actual += len(block)
        if actual != size:
            raise RuntimeError("GLB changed during integrity verification")
    return size, digest.hexdigest()


def validate_smoke_glb(path: Path, sample: str) -> dict:
    """Run the existing mesh/PBR smoke check before publication."""
    import trimesh

    started = time.perf_counter()
    mesh = trimesh.load(path, force="mesh", process=False)
    material = mesh.visual.material
    if not 0 < len(mesh.faces) <= 1_010_000:
        raise RuntimeError("GLB face count outside the accepted range")
    if material.baseColorTexture is None or material.baseColorTexture.size != (4096, 4096):
        raise RuntimeError("GLB base color texture is not 4096x4096")
    if material.metallicRoughnessTexture is None:
        raise RuntimeError("GLB is missing its metallic-roughness texture")
    return {"passed": True, "sample": sample, "faces": len(mesh.faces),
            "texture_size": list(material.baseColorTexture.size),
            "validation_s": time.perf_counter() - started}


def existing_job(dest: Path, request: dict):
    """Never overwrite a published or ambiguous partial job."""
    receipt = dest / "result.json"
    if not receipt.is_file():
        if dest.exists():
            raise RuntimeError(f"incomplete existing job {dest.name}; preserve it for recovery")
        return None
    result = json.loads(receipt.read_text(encoding="utf-8"))
    if result["request"] != request:
        raise ValueError("job_id already used with a different request")
    if result["job_id"] != dest.name or result["path"] != f"jobs/{dest.name}/output.glb":
        raise RuntimeError("existing job receipt path mismatch")
    size, digest = inspect_glb(dest / "output.glb")
    if (size, digest) != (result["size"], result["sha256"]):
        raise RuntimeError("existing GLB does not match its receipt")
    if result.get("delivery_version") == 2:
        if (dest / "input.png").stat().st_size != result["normalized_input_size"]:
            raise RuntimeError("existing input does not match its receipt")
        camera = json.loads((dest / "camera.json").read_text(encoding="utf-8"))
        if (camera["object_id"] != dest.name or camera["image"] != "input.png"
                or camera["camera"] != result["stats"]["camera"]
                or camera["prepared_size"] != result["stats"]["prepared_size"]):
            raise RuntimeError("existing camera metadata does not match its receipt")
    return result


def publish_job(stage: Path, dest: Path, report: dict) -> None:
    """Promote a closed, verified directory on the same Volume filesystem."""
    if dest.exists():
        raise RuntimeError(f"refusing to replace existing job {dest.name}")
    if report.get("delivery_intent") is not None:
        # Part of the same unpublished job directory and Volume commit.
        intent = delivery_service.validate_intent(report["delivery_intent"], dest.name)
        atomic_json(stage / delivery_service.INTENT, intent)
    atomic_json(stage / "result.json", report)
    # Not a distributed lock/transaction: callers must serialize equal job IDs.
    os.rename(stage, dest)


@contextmanager
def artifact_stage(stage: Path):
    """Only clean incomplete private scratch; preserve complete receipts for retry."""
    if (stage / "result.json").exists():
        raise RuntimeError(f"verified staging for {stage.name} requires recovery")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        yield stage
    finally:
        if stage.exists() and not (stage / "result.json").exists():
            shutil.rmtree(stage)


def plain_png(data: bytes) -> bool:
    """Fast path for already-normalized, metadata-free 8-bit RGB/RGBA PNGs.

    Pillow verifies the source separately; this only checks the representation.
    Reject ancillary chunks, animation, interlacing and trailing data so the
    fast path cannot preserve metadata discarded by the normalizing encoder.
    """
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    header = False
    pixels = False
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + size
        if end > len(data):
            return False
        if kind == b"IHDR":
            if header or offset != 8 or size != 13:
                return False
            width, height, depth, color, compression, filter_type, interlace = struct.unpack_from(
                ">IIBBBBB", data, offset + 8)
            if not width or not height or depth != 8 or color not in (2, 6) or (compression, filter_type, interlace) != (0, 0, 0):
                return False
            header = True
        elif kind == b"IDAT":
            if not header:
                return False
            pixels = True
        elif kind == b"IEND":
            return header and pixels and size == 0 and end == len(data)
        else:
            return False
        offset = end
    return False


def unpack_kernel_seed(archive: Path, target: Path, expected_sha: str, names=CACHE_NAMES) -> None:
    """Restore a pinned immutable archive into private local paths, never shared writes."""
    import tarfile
    from pathlib import PurePosixPath

    if archive.stat().st_size > 256 * 1024**2 or sha256_file(archive) != expected_sha:
        raise RuntimeError("kernel seed checksum or size mismatch")
    target.mkdir(parents=True, exist_ok=True)
    installed = []
    with TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        try:
            def selected_members(entries):
                expanded = 0
                seen = set()
                for member in entries:
                    path = PurePosixPath(member.name)
                    if (path.is_absolute() or not path.parts or ".." in path.parts
                            or path.parts[0] not in CACHE_NAMES or not (member.isfile() or member.isdir())):
                        raise RuntimeError("unsafe kernel seed entry")
                    if member.name in seen:
                        raise RuntimeError("duplicate kernel seed entry")
                    seen.add(member.name)
                    expanded += member.size
                    if len(seen) > 50_000 or expanded > 1024**3:
                        raise RuntimeError("kernel seed expansion exceeds limits")
                    if path.parts[0] in names:
                        yield member

            # Validate and extract in archive order: collecting members first rewinds gzip.
            with tarfile.open(archive, "r:gz") as f:
                f.extractall(stage, members=selected_members(f), filter="data")
            for name in names:
                source = stage / name
                if not source.exists() or (target / name).exists():
                    raise RuntimeError("missing cache entry or nonempty target")
                if name == "flexgemm-autotune.json":
                    if not isinstance(json.loads(source.read_text(encoding="utf-8")), dict):
                        raise RuntimeError("invalid FlexGEMM cache")
                elif not source.is_dir() or not any(source.iterdir()):
                    raise RuntimeError("empty kernel cache directory")
            for name in names:
                os.replace(stage / name, target / name)
                installed.append(target / name)
        except BaseException:
            for path in installed:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            raise


def restore_kernel_seed() -> dict:
    started = time.perf_counter()
    os.environ["TRITON_CACHE_DIR"] = "/tmp/sprint3d-triton"
    os.environ["CUDA_CACHE_PATH"] = "/tmp/sprint3d-cuda"
    seed = json.loads(os.environ.get("SPRINT3D_KERNEL_CACHE_SEED", "{}"))
    if not seed:
        return {"status": "disabled", "restore_s": 0.0}
    try:
        key, sha = seed["key"], seed["sha256"]
        if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in (key, sha)):
            raise ValueError("invalid kernel seed reference")
        artifacts.reload()
        archive = Path("/artifacts/kernel-cache") / key / f"{sha}.tar.gz"
        names = tuple(seed.get("names", CACHE_NAMES))
        if not names or len(set(names)) != len(names) or any(n not in CACHE_NAMES for n in names):
            raise ValueError("invalid cache selection")
        unpack_kernel_seed(archive, Path("/tmp"), sha, names)
        status = {"status": "restored", "key": key, "sha256": sha, "names": names}
    except Exception as error:
        # Fail open: a stale/missing cache cannot block normal inference.
        status = {"status": "fallback", "reason": f"{type(error).__name__}: {error}"}
    status["restore_s"] = time.perf_counter() - started
    print("KERNEL_CACHE " + json.dumps(status), flush=True)
    return status


def memory_sample():
    """Linux process and cgroup observations; missing metrics are omitted, never zeroed."""
    result = {}
    try:
        import resource
        result["rss_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"):
                result[key + "_bytes"] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("Pss", "Private_Dirty", "Private_Clean"):
                result[key + "_bytes"] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    # gVisor may not expose cgroups. The runner also exports Modal's native metrics.
    root = Path("/sys/fs/cgroup")
    candidates = [root, root / "memory"]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controller, relative = line.split(":", 2)
            if not controller or "memory" in controller.split(","):
                candidates.insert(0, (root / "memory" if controller else root) / relative.lstrip("/"))
    except (OSError, ValueError):
        pass
    for path in candidates:
        for key, names in (("cgroup_current_bytes", ("memory.current", "memory.usage_in_bytes")),
                           ("cgroup_peak_bytes", ("memory.peak", "memory.max_usage_in_bytes")),
                           ("cgroup_limit_bytes", ("memory.max", "memory.limit_in_bytes"))):
            if key in result:
                continue
            for name in names:
                try:
                    value = (path / name).read_text().strip()
                    result[key] = int(value) if value.isdigit() else value
                    break
                except OSError:
                    pass
        if "cgroup_events" not in result:
            try:
                result["cgroup_events"] = {k: int(v) for k, v in
                    (line.split() for line in (path / "memory.events").read_text().splitlines())}
            except (OSError, ValueError):
                pass
    return result


def apply_meta_lora(model, rank=256, alpha=256.0, dropout=0.0, init=True):
    """Create only LoRA structure: the pinned release overwrites every adapter weight."""
    from sprint3d.students.lora import LoRALinear, lora_target_names

    adapters = []
    for name in lora_target_names(model):
        base = model.get_submodule(name)
        parent_name, leaf = name.rsplit(".", 1)
        wrapped = LoRALinear(base, rank, alpha, dropout, device="meta", init=False)
        setattr(model.get_submodule(parent_name), leaf, wrapped)
        adapters.append(wrapped)
    return adapters


def bind_gpu_lora_state(model, state):
    """Assign GPU-resident student tensors without random initialization or a second copy."""
    import torch
    from sprint3d.students.lora import lora_parameter_names

    params = dict(model.named_parameters())
    names = set(lora_parameter_names(model))
    if names != set(state):
        raise ValueError("student tensor keys differ from the LoRA parameter set")
    if not names:
        raise ValueError("student has no LoRA parameters")
    plans = []
    for name in sorted(names):
        target, source = params[name], state[name]
        parent_name, leaf = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        wrapper = model.get_submodule(parent_name.rsplit(".", 1)[0])
        device = wrapper.base.weight.device
        if (not target.is_meta or device.type != "cuda" or source.device != device
                or source.shape != target.shape or source.dtype != target.dtype):
            raise ValueError(f"student tensor device, shape or dtype mismatch: {name}")
        plans.append((parent, leaf, target, source))
    with torch.no_grad():
        for parent, leaf, target, source in plans:
            # Use independent allocations, like the original LoRA constructor.
            value = torch.empty_strided(target.shape, target.stride(),
                                        dtype=target.dtype, device=source.device)
            value.copy_(source)
            setattr(parent, leaf, torch.nn.Parameter(value, requires_grad=target.requires_grad))
    if any(param.is_meta for name, param in model.named_parameters() if name in names):
        raise RuntimeError("unmaterialized student parameter")
    return len(plans)


def load_moge_gpu(model_name, device):
    """Use the pinned MoGe2 architecture and exact CPU-reference tensor layout."""
    import torch
    from unittest.mock import patch
    from moge.model.v2 import MoGeModel

    checkpoint = torch.load(model_name, map_location=device, weights_only=True)
    linspace = torch.linspace

    def cpu_linspace(*args, **kwargs):
        kwargs.setdefault("device", "cpu")
        return linspace(*args, **kwargs)

    with patch.object(torch, "linspace", cpu_linspace), torch.device("meta"):
        model = MoGeModel(**checkpoint["model_config"])
    expected = model.state_dict()
    source = checkpoint["model"]
    if set(source) != set(expected) or any(name not in expected for name, _ in model.named_buffers()):
        raise ValueError("MoGe checkpoint is not a complete persistent state")
    if (len(list(model.named_parameters(remove_duplicate=False))) != len(list(model.named_parameters()))
            or len(list(model.named_buffers(remove_duplicate=False))) != len(list(model.named_buffers()))):
        raise ValueError("MoGe tied tensors require original loader")
    with torch.no_grad():
        for name, target in expected.items():
            value = source[name]
            if value.shape != target.shape or value.device != torch.device(device):
                raise ValueError(f"MoGe tensor shape/device differs: {name}")
            materialized = torch.empty_strided(target.shape, target.stride(),
                                               dtype=target.dtype, device=device)
            materialized.copy_(value)
            source[name] = materialized
    model.load_state_dict(source, strict=True, assign=True)
    assert_materialized(model)
    return model.eval()


class CheckpointPrefetch:
    """At most one next checkpoint in flight, on a separate CUDA stream."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="weight-prefetch")
        self.path = None
        self.future = None
        self.hits = 0
        self.skipped = 0

    @staticmethod
    def _read(path):
        import torch
        from safetensors.torch import load_file

        with torch.cuda.device(0):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                result = load_file(str(path), device="cuda:0")
            stream.synchronize()
            return result

    def _advance(self):
        import torch

        self.path = next(self.paths, None)
        self.future = None
        if self.path is not None:
            free, _ = torch.cuda.mem_get_info()
            if free >= self.path.stat().st_size + 16 * 2**30:
                self.future = self.pool.submit(self._read, self.path)
            else:
                self.skipped += 1

    def take(self, path):
        import torch

        if path.resolve() != self.path:
            raise ValueError(f"checkpoint order differs from pinned pipeline: {path}")
        if self.future is None:
            from safetensors.torch import load_file
            raw = load_file(str(path), device="cuda:0")
        else:
            raw = self.future.result()
            self.hits += 1
            stream = torch.cuda.current_stream()
            for tensor in raw.values():
                tensor.record_stream(stream)
        self._advance()
        return raw

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.future = None


def load_profiled_model(config, weights, runtime):
    """Measure upstream loading; experimental accelerations are scoped to startup."""
    from contextlib import ExitStack
    from functools import wraps
    from unittest.mock import patch

    import torch
    from sprint3d.pipeline import Sprint3D

    mode = runtime.mode
    if mode not in ("baseline", "shared", "fast", *GPU_LOAD_MODES):
        raise ValueError(f"unknown load mode {mode}")
    if runtime.converted_cache == "build" and mode != "fast":
        raise ValueError("cache build requires CPU-reference Meta loading")
    started = time.perf_counter()
    weights.apply_environment()
    source = str(weights.source_dir())
    if source not in sys.path:
        sys.path.insert(0, source)
    cache_path = os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH")
    import flex_gemm
    import inference
    if cache_path:
        os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = cache_path
    else:
        os.environ.pop("FLEX_GEMM_AUTOTUNE_CACHE_PATH", None)
    from pixal3d import models
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DINOv3ViTModel, DinoV3ProjFeatureExtractor
    from sprint3d import auxiliary
    from sprint3d.students import load as student_load, fold as student_fold, lora as student_lora
    from sprint3d.stages import conditioning

    events = []
    shared = {}
    bootstrap_s = time.perf_counter() - started
    original_base = models.from_pretrained
    original_dino = DINOv3ViTModel.from_pretrained
    original_students = student_load.load_release
    original_equal = conditioning._state_dicts_equal
    original_moge = inference.load_moge_model
    gpu_aux = mode in GPU_LOAD_MODES and runtime.aux_gpu
    gpu_students = mode in GPU_LOAD_MODES and runtime.student_gpu
    prefetch = None
    naf_models = {}

    def record(stage, label, tick, **details):
        event = {"stage": stage, "label": label, "seconds": time.perf_counter() - tick, **details}
        if runtime.memory_profile:
            event["memory"] = memory_sample()
        events.append(event)
        print("LOAD_STAGE " + json.dumps(event), flush=True)

    def timed(stage, fn):
        @wraps(fn)
        def run(*args, **kwargs):
            tick = time.perf_counter()
            result = fn(*args, **kwargs)
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            record(stage, getattr(fn, "__name__", stage), tick)
            return result
        return run

    def base(path, **kwargs):
        tick = time.perf_counter()
        if mode == "fast" or mode in GPU_LOAD_MODES:
            try:
                model = load_exact_meta_model(models, path, kwargs, mode=mode, audit=runtime.audit,
                                              prefetch=prefetch, converted_cache=runtime.converted_cache,
                                              stream_direct=runtime.stream_direct)
            except (ValueError, RuntimeError, TypeError, NotImplementedError, OSError) as error:
                if mode in GPU_LOAD_MODES or runtime.converted_cache == "build" or isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                record("meta_rejected", Path(path).name, tick, reason=str(error)[:240])
            else:
                if prefetch is not None:
                    torch.cuda.current_stream().synchronize()
                else:
                    torch.cuda.synchronize()
                route = "meta_assign" if mode == "fast" else mode
                cache_status = getattr(model, "_modal_checkpoint_cache", "off")
                if hasattr(model, "_modal_checkpoint_cache"):
                    del model._modal_checkpoint_cache
                transfer = model._modal_checkpoint_transfer
                del model._modal_checkpoint_transfer
                cache_info = model._modal_checkpoint_cache_info
                del model._modal_checkpoint_cache_info
                record("base", Path(path).name, tick, route=route, converted_cache=cache_status,
                       cache=cache_info, transfer=transfer,
                       audited_tensors=len(model.state_dict()) if runtime.audit and mode in GPU_LOAD_MODES else 0)
                return model
        model = original_base(path, **kwargs)
        record("base", Path(path).name, tick, route="upstream")
        return model

    def dino(cls, *args, **kwargs):
        tick = time.perf_counter()
        # The pinned local encoder has one immutable model path and no loading overrides.
        eligible = (mode != "baseline" and len(args) == 1 and not kwargs
                    and Path(str(args[0])).resolve() == (weights.root_dir() / "dinov3").resolve())
        key = str(args[0]) if eligible else None
        hit = key is not None and key in shared
        route = "shared" if hit else "upstream"
        if hit:
            model = shared[key]
        elif eligible and gpu_aux:
            model, route = transformers_gpu_load(original_dino, args, kwargs)
        else:
            model = original_dino(*args, **kwargs)
        if eligible and not hit:
            model.eval().requires_grad_(False)
            shared[key] = model
        record("dinov3", str(args[0]) if args else "encoder", tick, reused=hit, route=route)
        return model

    def transformers_gpu_load(loader, args, kwargs):
        try:
            loaded = loader(*args, **kwargs, device_map={"": 0})
            assert_materialized(loaded)
            if any(p.device.type != "cuda" for p in loaded.parameters()):
                raise ValueError("direct auxiliary loader left CPU parameters")
            return loaded, "gpu"
        except (ValueError, RuntimeError, TypeError, NotImplementedError, ImportError) as error:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            print("AUX_GPU_FALLBACK", type(error).__name__, str(error)[:200], flush=True)
        loaded = None
        return loader(*args, **kwargs), "upstream_fallback"

    def moge(device="cuda", model_name=None):
        tick = time.perf_counter()
        route = "upstream"
        local = weights.root_dir() / "moge2" / "model.pt"
        model = None
        if gpu_aux and model_name is not None and Path(model_name).resolve() == local.resolve():
            try:
                target = torch.device(device)
                if target.type != "cuda":
                    raise ValueError("MoGe direct load requires CUDA")
                model = load_moge_gpu(model_name, f"cuda:{target.index if target.index is not None else 0}")
                route = "gpu_meta_assign"
            except (ValueError, RuntimeError, TypeError, NotImplementedError, KeyError, AttributeError) as error:
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                route = "upstream_fallback"
                print("MOGE_GPU_FALLBACK", type(error).__name__, str(error)[:200], flush=True)
        if model is None:
            model = original_moge(device=device, model_name=model_name) if model_name is not None else original_moge(device=device)
        torch.cuda.synchronize()
        record("moge", "load_moge_model", tick, route=route)
        return model

    def read_students(directory, names=student_load.STUDENTS, verify_sha256=False, device="cpu", keys=None):
        tick = time.perf_counter()
        target = torch.device(config.device)
        if target.type != "cuda":
            raise ValueError("GPU student loader requires CUDA")
        index = target.index if target.index is not None else torch.cuda.current_device()
        state = original_students(directory, names, verify_sha256=verify_sha256,
                                  device=f"cuda:{index}", keys=keys)
        torch.cuda.synchronize()
        record("students_read", "load_release", tick, route="gpu",
               adapters=len(state), tensors=sum(len(v.state) for v in state.values()))
        if runtime.audit:
            from safetensors import safe_open
            audit_started = time.perf_counter()
            audited = 0
            for student in state.values():
                with safe_open(student.source, framework="pt", device="cpu") as handle:
                    if set(handle.keys()) != set(student.state):
                        raise RuntimeError("student checkpoint keys differ")
                    for name, value in student.state.items():
                        reference = handle.get_tensor(name)
                        if value.shape != reference.shape or value.dtype != reference.dtype:
                            raise RuntimeError(f"student checkpoint layout mismatch: {name}")
                        a = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
                        b = reference.contiguous().reshape(-1).view(torch.uint8)
                        if not torch.equal(a, b):
                            raise RuntimeError(f"student checkpoint bytes differ: {name}")
                        audited += 1
            record("students_audit", "load_release", audit_started, tensors=audited)
        return state

    def bind_students(model, state):
        tick = time.perf_counter()
        count = bind_gpu_lora_state(model, state)
        if runtime.audit:
            params = dict(model.named_parameters())
            for name, source in state.items():
                a = params[name].detach().contiguous().reshape(-1).view(torch.uint8)
                b = source.detach().contiguous().reshape(-1).view(torch.uint8)
                if not torch.equal(a, b):
                    raise RuntimeError(f"bound student tensor bytes differ: {name}")
        record("students_bind", type(model).__name__, tick, route="gpu_assign", tensors=count,
               audited_tensors=count if runtime.audit else 0)
        return count

    def same_weights(left, right):
        return left is right or original_equal(left, right)

    with ExitStack() as stack:
        if mode == "gpu" and runtime.prefetch_base and not runtime.audit and runtime.converted_cache == "off":
            root = Path(weights.model_dir())
            args = json.loads((root / "pipeline.json").read_text(encoding="utf-8"))["args"]
            names = inference.Pixal3DImageTo3DPipeline.model_names_to_load
            paths = [Path(str(root / value) + ".safetensors").resolve() for name, value in args["models"].items()
                     if name in names]
            if len(paths) != 7 or not all(path.is_file() and path.is_relative_to(root.resolve()) for path in paths):
                raise ValueError("prefetch requires the seven pinned local checkpoints")
            prefetch = CheckpointPrefetch(paths)
            stack.callback(prefetch.close)
            prefetch._advance()
        if gpu_aux:
            from transformers import AutoModelForImageSegmentation
            original_rembg = AutoModelForImageSegmentation.from_pretrained

            def rembg(cls, *args, **kwargs):
                tick = time.perf_counter()
                if (len(args) == 1 and kwargs == {"trust_remote_code": True}
                        and Path(str(args[0])).resolve() == (weights.root_dir() / "rmbg2").resolve()):
                    model, route = transformers_gpu_load(original_rembg, args, kwargs)
                else:
                    model, route = original_rembg(*args, **kwargs), "upstream"
                record("rmbg", "from_pretrained", tick, route=route)
                return model

            stack.enter_context(patch.object(AutoModelForImageSegmentation, "from_pretrained", classmethod(rembg)))
        if mode in GPU_LOAD_MODES and runtime.share_naf:
            original_aux = auxiliary.use_pinned_auxiliary_models

            def pinned_aux(inference_module, root, sources=None):
                info = original_aux(inference_module, root, sources)
                pinned = sources or auxiliary.load_sources()
                if auxiliary.local_copy(root, pinned["naf"]) is None:
                    raise ValueError("NAF sharing requires the pinned local release")
                original_naf = DinoV3ProjFeatureExtractor._load_naf

                def share_naf(extractor):
                    if extractor.naf_model is not None:
                        return
                    tick = time.perf_counter()
                    key = str(next(extractor.model.parameters()).device)
                    reused = key in naf_models
                    if reused:
                        extractor.naf_model = naf_models[key]
                    else:
                        original_naf(extractor)
                        if extractor.naf_model.training or any(p.requires_grad for p in extractor.naf_model.parameters()):
                            raise RuntimeError("NAF must be frozen in eval mode")
                        naf_models[key] = extractor.naf_model
                    record("naf", key, tick, reused=reused)
                stack.enter_context(patch.object(DinoV3ProjFeatureExtractor, "_load_naf", share_naf))
                return info

            stack.enter_context(patch.object(auxiliary, "use_pinned_auxiliary_models", pinned_aux))
        stack.enter_context(patch.object(models, "from_pretrained", base))
        stack.enter_context(patch.object(DINOv3ViTModel, "from_pretrained", classmethod(dino)))
        stack.enter_context(patch.object(conditioning, "_state_dicts_equal", same_weights))
        if gpu_students:
            stack.enter_context(patch.object(student_load, "load_release", read_students))
            stack.enter_context(patch.object(student_lora, "apply_lora", apply_meta_lora))
            stack.enter_context(patch.object(student_lora, "bind_lora_state", bind_students))
        else:
            stack.enter_context(patch.object(student_load, "load_release", timed("students_read", original_students)))
        for module, name, label in (
            (inference, "init_pipeline", "pipeline"),
            (student_fold, "fold_lora", "lora_fold"),
            (conditioning, "verify_shared_weights", "verify_conditioning"),
        ):
            stack.enter_context(patch.object(module, name, timed(label, getattr(module, name))))
        stack.enter_context(patch.object(inference, "load_moge_model", moge))
        model = Sprint3D.load(config, weights)
    torch.cuda.synchronize()
    if mode in GPU_LOAD_MODES:
        # The pinned Pixal3D manifest contains exactly these seven models.
        # Reject partial/fallback execution even if upstream caught a loader error.
        expected_names = {
            "ss_dec_conv3d_16l8_fp16", "ss_flow_img_dit_1_3B_64_bf16",
            "shape_dec_next_dc_f16c32_fp16", "slat_flow_img2shape_dit_1_3B_512_bf16",
            "slat_flow_img2shape_dit_1_3B_1024_bf16", "tex_dec_next_dc_f16c32_fp16",
            "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
        }
        routes = [e["label"] for e in events if e["stage"] == "base" and e.get("route") == mode]
        if len(routes) != len(expected_names) or set(routes) != expected_names:
            raise RuntimeError(f"incomplete GPU loader route: {routes}")
    if gpu_students:
        reads = [e for e in events if e["stage"] == "students_read" and e.get("route") == "gpu"]
        bindings = [e for e in events if e["stage"] == "students_bind" and e.get("route") == "gpu_assign"]
        if len(reads) != 1 or reads[0]["adapters"] != 4 or len(bindings) != 4:
            raise RuntimeError("incomplete pinned GPU student route")
        if sum(e["tensors"] for e in bindings) != reads[0]["tensors"]:
            raise RuntimeError("incomplete GPU student tensor assignment")
    if runtime.converted_cache == "build":
        routes = [e for e in events if e["stage"] == "base" and e.get("route") == "meta_assign"]
        if len(routes) != 7 or any(e.get("converted_cache") not in
                                    ("prepared", "already_prepared", "not_worth_storing") for e in routes):
            raise RuntimeError("incomplete converted checkpoint build")
    extractors = conditioning.extractors_of(model.pipe)
    ids = {id(extractor.model) for _, extractor in extractors}
    if mode != "baseline" and len(ids) != 1:
        raise RuntimeError("expected one pinned DINOv3 backbone")
    if any(extractor.model.training or any(p.requires_grad for p in extractor.model.parameters())
           for _, extractor in extractors):
        raise RuntimeError("DINOv3 must remain frozen and in eval mode")
    naf_instances = {id(extractor.naf_model) for _, extractor in extractors
                     if getattr(extractor, "use_naf_upsample", False)}
    naf_shared = mode in GPU_LOAD_MODES and runtime.share_naf
    if naf_shared and (len(naf_instances) != 1 or any(
            extractor.naf_model is None or extractor.naf_model.training
            or any(p.requires_grad for p in extractor.naf_model.parameters())
            for _, extractor in extractors if getattr(extractor, "use_naf_upsample", False))):
        raise RuntimeError("expected one frozen NAF instance")
    transfers = [e["transfer"] for e in events if e["stage"] == "base" and "transfer" in e]
    transfer_summary = {key: sum(t[key] for t in transfers) for key in TRANSFER_KEYS}
    profile = {"mode": mode, "transfer": transfer_summary, "total_s": time.perf_counter() - started, "bootstrap_s": bootstrap_s,
               "pipeline_load_s": model.info.get("pipeline_load_s"),
               "students_load_s": model.info.get("students_load_s"),
               "dino_instances": len(ids), "extractors": len(extractors), "events": events,
               "student_route": "gpu_assign" if gpu_students else "upstream",
               "prefetch_base": prefetch is not None, "aux_gpu": gpu_aux,
               "prefetch_hits": prefetch.hits if prefetch is not None else 0,
               "prefetch_skipped": prefetch.skipped if prefetch is not None else 0,
               "naf_shared": naf_shared, "naf_instances": len(naf_instances),
               "resident_allocated_bytes": torch.cuda.memory_allocated(),
               "resident_reserved_bytes": torch.cuda.memory_reserved(),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    print("LOAD_PROFILE " + json.dumps(profile), flush=True)
    return model, profile


# The derived cache is a standard safetensors file in CPU-reference dtype.
# A conservative header allowance avoids producing negligible savings.
CONVERTED_HEADER_ALLOWANCE = 2**20
TRANSFER_KEYS = (
    "direct_tensors", "direct_bytes", "direct_target_bytes",
    "staged_tensors", "staged_bytes", "staged_target_bytes",
    "dtype_tensors", "dtype_bytes", "layout_tensors", "layout_bytes",
    "policy_tensors", "policy_bytes",
)


def converted_cache_eligible(identity):
    original = identity["source_size"]
    return original - identity["target_bytes"] - CONVERTED_HEADER_ALLOWANCE >= max(128 * 2**20, original // 10)


def converted_payload_size_valid(size, identity):
    return (type(size) is int
            and identity["target_bytes"] < size <= identity["target_bytes"] + CONVERTED_HEADER_ALLOWANCE
            and identity["source_size"] - size >= max(128 * 2**20, identity["source_size"] // 10))


def converted_checkpoint_identity(weight_file, expected):
    """Bind derived artifacts to immutable source/config and exact target tensor layout."""
    import torch

    source = next(item for item in MANIFEST["sources"] if item["name"] == "pixal3d")
    root = (Path("/data") / source["local_dir"]).resolve()
    relative = Path(weight_file).resolve().relative_to(root)
    entries = {entry["path"]: entry for entry in source["files"]}
    checkpoint = entries[relative.as_posix()]
    config = entries[relative.with_suffix(".json").as_posix()]
    layout = {name: [list(t.shape), str(t.dtype), list(t.stride())]
              for name, t in expected.items()}
    identity = {
        "schema": 2, "format": "cpu-reference-contiguous-safetensors",
        "release": RELEASE, "pixal_commit": PIXAL_COMMIT,
        "target_bytes": sum(t.numel() * t.element_size() for t in expected.values()),
        "tensor_count": len(expected),
        "torch": str(torch.__version__), "source": relative.as_posix(),
        "source_sha256": checkpoint["sha256"], "source_size": checkpoint["size"],
        "config_sha256": config["sha256"],
        "layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path("/artifacts/converted-weights") / key, identity


def find_converted_checkpoint(weight_file, expected, verify_payload=False, identity_pair=None):
    """Trust atomically published immutable receipts; full-hash on explicit audit/build only."""
    """Validate content before loading; skip hashing only just after verified publication."""
    root, identity = identity_pair or converted_checkpoint_identity(weight_file, expected)
    if not converted_cache_eligible(identity):
        return None
    try:
        receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
        if receipt["identity"] != identity or receipt["verified"] is not True:
            return None
        sha = receipt["sha256"]
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
            return None
        payload = root / f"{sha}.safetensors"
        size = receipt["size"]
        if not converted_payload_size_valid(size, identity) or payload.stat().st_size != size:
            return None
        if verify_payload and sha256_file(payload) != sha:
            print("CONVERTED_CACHE_HASH_MISMATCH", identity.get("source"), sha, flush=True)
            return None
        return payload
    except (OSError, ValueError, TypeError, KeyError):
        return None


def publish_converted_checkpoint(root, identity, temporary):
    """Publish verified content before its receipt. Never acknowledge partial data."""
    size = temporary.stat().st_size
    if not converted_payload_size_valid(size, identity):
        raise RuntimeError("converted payload size outside verified layout or savings bound")
    sha = sha256_file(temporary)
    payload = root / f"{sha}.safetensors"
    os.replace(temporary, payload)
    artifacts.commit()
    atomic_json(root / "receipt.json", {"identity": identity, "sha256": sha, "size": size,
                                      "verified": True})
    artifacts.commit()
    return payload


def prepare_converted_checkpoint(weight_file, expected, state, identity_pair=None):
    """Explicit one-time CPU-reference build; never overwrite the pinned originals."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    pair = identity_pair or converted_checkpoint_identity(weight_file, expected)
    root, identity = pair
    if not converted_cache_eligible(identity):
        return "not_worth_storing"
    if find_converted_checkpoint(weight_file, expected, verify_payload=True, identity_pair=pair) is not None:
        return "already_prepared"
    if (sha256_file(weight_file) != identity["source_sha256"]
            or sha256_file(weight_file.with_suffix(".json")) != identity["config_sha256"]):
        raise RuntimeError("pinned checkpoint or config hash mismatch")
    if set(state) != set(expected) or any(
            tensor.device.type != "cpu" or tensor.shape != expected[name].shape
            or tensor.dtype != expected[name].dtype or tensor.stride() != expected[name].stride()
            for name, tensor in state.items()):
        raise RuntimeError("cache builder did not receive exact CPU-reference layout")
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{uuid.uuid4().hex}.tmp"
    try:
        packed = {name: tensor.detach().contiguous() for name, tensor in state.items()}
        save_file(packed, str(temporary))
        del packed
        with torch.no_grad(), safe_open(str(temporary), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(state):
                raise RuntimeError("converted checkpoint keys differ")
            for name, tensor in state.items():
                actual = handle.get_tensor(name)
                if actual.shape != tensor.shape or actual.dtype != tensor.dtype:
                    raise RuntimeError(f"converted checkpoint metadata mismatch: {name}")
                a = actual.contiguous().reshape(-1).view(torch.uint8)
                b = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                if not torch.equal(a, b):
                    raise RuntimeError(f"converted checkpoint bytes differ: {name}")
        payload = publish_converted_checkpoint(root, identity, temporary)
        size = payload.stat().st_size
        print("CONVERTED_CACHE_PUBLISHED", identity["source"], size,
              identity["source_size"] - size, flush=True)
        return "prepared"
    finally:
        temporary.unlink(missing_ok=True)


def verify_published_cache_receipts(events, cache_root=Path("/artifacts/converted-weights")):
    """Reject stale build snapshots: durable receipts must still exist and agree."""
    routes = [e for e in events if e["stage"] == "base"]
    if len(routes) != 7:
        raise RuntimeError("incomplete converted build receipts")
    for event in routes:
        info = event.get("cache", {})
        if not info.get("eligible"):
            if event.get("converted_cache") != "not_worth_storing":
                raise RuntimeError("missing converted build eligibility")
            continue
        key, sha, size = info["key"], info["payload_sha256"], info["payload_bytes"]
        if not all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)
                   for value in (key, sha)):
            raise RuntimeError("invalid converted build provenance")
        root = cache_root / key
        try:
            receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
            identity = receipt["identity"]
            identity_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            valid = (identity_key == key and receipt["verified"] is True
                     and receipt["sha256"] == sha and receipt["size"] == size
                     and converted_payload_size_valid(size, identity)
                     and (root / f"{sha}.safetensors").stat().st_size == size)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise RuntimeError(f"converted build snapshot has missing or invalid receipt: {event['label']}") from error
        if not valid:
            raise RuntimeError(f"converted build snapshot has stale receipt: {event['label']}")


def materialize_checkpoint(weight_file, expected, mode, strict_dtype=False, prefetch=None,
                           stream_direct=False, transfer=None):
    """Keep upstream target dtype/stride, with CPU, whole-GPU or streamed-GPU reads."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    if stream_direct and mode != "gpu_stream":
        raise ValueError("direct streaming requires gpu_stream")
    if transfer is None:
        transfer = {}
    transfer.update(dict.fromkeys(TRANSFER_KEYS, 0))
    if mode == "fast":
        # Preserve the deployed CPU baseline exactly, including validation order.
        state = load_file(str(weight_file), device="cpu")
        if set(state) != set(expected):
            raise ValueError("checkpoint keys do not match the full model")
        if any(state[k].shape != v.shape for k, v in expected.items()):
            raise ValueError("checkpoint shape differs from upstream initialization")
        converted = 0
        with torch.no_grad():
            for k, v in expected.items():
                source = state[k]
                if source.dtype == v.dtype and source.stride() == v.stride():
                    continue
                target = torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device="cpu")
                target.copy_(source)
                state[k] = target
                converted += 1
        return state, converted
    if mode not in GPU_LOAD_MODES:
        raise ValueError(f"unknown materialization mode: {mode}")
    device = "cuda:0"
    state = {}
    converted = 0

    def consume(keys, get_tensor):
        nonlocal converted
        if set(keys) != set(expected):
            raise ValueError("checkpoint keys do not match the full model")
        with torch.no_grad():
            for k, v in expected.items():
                source = get_tensor(k)
                if source.shape != v.shape:
                    raise ValueError(f"checkpoint shape differs: {k}")
                if strict_dtype and source.dtype != v.dtype:
                    raise ValueError(f"converted checkpoint dtype differs: {k}")
                same_dtype = source.dtype == v.dtype
                same_stride = source.stride() == v.stride()
                exact = same_dtype and same_stride
                contiguous = source.is_contiguous() and v.is_contiguous()
                # Keep independent, aligned target storage in every route.
                target = torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=device)
                # In the direct route safe_open maps CPU bytes. Exact-layout
                # weights need one H2D copy into their final allocation, not
                # an intermediate GPU tensor followed by a D2D copy.
                # Preserve the validated CUDA cast/restride route otherwise.
                direct = stream_direct and exact and contiguous
                size = source.numel() * source.element_size()
                target_size = v.numel() * v.element_size()
                if direct:
                    # Blocking copy: mapped source remains alive until DMA completes.
                    target.copy_(source)
                    transfer["direct_tensors"] += 1
                    transfer["direct_bytes"] += size
                    transfer["direct_target_bytes"] += target_size
                else:
                    if stream_direct:
                        source = source.to(device=device)
                    target.copy_(source)
                    transfer["staged_tensors"] += 1
                    transfer["staged_bytes"] += size
                    transfer["staged_target_bytes"] += target_size
                    # Mutually exclusive: dtype takes priority over layout.
                    reason = "dtype" if not same_dtype else "layout" if not same_stride or not contiguous else "policy"
                    transfer[f"{reason}_tensors"] += 1
                    transfer[f"{reason}_bytes"] += size
                state[k] = target
                converted += int(not exact)
                # Release each temporary before obtaining the next mapped tensor.
                del source

    if mode == "gpu_stream":
        # One checkpoint tensor at a time; no full temporary GPU state dict.
        with safe_open(str(weight_file), framework="pt", device="cpu" if stream_direct else 0) as handle:
            consume(handle.keys(), handle.get_tensor)
    else:
        # Pop as we bind: converted source tensors are no longer retained.
        raw = prefetch.take(weight_file) if prefetch is not None else load_file(str(weight_file), device=device)
        consume(tuple(raw), raw.pop)
    return state, converted


def audit_checkpoint(weight_file, model, expected):
    """Separate correctness run: compare every materialized tensor to CPU copy semantics."""
    import torch
    from safetensors import safe_open

    actual = model.state_dict()
    with torch.no_grad(), safe_open(str(weight_file), framework="pt", device="cpu") as handle:
        for key, target in expected.items():
            source = handle.get_tensor(key)
            reference = torch.empty_strided(target.shape, target.stride(), dtype=target.dtype, device="cpu")
            reference.copy_(source)
            value = actual[key]
            if (value.device.type != "cuda" or value.dtype != reference.dtype
                    or value.stride() != reference.stride() or value.storage_offset() != 0
                    or (value.numel() and value.data_ptr() % 256 != 0)):
                raise RuntimeError(f"GPU tensor layout mismatch: {key}")
            # Byte comparison also detects signed-zero, NaN payload and conversion differences.
            lhs = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            rhs = reference.contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(lhs, rhs):
                raise RuntimeError(f"CPU/GPU weight parity mismatch: {key}")


def materialize_with_cache(weight_file, expected, mode, audit=False, prefetch=None,
                           converted_cache="off", stream_direct=False):
    """Load verified derived weights when available; otherwise use the pinned source."""
    import torch

    cache_status = "off"
    eligible = False
    state = None
    cached = None
    transfer = {}
    cache_info = {}
    pair = None
    if converted_cache != "off":
        pair = converted_checkpoint_identity(weight_file, expected)
        root, identity = pair
        eligible = converted_cache_eligible(identity)
        cache_info = {"key": root.name, "eligible": eligible,
                      "source_bytes": identity["source_size"], "target_bytes": identity["target_bytes"],
                      "tensor_count": identity["tensor_count"], "payload_bytes": 0,
                      "payload_sha256": None, "verify_s": 0.0,
                      "integrity_mode": "full_sha256" if audit or converted_cache == "build" else "immutable_receipt"}
    if mode in GPU_LOAD_MODES and converted_cache == "read" and not eligible:
        cache_status = "not_worth_storing"
    elif mode in GPU_LOAD_MODES and converted_cache == "read":
        from safetensors import SafetensorError

        cache_status = "miss"
        try:
            checked_at = time.perf_counter()
            cached = find_converted_checkpoint(weight_file, expected, verify_payload=audit, identity_pair=pair)
            cache_info["verify_s"] = time.perf_counter() - checked_at
            if cached is not None:
                state, converted = materialize_checkpoint(cached, expected, mode, strict_dtype=True,
                                                          stream_direct=stream_direct, transfer=transfer)
                cache_info.update(payload_bytes=cached.stat().st_size, payload_sha256=cached.stem)
                cache_status = "hit"
        except (OSError, ValueError, KeyError, SafetensorError) as error:
            # Cache I/O and format errors can recover. CUDA/runtime errors
            # cannot be safely retried in the same context; let them fail.
            if isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            cached = None
            state = None
            cache_status = "fallback"
            cache_info.update(payload_bytes=0, payload_sha256=None)
            print("CONVERTED_CACHE_FALLBACK", weight_file.name, str(error)[:240], flush=True)
    if cached is None:
        state, converted = materialize_checkpoint(weight_file, expected, mode, prefetch=prefetch,
                                                  stream_direct=stream_direct, transfer=transfer)
    if mode == "fast" and converted_cache == "build":
        cache_status = prepare_converted_checkpoint(weight_file, expected, state, identity_pair=pair)
        if cache_info["eligible"]:
            # The builder has just verified/hashed the content or an existing
            # payload; do not read those gigabytes a second time.
            published = find_converted_checkpoint(weight_file, expected, verify_payload=False, identity_pair=pair)
            if published is None:
                raise RuntimeError("converted checkpoint receipt missing after publication")
            cache_info.update(payload_bytes=published.stat().st_size, payload_sha256=published.stem)
    return state, converted, cache_status, cache_info, transfer


def load_exact_meta_model(models, path, kwargs, mode="fast", audit=False, prefetch=None, converted_cache="off",
                          stream_direct=False):
    """Skip overwritten initialization, preserving the original CPU copy semantics."""
    import torch

    config_file = Path(str(path) + ".json")
    weight_file = Path(str(path) + ".safetensors")
    if not config_file.is_file() or not weight_file.is_file():
        raise ValueError("not a local pinned checkpoint")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    from unittest.mock import patch
    from pixal3d.modules.sparse.attention.rope import SparseRotaryPositionEmbedder

    # The pinned sparse RoPE stores freqs as an ordinary Tensor, not a
    # registered buffer. Preserve its small, deterministic CPU constructor.
    rope_init = SparseRotaryPositionEmbedder.__init__

    def cpu_rope(self, *args, **kw):
        with torch.device("cpu"):
            rope_init(self, *args, **kw)

    with patch.object(SparseRotaryPositionEmbedder, "__init__", cpu_rope), torch.device("meta"):
        model = getattr(models, config["name"])(**config["args"], **kwargs)
    expected = model.state_dict()
    # Nonpersistent buffers cannot be reconstructed by assigning a checkpoint.
    if any(name not in expected for name, _ in model.named_buffers()):
        raise ValueError("nonpersistent buffer requires upstream initialization")
    if (len(list(model.named_parameters(remove_duplicate=False))) != len(list(model.named_parameters()))
            or len(list(model.named_buffers(remove_duplicate=False))) != len(list(model.named_buffers()))):
        raise ValueError("tied parameters or buffers require upstream initialization")
    state, converted, cache_status, cache_info, transfer = materialize_with_cache(
        weight_file, expected, mode, audit=audit, prefetch=prefetch,
        converted_cache=converted_cache, stream_direct=stream_direct)
    model.load_state_dict(state, strict=True, assign=True)
    model._modal_checkpoint_cache = cache_status
    model._modal_checkpoint_cache_info = cache_info
    model._modal_checkpoint_transfer = transfer
    if audit and mode in GPU_LOAD_MODES:
        audit_checkpoint(weight_file, model, expected)
    print("META_ASSIGN " + json.dumps({"model": Path(path).name, "mode": mode,
          "tensors": len(state), "converted": converted,
          "audited": bool(audit and mode in GPU_LOAD_MODES)}), flush=True)
    assert_materialized(model)
    return model


def assert_materialized(model):
    import torch

    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("unmaterialized parameter or buffer")
    # Audit ordinary attributes too. Do not silently accept another
    # constructor-created tensor that a checkpoint does not materialize.
    def has_meta(value, seen):
        if isinstance(value, torch.Tensor):
            return value.is_meta
        if id(value) in seen:
            return False
        if isinstance(value, (tuple, list, dict, set)):
            seen.add(id(value))
            return any(has_meta(v, seen) for v in (value.values() if isinstance(value, dict) else value))
        return False

    for name, module in model.named_modules():
        for attr, value in vars(module).items():
            if has_meta(value, set()):
                raise ValueError(f"unmaterialized attribute {name}.{attr}")


def prepare_rgb_in_memory(model, image_path, object_id, work_dir, timer):
    """Same pinned RGB preprocessing and camera math, without a PNG round trip."""
    import math
    import numpy as np
    import torch
    from PIL import Image

    def preprocess():
        with Image.open(image_path) as source:
            from sprint3d.pipeline import preprocess_image
            return preprocess_image(model.pipe, source, model.config.background_mode)

    image = timer.timed("preprocess_s", preprocess)

    def camera():
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        width = rgb.width
        image_np = np.array(rgb).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).to(model.config.device)
        with torch.no_grad():
            output = model.moge.infer(image_tensor)
        intrinsics = output["intrinsics"].squeeze().cpu().numpy()
        fx = intrinsics[0, 0] * width
        angle = 2 * math.atan(width / (2 * fx))
        distance = model.inference.distance_from_fov(
            angle, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]), 1.0, 512
        )["distance_from_x"]
        return {"camera_angle_x": angle, "distance": distance, "mesh_scale": 1.0}

    return image, timer.timed("camera_s", camera)


def enter_shared_naf(conditioning):
    """Install the request's guide memo once per distinct encoder object."""
    from sprint3d.stages.conditioning import extractors_of

    seen = set()
    try:
        for _, extractor in extractors_of(conditioning.pipe):
            if not getattr(extractor, "use_naf_upsample", False):
                continue
            extractor._load_naf()
            encoder = getattr(extractor.naf_model, "image_encoder", None)
            if encoder is None or id(encoder) in seen or not callable(getattr(encoder, "forward_encoder", None)):
                continue
            seen.add(id(encoder))
            had = "forward_encoder" in encoder.__dict__
            old = encoder.__dict__.get("forward_encoder")
            encoder.forward_encoder = conditioning._make_forward_encoder(encoder)
            conditioning._installed.append((encoder, had, old))
    except BaseException:
        conditioning.__exit__(None, None, None)
        raise
    return conditioning


def allocator_needs_trim(torch):
    """Keep reusable blocks only with ample headroom on the single RTX PRO 6000."""
    try:
        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return free < 16 * 2**30 or cached > 24 * 2**30
    except (RuntimeError, OSError):
        return True


def run_gpu_pipeline(model, image_path, output_path, object_id, seed, work_dir,
                     dump_dir=None, retain_cache=False):
    """Request-local adapter: keep upstream stages, joins, parity and error cleanup."""
    import gc
    import torch
    from contextlib import ExitStack
    from functools import partial
    from unittest.mock import patch
    from sprint3d.pipeline import write_parity_record
    from sprint3d.runtime.streams import RequestExecutor

    counts = {"stage_kept": 0, "stage_trimmed": 0}
    original_empty = RequestExecutor.empty_cache

    def guarded_empty(executor):
        if allocator_needs_trim(torch):
            counts["stage_trimmed"] += 1
            return original_empty(executor)
        counts["stage_kept"] += 1

    model._keep = {} if dump_dir is not None else None
    completed = False
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(model, "_prepare_image", partial(prepare_rgb_in_memory, model)))
            if retain_cache:
                stack.enter_context(patch.object(RequestExecutor, "empty_cache", guarded_empty))
            with torch.no_grad():
                result = model._run(Path(image_path), Path(output_path), object_id, int(seed), Path(work_dir))
        if dump_dir is not None:
            write_parity_record(Path(dump_dir), model._keep, result)
        completed = True
    finally:
        model._keep = None
        gc.collect()
        trim = not completed or not retain_cache or allocator_needs_trim(torch)
        if trim:
            torch.cuda.empty_cache()
    result["stats"]["allocator"] = {**counts, "retain": retain_cache, "end_trimmed": trim,
                                      "reserved_bytes": torch.cuda.memory_reserved(),
                                      "allocated_bytes": torch.cuda.memory_allocated(),
                                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    result["stats"]["camera_input"] = "memory_rgb"
    return result


PARITY_STAGES = (
    "preprocess_s", "camera_s", "ss_condition_s", "ss_initial_noise_s",
    "ss_rollout_s", "ss_decode_support_s", "lr_condition_s", "lr_initial_noise_s",
    "lr_rollout_s", "hr_upsampled_coords", "hr_upsample_support_s",
)


def parity_value(value):
    """Ordered fingerprints of original stage outputs, without changing values."""
    import torch
    import numpy as np
    from PIL import Image

    if torch.is_tensor(value):
        cpu = value.detach().cpu().contiguous()
        raw = cpu.reshape(-1).view(torch.uint8).numpy()
        result = {"dtype": str(cpu.dtype), "shape": list(cpu.shape),
                  "sha256": hashlib.sha256(memoryview(raw)).hexdigest()}
        if cpu.ndim == 2 and cpu.shape[1] == 4 and cpu.dtype in (torch.int32, torch.int64):
            coords = cpu.numpy()
            order = np.lexsort(tuple(coords[:, i] for i in reversed(range(4))))
            result["sorted_sha256"] = hashlib.sha256(coords[order].tobytes()).hexdigest()
        return result
    if torch.is_tensor(getattr(value, "coords", None)) and torch.is_tensor(getattr(value, "feats", None)):
        return {"coords": parity_value(value.coords), "feats": parity_value(value.feats)}
    if isinstance(value, Image.Image):
        return {"mode": value.mode, "size": list(value.size),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(k): parity_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [parity_value(v) for v in value]
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise TypeError("object array is not a numeric audit value")
        return {"dtype": str(array.dtype), "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    raise TypeError(f"unsupported audit stage value: {type(value).__name__}")


@contextmanager
def trace_parity_stages():
    """Audit only; never apply to normal timing or snapshot warmup."""
    from unittest.mock import patch
    from sprint3d.runtime.timing import StageTimer
    from sprint3d.stages import shape

    trace = {}
    original_timed = StageTimer.timed
    original_support = shape.select_fine_support

    def timed(timer, key, fn):
        value = original_timed(timer, key, fn)
        if key in PARITY_STAGES:
            trace[key] = parity_value(value)
        return value

    def select_support(upsampled, *args, **kwargs):
        trace["hr_upsampled_coords"] = parity_value(getattr(upsampled, "coords", upsampled))
        return original_support(upsampled, *args, **kwargs)

    with patch.object(StageTimer, "timed", timed), patch.object(shape, "select_fine_support", select_support):
        yield trace


def finish_job_commit(results, started=None):
    """One durable commit for complete bundles; only return success afterwards."""
    if not results:
        return
    commit_started = time.perf_counter()
    artifacts.commit()
    committed = time.perf_counter()
    commit_id = uuid.uuid4().hex
    for result in results:
        request_started = result.pop("_commit_started", started)
        result["batch_commit_id"] = commit_id
        result["batch_commit_size"] = len(results)
        result["delivery_timings"].update(
            artifact_commit_s=committed - commit_started,
            remote_total_s=committed - request_started,
        )


@prepare_app.function(image=download_image, cpu=1, memory=1024, timeout=120,
                      max_containers=1, single_use_containers=True, retries=0,
                      volumes={"/artifacts": artifacts})
def acceptance_delivery_probe(run_id: str, action: str) -> dict:
    """Real Volume v2 mount, isolated synthetic fixtures, never production jobs."""
    if not re.fullmatch(r"accept_[a-f0-9]{32}", run_id):
        raise ValueError("invalid acceptance namespace")
    root = Path("/artifacts/.acceptance") / run_id
    artifacts.reload()
    raw = struct.pack("<4sII", b"glTF", 2, 16) + b"test"
    request = {"input_sha256": hashlib.sha256(b"acceptance").hexdigest(), "seed": 0, "release": RELEASE}
    camera = {"camera_angle_x": 1.0, "distance": 2.0, "mesh_scale": 1.0}

    def fixture(job_id):
        stage = root / ".staging" / job_id
        report = {"job_id": job_id, "request": request, "path": f"jobs/{job_id}/output.glb",
                  "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                  "delivery_version": 2, "normalized_input_size": 3,
                  "stats": {"camera": camera, "prepared_size": [1, 1]}, "delivery_timings": {}}
        with artifact_stage(stage):
            (stage / "output.glb").write_bytes(raw)
            (stage / "input.png").write_bytes(b"png")
            atomic_json(stage / "camera.json", {"object_id": job_id, "image": "input.png",
                                                "camera": camera, "prepared_size": [1, 1]})
            atomic_json(stage / "result.json", report)
        return stage, report

    result = {"instance": uuid.uuid4().hex, "action": action,
              "container_task_id": os.environ.get("MODAL_TASK_ID")}
    if action == "seed":
        root.mkdir(parents=True, exist_ok=False)
        (root / "jobs").mkdir()
        fixture("recover")
        partial = root / ".staging" / "partial"
        partial.mkdir()
        (partial / "output.partial.glb").write_bytes(b"partial")
        (root / "jobs" / "ambiguous").mkdir()
        artifacts.commit()
    elif action == "recover":
        stage = root / ".staging" / "recover"
        report = existing_job(stage, request)
        if report is None:
            raise RuntimeError("committed staging receipt missing")
        publish_job(stage, root / "jobs" / "recover", report)
        with artifact_stage(root / ".staging" / "partial") as clean:
            if (clean / "output.partial.glb").exists():
                raise RuntimeError("stale scratch was not cleared")
        try:
            existing_job(root / "jobs" / "ambiguous", request)
        except RuntimeError as exc:
            if "incomplete existing job" not in str(exc):
                raise
        else:
            raise RuntimeError("ambiguous job accepted")
        if not (root / "jobs" / "ambiguous").is_dir():
            raise RuntimeError("ambiguous public directory removed")
        rows = [report]
        for i in range(3):
            job_id = f"batch_{i}"
            stage, row = fixture(job_id)
            publish_job(stage, root / "jobs" / job_id, row)
            rows.append(row)
        tick = time.perf_counter()
        for row in rows:
            row["_commit_started"] = tick
        finish_job_commit(rows)
        if len({r["batch_commit_id"] for r in rows}) != 1 or any(r["batch_commit_size"] != 4 for r in rows):
            raise RuntimeError("wrong microbatch commit")
        result["rows"] = rows
    elif action == "verify":
        reports = []
        for job_id in ("recover", "batch_0", "batch_1", "batch_2"):
            dest = root / "jobs" / job_id
            report = existing_job(dest, request)
            if report is None:
                raise RuntimeError("committed job not visible")
            try:
                existing_job(dest, dict(request, seed=1))
            except ValueError as exc:
                if "different request" not in str(exc):
                    raise
            else:
                raise RuntimeError("mismatched identity accepted")
            reports.append(report)
        result["rows"] = reports
    elif action in ("fault_stage", "fault_rename"):
        # Explicit opt-in hard process/container exit. A durable marker makes
        # platform retries bounded: a retry must not repeat the destructive fault.
        marker = root / f"{action}.json"
        if marker.exists():
            raise RuntimeError(f"fault marker already committed: {action}")
        stage, report = fixture(action)
        atomic_json(marker, {"action": action, "request": request})
        artifacts.commit()
        if action == "fault_rename":
            publish_job(stage, root / "jobs" / action, report)
        print("ACCEPTANCE_HARD_EXIT", action, flush=True)
        os._exit(86)
    elif action == "fault_recover":
        states = {}
        for job_id in ("fault_stage", "fault_rename"):
            marker = root / f"{job_id}.json"
            if not marker.is_file():
                raise RuntimeError(f"hard fault checkpoint not reached: {job_id}")
            stage, dest = root / ".staging" / job_id, root / "jobs" / job_id
            final = existing_job(dest, request)
            if final is not None:
                states[job_id] = "published_visible"
                # If both views survive, both must be consistent.
                if stage.exists():
                    staged = existing_job(stage, request)
                    if staged["sha256"] != final["sha256"]:
                        raise RuntimeError("conflicting staged and published files")
                    states[job_id] = "both_verified"
            else:
                staged = existing_job(stage, request)
                if staged is None:
                    raise RuntimeError(f"both durable views lost: {job_id}")
                publish_job(stage, dest, staged)
                states[job_id] = "recovered_staging"
        artifacts.commit()
        result["states"] = states
    elif action == "fault_verify":
        for job_id in ("fault_stage", "fault_rename"):
            if existing_job(root / "jobs" / job_id, request) is None:
                raise RuntimeError(f"recovered hard-fault job not visible: {job_id}")
    elif action == "cleanup":
        if root.exists():
            shutil.rmtree(root)
            artifacts.commit()
    else:
        raise ValueError(f"unknown acceptance action: {action}")
    return result


# 3. The model stays resident. The whole request runs inside one GPU container.
@app.cls(
    image=image, gpu=GPU, cpu=CPU, memory=GPU_CONFIG["memory_mib"], timeout=1800, startup_timeout=1800,
    # A failed post-commit spawn must retry the same request. existing_job
    # verifies and reuses the persisted GLB rather than running inference again.
    retries=modal.Retries(max_retries=2, initial_delay=2.0, backoff_coefficient=2.0, max_delay=10.0),
    min_containers=0, max_containers=TRIAL_MAX_CONTAINERS, scaledown_window=60, block_network=True,
    secrets=[modal.Secret.from_dict({"SPRINT3D_APP_NAME": APP_NAME, "SPRINT3D_HF_BUCKET": HF_BUCKET,
                                   "SPRINT3D_EXPECTED_KERNEL_KEY": kernel_cache_key() if modal.is_local() else ""})],
    enable_memory_snapshot=GPU_CONFIG["gpu_snapshot"], experimental_options={"enable_gpu_snapshot": GPU_CONFIG["gpu_snapshot"]},
    volumes={"/data": model_store.with_mount_options(sub_path=SUBPATH, read_only=True),
             "/artifacts": artifacts},
)
class Sprint3DModel:
    mode: str = modal.parameter(default=DEFAULT_MODE)
    audit: bool = modal.parameter(default=False)
    memory_profile: bool = modal.parameter(default=False)
    cpu: int = modal.parameter(default=CPU)
    memory_mib: int = modal.parameter(default=16384)
    optimize_request: bool = modal.parameter(default=False)
    retain_allocator: bool = modal.parameter(default=True)
    converted_cache: str = modal.parameter(default="off")
    aux_gpu: bool = modal.parameter(default=False)
    student_gpu: bool = modal.parameter(default=False)
    prefetch_base: bool = modal.parameter(default=False)
    share_naf: bool = modal.parameter(default=False)
    device_atlas: bool = modal.parameter(default=False)
    stream_overlap: bool = modal.parameter(default=False)
    gpu_texture_pack: bool = modal.parameter(default=False)
    stream_direct: bool = modal.parameter(default=False)
    autotune_policy: str = modal.parameter(default=DEFAULT_AUTOTUNE_POLICY)
    model_quality: str = modal.parameter(default="student")

    @modal.enter(snap=True)
    def load(self):
        self.runtime = RuntimeConfig.from_instance(self)
        entered = time.perf_counter()
        self.source_sha256 = runtime_source_sha256()
        self.memory_stages = {"before_load": memory_sample()} if self.runtime.memory_profile else {}
        self.kernel_cache = restore_kernel_seed()
        self.capture_id = uuid.uuid4().hex
        print("SNAP_CAPTURE_LOAD", self.capture_id, flush=True)
        if not weights_ready(Path("/data")):
            raise RuntimeError("weights not prepared or incomplete; run prepare_weights first")
        from sprint3d.pipeline import configure_process
        from sprint3d.config import Config, quality_levers
        from sprint3d.weights import WeightPaths

        configure_process(threads=self.runtime.cpu, autotune_cache="/tmp/flexgemm-autotune.json")
        started = time.perf_counter()
        import torch
        if torch.cuda.get_device_capability() != GPU_CAPABILITY:
            raise RuntimeError(f"expected {GPU_CAPABILITY}, got {torch.cuda.get_device_capability()}")
        self.model, self.load_profile = load_profiled_model(
            Config(threads=self.runtime.cpu, attention_fallback="fa2",
                   levers=quality_levers(self.runtime.model_quality)), WeightPaths.from_env(offline=True),
            self.runtime,
        )
        self.load_s = time.perf_counter() - started
        if self.runtime.memory_profile:
            self.memory_stages["after_load"] = memory_sample()
        if self.model.info.get("fast_attention_backend") != "flash_attn":
            raise RuntimeError("RTX PRO 6000 requires the upstream FA2 backend")
        print(f"model loaded in {self.load_s:.3f}s, capture={self.capture_id}", flush=True)
        # Capture the real, original-quality pipeline, not only model weights.
        # Use only a bundled public sample; never persist warmup output.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = self._samples()[0]
            result = self._run_pipeline(sample, root / "warmup.glb", object_id=sha256_file(sample),
                                        seed=0, work_dir=root, warmup=True)
            verify_glb(root / "warmup.glb")
            self.snapshot_warmup_s = result["timings"]["e2e_s"]
            self.warmup_timings = result["timings"]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if self.runtime.memory_profile:
            self.memory_stages["after_warmup"] = memory_sample()
        self.enter_s = time.perf_counter() - entered
        print("SNAP_CAPTURE_READY", self.capture_id, "load_s", self.load_s,
              "warmup_s", self.snapshot_warmup_s, "capture_init_s", self.enter_s, flush=True)

    def _run_pipeline(self, image_path, output_path, object_id, seed, work_dir, dump_dir=None, warmup=False, background_mode="auto", geometry=None):
        from contextlib import ExitStack
        from unittest.mock import patch
        from sprint3d.config import GeometrySettings
        from sprint3d.runtime.autotune import flexgemm_policy

        with ExitStack() as stack:
            tuning = stack.enter_context(flexgemm_policy(self.runtime.autotune_policy))
            stack.enter_context(patch.object(self.model, "config", self.model.config.replace(
                background_mode=background_mode, geometry=geometry or GeometrySettings())))
            if self.load_profile.get("naf_shared"):
                from sprint3d.stages.conditioning import SharedConditioning
                stack.enter_context(patch.object(SharedConditioning, "__enter__", enter_shared_naf))
            if self.runtime.mode in GPU_LOAD_MODES and self.runtime.optimize_request:
                from modal_mesh import mesh_optimizations
                mesh_stats = stack.enter_context(mesh_optimizations(
                    device_atlas=self.runtime.device_atlas, stream_overlap=self.runtime.stream_overlap,
                    gpu_texture_pack=self.runtime.gpu_texture_pack, audit=self.runtime.audit and not warmup))
                result = run_gpu_pipeline(self.model, image_path, output_path, object_id, seed, work_dir,
                                          dump_dir=dump_dir,
                                          retain_cache=self.runtime.retain_allocator and not warmup and not self.runtime.audit)
                result["stats"]["mesh_runtime"] = mesh_stats
            else:
                result = self.model.run(image_path, output_path, object_id=object_id, seed=seed,
                                        work_dir=work_dir, dump_dir=dump_dir)
            result["stats"]["model_quality"] = self.runtime.model_quality
            result["stats"]["autotune"] = dict(tuning)
            if tuning["triton_misses"] or tuning["python_misses"]:
                print("FLEXGEMM_TUNING " + json.dumps(tuning), flush=True)
            return result

    @modal.enter(snap=False)
    def after_restore(self):
        # These values must be unique to the live container, not the snapshot.
        self.instance_id = uuid.uuid4().hex
        self.request_index = 0
        self.post_enter_memory = memory_sample() if self.runtime.memory_profile else {}
        if self.runtime.converted_cache == "build":
            artifacts.reload()
            verify_published_cache_receipts(self.load_profile["events"])
        print("SNAP_POST_ENTER", self.capture_id, self.instance_id, flush=True)

    @modal.method()
    def export_trial_kernel_seed(self, key: str):
        """Explicit offline trial only: capture immutable local kernel caches."""
        import tarfile
        import torch

        if not APP_NAME.startswith("modal-sprint3d-trial-"):
            raise ValueError("kernel seed export is trial-only")
        if not re.fullmatch(r"[a-f0-9]{64}", key) or key != os.environ.get("SPRINT3D_EXPECTED_KERNEL_KEY"):
            raise ValueError("invalid kernel cache key")
        torch.cuda.synchronize()
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "seed.tar.gz"
            with tarfile.open(archive, "w:gz", compresslevel=3) as f:
                for name in CACHE_NAMES:
                    path = Path("/tmp") / name
                    if not path.exists():
                        raise RuntimeError(f"missing cache: {name}")
                    f.add(path, arcname=name)
            digest = sha256_file(archive)
            unpack_kernel_seed(archive, Path(temp) / "verify", digest)
            root = Path("/artifacts/kernel-cache") / key
            root.mkdir(parents=True, exist_ok=True)
            dest = root / f"{digest}.tar.gz"
            temporary = root / f".{uuid.uuid4().hex}.tmp"
            try:
                if not dest.exists():
                    shutil.copyfile(archive, temporary)
                    if sha256_file(temporary) != digest:
                        raise RuntimeError("kernel seed copy checksum mismatch")
                    os.replace(temporary, dest)
                elif sha256_file(dest) != digest:
                    raise RuntimeError("existing kernel seed checksum mismatch")
                artifacts.commit()
            finally:
                temporary.unlink(missing_ok=True)
            return {"key": key, "sha256": digest, "size": archive.stat().st_size,
                    "instance_id": self.instance_id, "capture_id": self.capture_id,
                    "source_sha256": self.source_sha256}

    @modal.method()
    def runtime_identity(self):
        return {"source_sha256": self.source_sha256,
                "experiment": self.runtime.experiment(),
                "runtime_policy": self.runtime.policy(),
                "instance_id": self.instance_id, "capture_id": self.capture_id,
                "load_profile_mode": self.load_profile["mode"]}

    def _generate(self, image_bytes: bytes, job_id: str, seed: int, *,
                  reload_volume=True, defer_commit=False, smoke_sample=None,
                  delivery="volume", background_mode="auto", geometry=None) -> dict:
        from PIL import Image
        from sprint3d.pipeline import camera_record
        from sprint3d.config import GeometrySettings, validate_background_mode
        from io import BytesIO

        validate_background_mode(background_mode)
        geometry = GeometrySettings.from_mapping(geometry)

        request_started = time.perf_counter()
        self.request_index += 1
        validate_job_id(job_id)
        delivery_service.validate_policy(delivery, APP_NAME, HF_BUCKET)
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
        # Legacy auto receipts remain reusable; preserve has a distinct identity.
        if background_mode != "auto":
            request["background_mode"] = background_mode
        # Geometry policy (including diagnostics) is part of the immutable
        # job identity. Preserve legacy receipts for the default object path.
        if geometry != GeometrySettings():
            request["geometry"] = geometry.as_dict()
        if self.runtime.model_quality != "student":
            request["model_quality"] = self.runtime.model_quality
        validated = time.perf_counter()
        if reload_volume:
            artifacts.reload()
        reloaded = time.perf_counter()
        dest = Path("/artifacts/jobs") / job_id
        existing = existing_job(dest, request)
        if existing is not None:
            delivery_service.assert_frozen_policy(dest, existing, delivery, APP_NAME, HF_BUCKET)
            if smoke_sample is not None:
                existing["smoke"] = validate_smoke_glb(dest / "output.glb", smoke_sample)
            existing["cache_hit"] = True
            return existing

        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.parent.parent / ".staging" / job_id
        if (staging / "result.json").exists():
            recovered = existing_job(staging, request)
            delivery_service.assert_frozen_policy(staging, recovered, delivery, APP_NAME, HF_BUCKET)
            if smoke_sample is not None:
                recovered["smoke"] = validate_smoke_glb(staging / "output.glb", smoke_sample)
            recovered["commit_scope"] = "batch" if defer_commit else "job"
            recovered["recovered_staging"] = True
            recovered["delivery_timings"]["recovery_s"] = time.perf_counter() - request_started
            publish_job(staging, dest, recovered)
            if defer_commit:
                recovered["_commit_started"] = request_started
            else:
                finish_job_commit([recovered], request_started)
            return recovered
        # Keep preprocessing/parity scratch on local disk. Final input and GLB
        # are written once into an unpublished directory outside the jobs tree.
        with TemporaryDirectory() as tmp, artifact_stage(staging) as stage:
            root = Path(tmp)
            input_path = stage / "input.png"
            # Already-normalized PNGs need no decode/re-encode. Keep the
            # original normalization path for every other representation.
            with Image.open(BytesIO(image_bytes)) as source:
                mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
                if source.format == "PNG" and source.mode == mode and not source.info and plain_png(image_bytes):
                    input_path.write_bytes(image_bytes)
                    input_prepare_mode = "png_passthrough"
                else:
                    source.convert(mode).save(input_path)
                    input_prepare_mode = "png_normalized"
            output = stage / "output.glb"
            started = time.perf_counter()
            dump_dir = root / "parity" if self.runtime.audit else None
            stage_trace = None
            if dump_dir is not None:
                with trace_parity_stages() as stage_trace:
                    result = self._run_pipeline(input_path, output, object_id=input_sha, seed=seed,
                                                work_dir=root, dump_dir=dump_dir, background_mode=background_mode,
                                                geometry=geometry)
            else:
                result = self._run_pipeline(input_path, output, object_id=input_sha, seed=seed,
                                            work_dir=root, background_mode=background_mode, geometry=geometry)
            pipeline_done = time.perf_counter()
            output_size, output_sha = inspect_glb(output)
            hash_done = time.perf_counter()
            smoke = validate_smoke_glb(output, smoke_sample) if smoke_sample is not None else None
            stats = dict(result["stats"])
            stats["glb"] = f"jobs/{job_id}/output.glb"
            report = {
                "job_id": job_id, "request": request, "path": stats["glb"],
                "size": output_size, "sha256": output_sha,
                "delivery_version": 2, "normalized_input_size": input_path.stat().st_size,
                "commit_scope": "batch" if defer_commit else "job",
                "timings": result["timings"], "stats": stats, "load_s": self.load_s,
                "attention": self.model.info.get("fast_attention_backend"),
                "gpu": GPU, "gpu_arch": GPU_ARCH, "python": CLOUD_PYTHON,
                "torch": TORCH, "triton": TRITON,
                "native_wheel_hashes": installed_native_hashes(),
                "pipeline_wall_s": pipeline_done - started,
                "instance_id": self.instance_id, "request_index": self.request_index,
                "input_prepare_mode": input_prepare_mode,
                "enter_s": self.enter_s, "kernel_cache": self.kernel_cache,
                "snapshot_capture_id": self.capture_id, "snapshot_warmup_s": self.snapshot_warmup_s,
                "source_sha256": self.source_sha256,
                "load_profile": self.load_profile,
                "warmup_timings": self.warmup_timings,
                "runtime_policy": self.runtime.policy(),
                "experiment": self.runtime.experiment(),
                "delivery_timings": {
                    "input_validation_sha256_s": validated - request_started,
                    "volume_reload_s": reloaded - validated if reload_volume else 0.0,
                    "input_prepare_s": started - reloaded,
                    "glb_integrity_s": hash_done - pipeline_done,
                    "artifact_copy_s": 0.0,
                },
            }
            if self.runtime.memory_profile:
                report["memory"] = {"capture": self.memory_stages, "post_enter": self.post_enter_memory,
                                    "after_pipeline": memory_sample()}
            if dump_dir is not None:
                parity = json.loads((dump_dir / "timing.json").read_text())["sha256"]
                if not parity:
                    raise RuntimeError("missing upstream decoder input parity hashes")
                report["parity_sha256"] = parity
                if set(stage_trace) != set(PARITY_STAGES):
                    raise RuntimeError("incomplete early-stage parity trace")
                report["parity_stages"] = stage_trace
            if smoke is not None:
                report["smoke"] = smoke
            if delivery == "huggingface":
                report["delivery_intent"] = delivery_service.make_intent(report, APP_NAME, HF_BUCKET)
            camera = camera_record(result, job_id, "input.png")
            atomic_json(stage / "camera.json", camera)
            report["delivery_timings"]["remote_before_publish_s"] = time.perf_counter() - request_started
            publish_started = time.perf_counter()
            publish_job(stage, dest, report)
            report["delivery_timings"]["directory_publish_s"] = time.perf_counter() - publish_started
            if defer_commit:
                report["_commit_started"] = request_started
            else:
                finish_job_commit([report], request_started)
            return report

    @modal.method()
    def generate(self, image_bytes: bytes, job_id: str, seed: int = 0,
                 delivery: str = "huggingface", background_mode: str = "preserve",
                 geometry: dict | None = None) -> dict:
        return dispatch_committed_delivery(self._generate(
            image_bytes, job_id, seed, delivery=delivery, background_mode=background_mode,
            geometry=geometry))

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

    def _smoke_sample(self, sample, job_id, seed, *, reload_volume=True, defer_commit=False,
                      delivery="volume"):
        print(f"smoke image: {sample.name}", flush=True)
        result = self._generate(sample.read_bytes(), job_id, seed, reload_volume=reload_volume,
                                defer_commit=defer_commit, smoke_sample=sample.name, delivery=delivery)
        if self.runtime.memory_profile and "memory" in result:
            result["memory"]["after_glb_validation"] = memory_sample()
        if not defer_commit:
            self._log_smoke(result)
        return result

    @staticmethod
    def _log_smoke(result):
        smoke = result["smoke"]
        print(f"SMOKE_GLB_OK sample={smoke['sample']} index={result['request_index']} "
              f"faces={smoke['faces']} e2e={result['timings']['e2e_s']:.3f}s", flush=True)

    @modal.method()
    def smoke(self, job_id: str, seed: int = 0, delivery: str = "volume") -> dict:
        report = self._smoke_sample(self._samples()[0], job_id, seed, delivery=delivery)
        compact = dispatch_committed_delivery(report)
        # Exact-wheel release verification needs the actual GLB quality and
        # binary-lock evidence; keep this richer payload on the smoke-only API.
        compact.update({key: report[key] for key in
                        ("stats", "gpu", "attention", "native_wheel_hashes") if key in report})
        return compact

    @modal.method()
    def benchmark(self, batch_id: str, same: int = 6, varied: int = 10, seed: int = 0, return_receipt: bool = False):
        # One remote call, one model instance, fresh job IDs, no result-cache hits.
        validate_job_id(batch_id)
        if not 1 <= same <= 10 or not 0 <= varied <= 10:
            raise ValueError("same must be 1..10 and varied 0..10")
        samples = self._samples()
        distinct = samples[1:varied + 1]
        print(f"BENCHMARK instance={self.instance_id} same={same} varied={len(distinct)} "
              f"available_distinct={len(samples)-1}", flush=True)
        reload_started = time.perf_counter()
        artifacts.reload()
        reload_s = time.perf_counter() - reload_started
        results, pending = [], []
        try:
            for i, sample in enumerate([samples[0]] * same + distinct):
                result = self._smoke_sample(sample, f"{batch_id}_{i:02d}", seed,
                                            reload_volume=False, defer_commit=True)
                result["benchmark_group"] = "cold" if i == 0 else ("same" if i < same else "varied")
                result["batch_reload_s"] = reload_s
                results.append(result)
                if "_commit_started" in result:
                    pending.append(result)
                if len(pending) >= 4:
                    finish_job_commit(pending)
                    pending.clear()
            finish_job_commit(pending)
        except Exception:
            try:
                finish_job_commit([r for r in pending if "_commit_started" in r])
            except Exception as commit_error:
                print("BATCH_RECOVERY_COMMIT_FAILED", str(commit_error)[:240], flush=True)
            raise
        for i, result in enumerate(results):
            self._log_smoke(result)
            print(json.dumps({"benchmark_index": i, "group": result["benchmark_group"],
                              "sample": result["smoke"]["sample"], "timings": result["timings"],
                              "delivery": result["delivery_timings"]}), flush=True)
        return publish_benchmark_receipt(batch_id, results) if return_receipt else results


# The HF SDK is isolated from the pinned GPU/weight-download environment.
delivery_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub>=2.4,<3", index_url="https://pypi.org/simple")
    # modal_wheels is imported by this CPU-only image too; it needs the same
    # selected profile even though no CUDA runtime is installed here.
    .env({"SPRINT3D_APP_NAME": APP_NAME, "SPRINT3D_HF_BUCKET": HF_BUCKET,
          **GPU_PROFILE_ENV})
    .add_local_file(ROOT / "weights/sources.json", f"{REMOTE}/weights/sources.json")
    .add_local_python_source("modal_wheels", "modal_mesh", "delivery", "hf_bucket")
)


@app.function(
    image=delivery_image, cpu=1, memory=2048, timeout=900, max_containers=1,
    min_containers=0, scaledown_window=2,
    retries=modal.Retries(max_retries=5, initial_delay=5.0, backoff_coefficient=2.0, max_delay=60.0),
    volumes={"/artifacts": artifacts},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def deliver_committed(job_ids: list[str], force: bool = False) -> list:
    """Only explicit committed jobs; Modal retries transient failures."""
    return deliver_committed_jobs(Path("/artifacts"), APP_NAME, job_ids, force=force)


def deliver_committed_jobs(root, app_name, job_ids, *, force=False):
    if not isinstance(job_ids, list) or not job_ids or len(job_ids) > delivery_service.MAX_BATCH:
        raise ValueError("delivery requires 1..8 explicit job IDs")
    if force and len(job_ids) != 1:
        raise ValueError("manual retry requires exactly one job ID")
    artifacts.reload()
    try:
        rows = delivery_service.deliver_batch(root, app_name, job_ids, force=force, strict=True)
    except Exception:
        # Preserve successful siblings even if writing a different job's receipt fails.
        artifacts.commit()
        raise
    if rows:
        artifacts.commit()
    retry_ids = [row["job_id"] for row in rows if row["status"] == "retry_wait"]
    if retry_ids and not force:
        # Raise only AFTER the durable retry/success receipts are committed.
        # On native retry, delivered and permanently failed siblings are skipped.
        raise RuntimeError("DELIVERY_RETRY_REQUIRED: " + ",".join(retry_ids))
    # An explicit force request is a single recovery attempt. Replaying force
    # through Modal's native retry policy would bypass the terminal state again.
    return rows


def benchmark_receipt_path(batch_id: str) -> str:
    return f".acceptance/benchmark-reports/{validate_job_id(batch_id)}.json"


def publish_benchmark_receipt(batch_id: str, results: list, root=Path("/artifacts")) -> dict:
    """Keep large benchmark diagnostics off the network-isolated GPU RPC."""
    relative = benchmark_receipt_path(batch_id)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {"batch_id": batch_id, "results": results})
    receipt = {"batch_id": batch_id, "path": relative,
               "size": path.stat().st_size, "sha256": sha256_file(path)}
    artifacts.commit()
    return receipt


def read_benchmark_receipt(receipt: dict, batch_id: str) -> list:
    relative = benchmark_receipt_path(batch_id)
    size = receipt.get("size")
    if (receipt.get("batch_id") != batch_id or receipt.get("path") != relative
            or not isinstance(size, int) or not 0 < size <= 256 * 1024 * 1024
            or not re.fullmatch(r"[a-f0-9]{64}", receipt.get("sha256", ""))):
        raise ValueError("invalid benchmark receipt")
    data = bytearray()
    digest = hashlib.sha256()
    for chunk in artifacts.read_file(relative):
        if len(data) + len(chunk) > size:
            raise RuntimeError("benchmark report exceeds receipt size")
        data.extend(chunk)
        digest.update(chunk)
    if len(data) != size or digest.hexdigest() != receipt["sha256"]:
        raise RuntimeError("benchmark report integrity mismatch")
    value = json.loads(data)
    results = value.get("results")
    if value.get("batch_id") != batch_id or not isinstance(results, list) or not results:
        raise RuntimeError("invalid benchmark report")
    if any(row.get("job_id") != f"{batch_id}_{i:02d}" for i, row in enumerate(results)):
        raise RuntimeError("benchmark job identities do not match receipt")
    return results


# 4. Local CLI: SDK only, no ML/CUDA packages.
def download_glb(chunks, temporary: Path, expected_size: int, expected_sha: str) -> dict:
    started = time.perf_counter()
    digest = hashlib.sha256()
    size = 0
    header = bytearray()
    hash_s = 0.0
    try:
        with temporary.open("wb") as f:
            for chunk in chunks:
                if size + len(chunk) > expected_size:
                    raise RuntimeError("downloaded GLB exceeds expected size")
                if len(header) < 12:
                    header.extend(chunk[:12 - len(header)])
                f.write(chunk)
                tick = time.perf_counter()
                digest.update(chunk)
                hash_s += time.perf_counter() - tick
                size += len(chunk)
            f.flush()
            if os.fstat(f.fileno()).st_size != size:
                raise RuntimeError("local GLB write length mismatch")
        downloaded = time.perf_counter()
        verify_glb_header(bytes(header), size)
        if size != expected_size or digest.hexdigest() != expected_sha:
            raise RuntimeError("downloaded GLB size or SHA-256 mismatch")
        checked = time.perf_counter()
        return {"download_s": downloaded - started, "sha256_stream_s": hash_s,
                "download_validation_s": checked - downloaded}
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def download_result(result: dict, output: str, submitted: float) -> dict:
    job_id = validate_job_id(result["job_id"])
    if result["path"] != f"jobs/{job_id}/output.glb":
        raise ValueError("unexpected artifact path in result")
    dest = Path(output) / job_id
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "output.glb"
    expected = (result["size"], result["sha256"])
    reuse_started = time.perf_counter()
    reused = False
    try:
        if target.is_file() and target.stat().st_size == expected[0]:
            reused = inspect_glb(target) == expected
    except (OSError, ValueError, RuntimeError):
        pass
    if reused:
        timings = {"download_s": 0.0, "sha256_stream_s": 0.0,
                   "download_validation_s": time.perf_counter() - reuse_started, "local_reused": True}
    else:
        temporary = dest / f".output.{uuid.uuid4().hex}.glb.part"
        try:
            timings = download_glb(artifacts.read_file(result["path"]), temporary, *expected)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        timings["local_reused"] = False
    timings["submit_to_verified_s"] = time.perf_counter() - submitted
    result["local_timings"] = timings
    atomic_json(dest / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def save_local_result(result: dict, output: str, submitted: float, *, download=False) -> dict:
    if download:
        return download_result(result, output, submitted)
    jid = validate_job_id(result["job_id"])
    if result["path"] != f"jobs/{jid}/output.glb":
        raise ValueError("unexpected artifact path in result")
    result = dict(result)
    result["local_timings"] = {"download_s": 0.0, "download_skipped": True,
                               "submit_to_persisted_receipt_s": time.perf_counter() - submitted}
    dest = Path(output) / jid
    dest.mkdir(parents=True, exist_ok=True)
    atomic_json(dest / "result.json", result)
    print(json.dumps({"job_id": jid, "path": result["path"], "sha256": result["sha256"],
                      "delivery": result.get("delivery", {"status": "not_requested"})}, ensure_ascii=False), flush=True)
    return result


def dispatch_committed_delivery(result):
    """Called after _generate has committed (or verified an existing job)."""
    compact = delivery_service.compact_result(result)
    if result.get("delivery_intent"):
        # Do not swallow dispatch failure: the parent Modal retry closes the
        # commit-to-spawn gap. A duplicate notification is safe and CPU-only.
        call = deliver_committed.spawn([result["job_id"]])
        compact["delivery"]["call_id"] = call.object_id
    return compact


def read_volume_json(relative, *, optional=False, max_bytes=256 * 1024 * 1024):
    from modal.exception import NotFoundError
    data = bytearray()
    try:
        for chunk in artifacts.read_file(relative):
            if len(data) + len(chunk) > max_bytes:
                raise RuntimeError("Volume JSON exceeds size limit")
            data.extend(chunk)
    except (FileNotFoundError, NotFoundError):
        if optional:
            return None
        raise
    return json.loads(data)


def load_job_status(jid):
    jid = validate_job_id(jid)
    prefix = f"jobs/{jid}"
    result = read_volume_json(f"{prefix}/result.json")
    if result["job_id"] != jid or result["path"] != f"{prefix}/output.glb":
        raise ValueError("invalid job receipt")
    intent = result.get("delivery_intent")
    if intent is not None:
        delivery_service.validate_intent(intent, jid)
        if read_volume_json(f"{prefix}/{delivery_service.INTENT}", max_bytes=65536) != intent:
            raise RuntimeError("delivery intent mismatch")
    receipt = read_volume_json(f"{prefix}/{delivery_service.RECEIPT}", optional=True, max_bytes=65536) if intent else None
    retry = read_volume_json(f"{prefix}/{delivery_service.RETRY}", optional=True, max_bytes=65536) if intent else None
    result = delivery_service.compact_result(result)
    result["delivery"] = delivery_service.status(intent, receipt, retry)
    return result


def delivery_status(job_id: str, output: str = "outputs", download: bool = False, retry: bool = False):
    """Refresh the small local index, explicitly download or request delivery retry."""
    result = load_job_status(job_id)
    if retry:
        intent = read_volume_json(f"jobs/{validate_job_id(job_id)}/{delivery_service.INTENT}", max_bytes=65536)
        delivery_service.validate_intent(intent, job_id)
        if intent["app_name"] != APP_NAME:
            raise ValueError("retry must use the original App")
        modal.Function.from_name(APP_NAME, "deliver_committed").spawn([job_id], True)
    save_local_result(result, output, time.perf_counter(), download=download)


@app.local_entrypoint()
def main(image_path: str = "", output: str = "outputs", seed: int = 0, count: int = 1,
         same: int = 0, varied: int = 0, download_workers: int = 4, deployed: bool = False, mode: str = "",
         delivery: str = "", download: bool = False, job_id: str = "", retry_delivery: bool = False,
         background_mode: str = "preserve", geometry_mode: str = "object", geometry_diagnostics: bool = False,
         geometry_face_budget: int = 1000000, geometry_remesh_band: int = 1,
         geometry_mesh_route: str = "auto", geometry_sparse_fill: str = "none", model_quality: str = "student"):
    if background_mode not in ("auto", "preserve"):
        raise ValueError("background_mode must be auto or preserve")
    geometry = {"mode": geometry_mode, "diagnostics": geometry_diagnostics,
                "face_budget": geometry_face_budget, "remesh_band": geometry_remesh_band,
                "mesh_route": geometry_mesh_route, "sparse_fill": geometry_sparse_fill}
    if geometry_mode not in ("object", "landscape"):
        raise ValueError("geometry_mode must be object or landscape")
    if geometry_face_budget not in (1000000, 2000000) or geometry_remesh_band not in (1, 2):
        raise ValueError("invalid geometry face budget or remesh band")
    if geometry_mesh_route not in ("auto", "reference", "clean") or geometry_sparse_fill not in ("none", "fill_holes", "closing"):
        raise ValueError("invalid mesh route or sparse fill")
    if geometry_mode == "object" and (geometry_face_budget != 1000000 or geometry_remesh_band != 1
                                      or geometry_mesh_route != "auto" or geometry_sparse_fill != "none"):
        raise ValueError("custom geometry processing requires landscape mode")
    if geometry_mesh_route == "clean" and geometry_remesh_band != 1:
        raise ValueError("remesh_band is irrelevant for clean route")
    custom_geometry = geometry_mode != "object" or geometry_diagnostics
    if (custom_geometry or model_quality != "student") and not image_path:
        raise ValueError("custom geometry or model quality requires --image-path")
    if job_id:
        if image_path or same or varied or count != 1:
            raise ValueError("job status cannot be combined with generation")
        delivery_status(job_id, output, download, retry_delivery)
        return
    if retry_delivery:
        raise ValueError("--retry-delivery requires --job-id")
    if not 1 <= download_workers <= 8:
        raise ValueError("download_workers must be between 1 and 8")
    if not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    delivery = delivery or ("volume" if same else "huggingface")
    delivery_service.validate_policy(delivery, APP_NAME, HF_BUCKET)
    if same and delivery != "volume":
        raise ValueError("benchmark jobs are Volume-only")
    # A transient modal run cannot guarantee recovery after the client exits.
    use_deployed = deployed or delivery == "huggingface"
    model_class = modal.Cls.from_name(APP_NAME, "Sprint3DModel") if use_deployed else Sprint3DModel
    model = (bind_runtime(model_class, RuntimeConfig(mode=mode or DEFAULT_MODE, model_quality=model_quality))
             if mode or model_quality != "student" else model_class())
    submitted = time.perf_counter()
    if same:
        if image_path or count != 1:
            raise ValueError("benchmark requires bundled samples and count=1")
        batch_id = uuid.uuid4().hex
        receipt = model.benchmark.remote(batch_id, same, varied, seed, True)
        results = read_benchmark_receipt(receipt, batch_id)
        returned = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(download_workers, len(results))) as executor:
            results = list(executor.map(lambda result: save_local_result(result, output, submitted, download=download), results))
        summary = {
            "same_requested": same, "varied_requested": varied,
            "same_completed": sum(r["benchmark_group"] in ("cold", "same") for r in results),
            "varied_completed": sum(r["benchmark_group"] == "varied" for r in results),
            "instance_ids": sorted({r["instance_id"] for r in results}),
            "submit_to_all_returned_s": returned - submitted,
            "local_delivery_s": time.perf_counter() - returned,
            "download_requested": download,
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
        calls = [model.generate.spawn(data, job_id, seed, delivery, background_mode, geometry)
                 if custom_geometry else model.generate.spawn(data, job_id, seed, delivery, background_mode)
                 for job_id in ids]
    else:
        calls = [model.smoke.spawn(job_id, seed, delivery) for job_id in ids]
    errors = []
    with ThreadPoolExecutor(max_workers=min(download_workers, len(calls))) as executor:
        futures = [executor.submit(call.get) for call in calls]
        for future in as_completed(futures):
            try:
                result = future.result()
                save_local_result(result, output, submitted, download=download)
            except Exception as error:
                errors.append(error)
                print(f"JOB_OR_LOCAL_INDEX_FAILED {type(error).__name__}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} jobs or local index writes failed") from errors[0]
