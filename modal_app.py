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
from concurrent.futures import ThreadPoolExecutor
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
    published_urls, wheel_hashes, url_hashes, kernel_cache_key, TORCH_UPGRADE, TORCH_INDEX, TORCH, TRITON,
)
CPU = 4
MAX_IMAGE_BYTES = 20 * 1024 * 1024
# Exact checkpoint assignment + shared frozen DINOv3 passed two real GLB smoke tests.
# Prefer whole-checkpoint GPU materialization; fast remains the explicit CPU fallback.
LOAD_MODE = os.environ.get("SPRINT3D_LOAD_MODE", "gpu")
LOAD_AUDIT = os.environ.get("SPRINT3D_LOAD_AUDIT", "0") == "1"
PROFILE_MEMORY = os.environ.get("SPRINT3D_PROFILE_MEMORY", "0") == "1"
RESOURCE_CPU = int(os.environ.get("SPRINT3D_RESOURCE_CPU", str(CPU)))
RESOURCE_MEMORY = int(os.environ.get("SPRINT3D_RESOURCE_MEMORY", "16384"))
GPU_LOAD_MODES = ("gpu", "gpu_stream")
if LOAD_MODE not in ("fast", "baseline", "shared", *GPU_LOAD_MODES):
    raise ValueError(f"unknown load mode: {LOAD_MODE}")
if (RESOURCE_CPU, RESOURCE_MEMORY) not in ((4, 16384), (2, 8192)):
    raise ValueError("only 4H16G and experimental 2H8G are supported")
if (RESOURCE_CPU, RESOURCE_MEMORY) == (2, 8192) and LOAD_MODE not in GPU_LOAD_MODES:
    raise ValueError("validate a GPU loader before testing 2H8G")
# Only promote an immutable seed after exact-runtime cross-container validation.
KERNEL_CACHE_SEED = {'key': '4d47fc6c92c29fb60b8e96cc252b136ff488c5e245605ae0da0f46ceb2e64ea9', 'sha256': '269f71d9052dbdf4f04e8d7c957f95e0923e0ed562869d5585c23c77dd9a9ba1'}
CACHE_NAMES = ("sprint3d-triton", "sprint3d-cuda", "flexgemm-autotune.json")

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

def selected_kernel_seed() -> dict:
    if (not modal.is_local() or native_directory or not published_urls()
            or os.environ.get("SPRINT3D_DISABLE_KERNEL_CACHE") == "1" or not KERNEL_CACHE_SEED):
        return {}
    if KERNEL_CACHE_SEED.get("key") != kernel_cache_key():
        return {}
    return KERNEL_CACHE_SEED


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
        "SPRINT3D_KERNEL_CACHE_SEED": json.dumps(selected_kernel_seed(), sort_keys=True),
    })
    # Only these cheap runtime mounts change during ordinary inference-code edits.
    .env({"SPRINT3D_LOAD_MODE": LOAD_MODE, "SPRINT3D_LOAD_AUDIT": str(int(LOAD_AUDIT)),
          "SPRINT3D_PROFILE_MEMORY": str(int(PROFILE_MEMORY)),
          "SPRINT3D_RESOURCE_CPU": str(RESOURCE_CPU), "SPRINT3D_RESOURCE_MEMORY": str(RESOURCE_MEMORY)})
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
            with tarfile.open(archive, "r:gz") as f:
                members = []
                expanded = 0
                seen = set()
                for member in f:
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
                        members.append(member)
                f.extractall(stage, members=members, filter="data")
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


def load_profiled_model(config, weights, mode="baseline"):
    """Measure upstream loading; experimental accelerations are scoped to startup."""
    from contextlib import ExitStack
    from functools import wraps
    from unittest.mock import patch

    import torch
    from sprint3d.pipeline import Sprint3D

    if mode not in ("baseline", "shared", "fast", *GPU_LOAD_MODES):
        raise ValueError(f"unknown load mode {mode}")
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
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DINOv3ViTModel
    from sprint3d.students import load as student_load, fold as student_fold
    from sprint3d.stages import conditioning

    events = []
    shared = {}
    bootstrap_s = time.perf_counter() - started
    original_base = models.from_pretrained
    original_dino = DINOv3ViTModel.from_pretrained

    def record(stage, label, tick, **details):
        event = {"stage": stage, "label": label, "seconds": time.perf_counter() - tick, **details}
        if PROFILE_MEMORY:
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
                model = load_exact_meta_model(models, path, kwargs, mode=mode, audit=LOAD_AUDIT)
            except (ValueError, RuntimeError, TypeError, NotImplementedError, OSError) as error:
                if mode in GPU_LOAD_MODES or isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                record("meta_rejected", Path(path).name, tick, reason=str(error)[:240])
            else:
                torch.cuda.synchronize()
                route = "meta_assign" if mode == "fast" else mode
                record("base", Path(path).name, tick, route=route,
                       audited_tensors=len(model.state_dict()) if LOAD_AUDIT and mode in GPU_LOAD_MODES else 0)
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
        model = shared[key] if hit else original_dino(*args, **kwargs)
        if eligible and not hit:
            model.eval().requires_grad_(False)
            shared[key] = model
        record("dinov3", str(args[0]) if args else "encoder", tick, reused=hit)
        return model

    with ExitStack() as stack:
        stack.enter_context(patch.object(models, "from_pretrained", base))
        stack.enter_context(patch.object(DINOv3ViTModel, "from_pretrained", classmethod(dino)))
        for module, name, label in (
            (inference, "init_pipeline", "pipeline"),
            (inference, "load_moge_model", "moge"),
            (student_load, "load_release", "students_read"),
            (student_fold, "fold_lora", "lora_fold"),
            (conditioning, "verify_shared_weights", "verify_conditioning"),
        ):
            stack.enter_context(patch.object(module, name, timed(label, getattr(module, name))))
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
    extractors = conditioning.extractors_of(model.pipe)
    ids = {id(extractor.model) for _, extractor in extractors}
    if mode != "baseline" and len(ids) != 1:
        raise RuntimeError("expected one pinned DINOv3 backbone")
    if any(extractor.model.training or any(p.requires_grad for p in extractor.model.parameters())
           for _, extractor in extractors):
        raise RuntimeError("DINOv3 must remain frozen and in eval mode")
    profile = {"mode": mode, "total_s": time.perf_counter() - started, "bootstrap_s": bootstrap_s,
               "pipeline_load_s": model.info.get("pipeline_load_s"),
               "students_load_s": model.info.get("students_load_s"),
               "dino_instances": len(ids), "extractors": len(extractors), "events": events,
               "resident_allocated_bytes": torch.cuda.memory_allocated(),
               "resident_reserved_bytes": torch.cuda.memory_reserved(),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    print("LOAD_PROFILE " + json.dumps(profile), flush=True)
    return model, profile


def materialize_checkpoint(weight_file, expected, mode):
    """Keep upstream target dtype/stride, with CPU, whole-GPU or streamed-GPU reads."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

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
                if source.dtype == v.dtype and source.stride() == v.stride():
                    state[k] = source
                else:
                    target = torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=device)
                    target.copy_(source)
                    state[k] = target
                    converted += 1

    if mode == "gpu_stream":
        # One checkpoint tensor at a time; no full temporary GPU state dict.
        with safe_open(str(weight_file), framework="pt", device=0) as handle:
            consume(handle.keys(), handle.get_tensor)
    else:
        # Pop as we bind: converted source tensors are no longer retained.
        raw = load_file(str(weight_file), device=device)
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
            if value.device.type != "cuda" or value.dtype != reference.dtype or value.stride() != reference.stride():
                raise RuntimeError(f"GPU tensor layout mismatch: {key}")
            # Byte comparison also detects signed-zero, NaN payload and conversion differences.
            lhs = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            rhs = reference.contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(lhs, rhs):
                raise RuntimeError(f"CPU/GPU weight parity mismatch: {key}")


def load_exact_meta_model(models, path, kwargs, mode="fast", audit=False):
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
    state, converted = materialize_checkpoint(weight_file, expected, mode)
    model.load_state_dict(state, strict=True, assign=True)
    if audit and mode in GPU_LOAD_MODES:
        audit_checkpoint(weight_file, model, expected)
    print("META_ASSIGN " + json.dumps({"model": Path(path).name, "mode": mode,
          "tensors": len(state), "converted": converted,
          "audited": bool(audit and mode in GPU_LOAD_MODES)}), flush=True)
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
    return model


# 3. The model stays resident. The whole request runs inside one GPU container.
@app.cls(
    image=image, gpu=GPU, cpu=RESOURCE_CPU, memory=RESOURCE_MEMORY, timeout=1800, startup_timeout=1800,
    min_containers=0, max_containers=1, scaledown_window=60, block_network=True,
    enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True},
    volumes={"/data": model_store.with_mount_options(sub_path=SUBPATH, read_only=True),
             "/artifacts": artifacts},
)
class Sprint3DModel:
    @modal.enter(snap=True)
    def load(self):
        entered = time.perf_counter()
        self.memory_stages = {"before_load": memory_sample()} if PROFILE_MEMORY else {}
        self.kernel_cache = restore_kernel_seed()
        self.capture_id = uuid.uuid4().hex
        print("SNAP_CAPTURE_LOAD", self.capture_id, flush=True)
        if not weights_ready(Path("/data")):
            raise RuntimeError("weights not prepared or incomplete; run prepare_weights first")
        from sprint3d.pipeline import configure_process
        from sprint3d.config import Config
        from sprint3d.weights import WeightPaths

        configure_process(threads=RESOURCE_CPU, autotune_cache="/tmp/flexgemm-autotune.json")
        started = time.perf_counter()
        import torch
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError(f"expected SM120, got {torch.cuda.get_device_capability()}")
        self.model, self.load_profile = load_profiled_model(
            Config(threads=RESOURCE_CPU, attention_fallback="fa2"), WeightPaths.from_env(offline=True),
            LOAD_MODE,
        )
        self.load_s = time.perf_counter() - started
        if PROFILE_MEMORY:
            self.memory_stages["after_load"] = memory_sample()
        if self.model.info.get("fast_attention_backend") != "flash_attn":
            raise RuntimeError("RTX PRO 6000 requires the upstream FA2 backend")
        print(f"model loaded in {self.load_s:.3f}s, capture={self.capture_id}", flush=True)
        # Capture the real, original-quality pipeline, not only model weights.
        # Use only a bundled public sample; never persist warmup output.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = self._samples()[0]
            result = self.model.run(sample, root / "warmup.glb", object_id=sha256_file(sample),
                                    seed=0, work_dir=root)
            verify_glb(root / "warmup.glb")
            self.snapshot_warmup_s = result["timings"]["e2e_s"]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if PROFILE_MEMORY:
            self.memory_stages["after_warmup"] = memory_sample()
        self.enter_s = time.perf_counter() - entered
        print("SNAP_CAPTURE_READY", self.capture_id, "load_s", self.load_s,
              "warmup_s", self.snapshot_warmup_s, "capture_init_s", self.enter_s, flush=True)

    @modal.enter(snap=False)
    def after_restore(self):
        # These values must be unique to the live container, not the snapshot.
        self.instance_id = uuid.uuid4().hex
        self.request_index = 0
        self.post_enter_memory = memory_sample() if PROFILE_MEMORY else {}
        print("SNAP_POST_ENTER", self.capture_id, self.instance_id, flush=True)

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
            # Already-normalized PNGs need no decode/re-encode. Keep the
            # original normalization path for every other representation.
            with Image.open(BytesIO(image_bytes)) as source:
                mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
                if source.format == "PNG" and source.mode == mode and not source.info and plain_png(image_bytes):
                    (root / "input.png").write_bytes(image_bytes)
                    input_prepare_mode = "png_passthrough"
                else:
                    source.convert(mode).save(root / "input.png")
                    input_prepare_mode = "png_normalized"
            output = root / "output.glb"
            started = time.perf_counter()
            dump_dir = root / "parity" if LOAD_AUDIT else None
            result = self.model.run(root / "input.png", output, object_id=input_sha, seed=seed, work_dir=root,
                                    dump_dir=dump_dir)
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
                "input_prepare_mode": input_prepare_mode,
                "enter_s": self.enter_s, "kernel_cache": self.kernel_cache,
                "snapshot_capture_id": self.capture_id, "snapshot_warmup_s": self.snapshot_warmup_s,
                "load_profile": self.load_profile,
                "experiment": {"mode": LOAD_MODE, "audit": LOAD_AUDIT, "memory_profile": PROFILE_MEMORY,
                               "cpu": RESOURCE_CPU, "memory_mib": RESOURCE_MEMORY},
                "delivery_timings": {
                    "input_validation_sha256_s": validated - request_started,
                    "volume_reload_s": reloaded - validated,
                    "input_prepare_s": started - reloaded,
                    "glb_header_check_s": hash_started - pipeline_done,
                    "glb_sha256_s": hash_done - hash_started,
                },
            }
            if PROFILE_MEMORY:
                report["memory"] = {"capture": self.memory_stages, "post_enter": self.post_enter_memory,
                                    "after_pipeline": memory_sample()}
            if dump_dir is not None:
                parity = json.loads((dump_dir / "timing.json").read_text())["sha256"]
                if not parity:
                    raise RuntimeError("missing upstream decoder input parity hashes")
                report["parity_sha256"] = parity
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
        if PROFILE_MEMORY:
            result["memory"]["after_glb_validation"] = memory_sample()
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
def download_glb(chunks, temporary: Path, expected_size: int, expected_sha: str) -> dict:
    started = time.perf_counter()
    digest = hashlib.sha256()
    size = 0
    hash_s = 0.0
    try:
        with temporary.open("wb") as f:
            for chunk in chunks:
                f.write(chunk)
                tick = time.perf_counter()
                digest.update(chunk)
                hash_s += time.perf_counter() - tick
                size += len(chunk)
        downloaded = time.perf_counter()
        verify_glb(temporary)
        if size != expected_size or digest.hexdigest() != expected_sha:
            raise RuntimeError("downloaded GLB size or SHA-256 mismatch")
        checked = time.perf_counter()
        return {"download_s": downloaded - started, "sha256_stream_s": hash_s,
                "download_validation_s": checked - downloaded}
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def download_result(result: dict, output: str, submitted: float) -> dict:
    dest = Path(output) / result["job_id"]
    dest.mkdir(parents=True, exist_ok=True)
    temporary = dest / "output.glb.part"
    timings = download_glb(artifacts.read_file(result["path"]), temporary, result["size"], result["sha256"])
    os.replace(temporary, dest / "output.glb")
    timings["submit_to_verified_s"] = time.perf_counter() - submitted
    result["local_timings"] = timings
    atomic_json(dest / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


@app.local_entrypoint()
def main(image_path: str = "", output: str = "outputs", seed: int = 0, count: int = 1,
         same: int = 0, varied: int = 0, download_workers: int = 4, deployed: bool = False):
    if not 1 <= download_workers <= 8:
        raise ValueError("download_workers must be between 1 and 8")
    if not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    model = modal.Cls.from_name("modal-sprint3d", "Sprint3DModel")() if deployed else Sprint3DModel()
    submitted = time.perf_counter()
    if same:
        if image_path or count != 1:
            raise ValueError("benchmark requires bundled samples and count=1")
        results = model.benchmark.remote(uuid.uuid4().hex, same, varied, seed)
        returned = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(download_workers, len(results))) as executor:
            results = list(executor.map(lambda result: download_result(result, output, submitted), results))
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
    with ThreadPoolExecutor(max_workers=min(download_workers, len(calls))) as executor:
        list(executor.map(lambda call: download_result(call.get(), output, submitted), calls))
