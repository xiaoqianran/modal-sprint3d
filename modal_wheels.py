"""Modal-only wheel build, validation and GitHub Release publication."""
from __future__ import annotations

import argparse
import base64
import csv
import io
import zipfile
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
REPO = "xiaoqianran/modal-sprint3d"
GPU_PROFILE = os.environ.get("SPRINT3D_GPU_PROFILE", "l40s")
if GPU_PROFILE not in ("pro6000", "l40s"):
    raise ValueError("invalid GPU profile")
GPU_CONFIG = json.loads(os.environ["SPRINT3D_GPU_CONFIG"]) if "SPRINT3D_GPU_CONFIG" in os.environ else json.loads((ROOT / "env" / f"gpu-{GPU_PROFILE}.json").read_text(encoding="utf-8"))
GPU = GPU_CONFIG["gpu"]
GPU_ARCH = GPU_CONFIG["gpu_arch"]
GPU_CAPABILITY = tuple(map(int, GPU_ARCH.split(".")))
CLOUD_PYTHON = "3.11"
CUDA_IMAGE = GPU_CONFIG["cuda_image"]
TORCH = GPU_CONFIG["torch"]
TORCHVISION = GPU_CONFIG["torchvision"]
TRITON = GPU_CONFIG["triton"]
TORCH_UPGRADE = ("torch==" + TORCH, "torchvision==" + TORCHVISION, "triton==" + TRITON)
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
BINARY_ONLY = "--no-deps --only-binary=:all:"
FA2_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
    "#sha256=cd1a45ebfc1731a13e55ad68e0c9ad92390ddfffba306f9222be67c6d5a805af"
)
NATTEN_WHEEL = (
    "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.0/"
    "natten-0.21.0%2Btorch270cu128-cp311-cp311-linux_x86_64.whl"
    "#sha256=b3d946655dde77c616611b4a9b2f75b9cb8fa2653e6176718c5d9ec001cd6bcc"
)
NVDIFFRAST_WHEEL = (
    "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/nvdiffrast-latest/"
    "nvdiffrast-0.4.0%2Bcu128torch2.7-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl"
    "#sha256=7e48f581e3647af1d2dd6c98da8438899ae54efd4888eab46a0b6d49764a19bd"
)
COMMUNITY_WHEELS = (
    "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/cumesh-latest/cumesh-0.0.1%2Bcu128torch2.7-cp311-cp311-manylinux_2_35_x86_64.whl#sha256=69d9414eb8a83f6f7c18dca604b67e68ba47c5c14a1acd24e20f29119a8748b3",
    "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/flex_gemm-latest/flex_gemm-1.0.0%2Bcu128torch2.7-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl#sha256=72767395875fc302f72ddbeeea46ddb457f10946106946057a54f2fcd3a52049",
    "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/o_voxel-latest/o_voxel-0.0.1%2Bcu128torch2.7-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl#sha256=de8273b04bcbc3e29006aa618dbe3538a386a247ba2b0ab8c09826b225c7b2ce",
)
# The three community wheels passed full SM120 GLB inference.
COMMUNITY_DEFAULT = True
# Rewritten by publish only after verified GitHub publication.
PUBLISHED_NATIVE_PRO6000 = {'key': '0a8ed33c829768be36b46bbec316f5961eb213584d8fafa06a9e93ec9a92f7ff', 'urls': ['https://github.com/xiaoqianran/modal-sprint3d/releases/download/wheels-py311-torch271-cu128-sm120-0a8ed33c829768be/sprint3d_cubvh-0.1.2-cp311-cp311-linux_x86_64.whl#sha256=3f2e21e8b97e5c6099af37a6ff453c3e3bd3d675d0634c11c50c68aabae9e26e', 'https://github.com/xiaoqianran/modal-sprint3d/releases/download/wheels-py311-torch271-cu128-sm120-0a8ed33c829768be/sprint3d_cumesh-0.0.1-cp311-cp311-linux_x86_64.whl#sha256=4227cc826060ec8c983cc8f26e9ccda6800144466716c4a1286de47a0e6c9911']}  # native-release-lock-pro6000
PUBLISHED_NATIVE_L40S = {}  # native-release-lock-l40s
PUBLISHED_NATIVE = PUBLISHED_NATIVE_PRO6000 if GPU_PROFILE == "pro6000" else PUBLISHED_NATIVE_L40S
NATIVE_NAMES = ("sprint3d_cubvh", "sprint3d_cumesh")
BUILD_RECIPE = "wheel-v2-notices"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def native_key() -> str:
    files = [ROOT / "native/build_native.sh", ROOT / "native/alias_rename.py",
             ROOT / "env/requirements-runtime.lock"]
    files += sorted((ROOT / "native").glob("*/patches/*.patch"))
    if len(files) < 5:
        raise RuntimeError("incomplete native source tree")
    manifest = {
        "recipe": BUILD_RECIPE, "platform": "linux-x86_64", "python": CLOUD_PYTHON,
        "torch": TORCH, "triton": TRITON, "cuda_image": CUDA_IMAGE, "gpu_arch": GPU_ARCH,
        "cxx11_abi": True, "compiler": "gcc/g++", "max_jobs": 4,
        "files": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n"))
                  for p in files},
    }
    return digest(json.dumps(manifest, sort_keys=True).encode())


def release_tag(key: str) -> str:
    return f"wheels-py311-torch271-cu128-sm{GPU_ARCH.replace('.', '')}-{key[:16]}"


def published_urls() -> tuple[str, ...]:
    if not PUBLISHED_NATIVE:
        return ()
    if PUBLISHED_NATIVE["key"] != native_key():
        return ()
    return tuple(PUBLISHED_NATIVE["urls"])


def url_hashes(urls: tuple[str, ...]) -> dict[str, str]:
    hashes = {}
    for url in urls:
        parsed = urlsplit(url)
        name = unquote(Path(parsed.path).name)
        checksum = parsed.fragment.removeprefix("sha256=")
        if not parsed.fragment.startswith("sha256=") or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise RuntimeError("wheel URL is missing its SHA-256 lock")
        if name in hashes:
            raise RuntimeError("duplicate wheel URL")
        hashes[name] = checksum
    return hashes


def wheel_hashes(directory: Path) -> dict[str, str]:
    paths = sorted(directory.glob("*.whl"))
    if len(paths) != 2 or any(sum(p.name.startswith(n + "-") for p in paths) != 1
                              for n in NATIVE_NAMES):
        raise RuntimeError("expected exactly the two Sprint3D native wheels")
    if any(not p.name.endswith("-cp311-cp311-linux_x86_64.whl") for p in paths):
        raise RuntimeError("unexpected native wheel ABI")
    return {p.name: file_sha256(p) for p in paths}


# The original native script is never edited in the repository. The temporary
# copy changes only its install_tree function: build a wheel, then install it.
_CAPTURE = r"""
from pathlib import Path
import os, re, subprocess
root = Path('/tmp/wheel-native')
script = root / 'build_native.sh'
s = script.read_text()
replacement = '''install_tree() {
  local src=$1
  "$PYTHON" -m pip wheel --no-deps --no-build-isolation --no-cache-dir --wheel-dir "$WHEEL_DIR" "$src"
  "$PYTHON" -m pip install --no-deps --no-index "$WHEEL_DIR"/*.whl
}'''
s, count = re.subn(r'(?ms)^install_tree\(\) \{.*?^\}', lambda _: replacement, s)
assert count == 1, 'upstream native installer changed'
script.write_text(s)
for p in root.rglob('*.patch'):
    p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
"""
# Retain notices from the actual pinned checkouts (including submodules).
_NOTICES = r"""
from pathlib import Path
import os
tree = Path('/tmp/native-wheel-build')
out = Path(os.environ['WHEEL_DIR']) / 'LICENSES.txt'
with out.open('w', encoding='utf-8') as f:
    for p in sorted(tree.rglob('*')):
        if p.is_file() and '.git' not in p.parts and p.name.upper().startswith(('LICENSE','COPYING','NOTICE','COPYRIGHT')):
            f.write('\n--- ' + p.relative_to(tree).as_posix() + ' ---\n')
            f.write(p.read_text(encoding='utf-8', errors='replace'))
            f.write('\n')
assert out.stat().st_size > 0, 'no upstream license notices captured'
"""


def bundle_notices(path: Path, notices: bytes) -> None:
    """Add the complete notices to a built wheel, preserving compiled bytes."""
    temporary = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as updated:
        records = [n for n in original.namelist() if n.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise RuntimeError("invalid wheel RECORD")
        record = records[0]
        notice = record.rsplit("/", 1)[0] + "/licenses/THIRD_PARTY_LICENSES.txt"
        rows = [row for row in csv.reader(io.StringIO(original.read(record).decode()))
                if row[0] not in (record, notice)]
        for info in original.infolist():
            if info.filename not in (record, notice):
                updated.writestr(info, original.read(info))
        updated.writestr(notice, notices)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(notices).digest()).decode().rstrip("=")
        rows += [[notice, "sha256=" + encoded, str(len(notices))], [record, "", ""]]
        buffer = io.StringIO(newline="")
        csv.writer(buffer, lineterminator="\n").writerows(rows)
        updated.writestr(record, buffer.getvalue().encode())
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(temporary) as updated:
        assert updated.testzip() is None
        for name in original.namelist():
            if name not in (record, notice):
                assert original.read(name) == updated.read(name), name
    temporary.replace(path)


def native_source_commit() -> str:
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "native"],
                                     cwd=ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", commit, "--", "native"], cwd=ROOT, check=True)
    return commit


def source_references() -> str:
    return "\n".join((
        "https://github.com/JeffreyXiang/cubvh/tree/ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70",
        "https://github.com/JeffreyXiang/CuMesh/tree/12289e1062f0603f2f0d0771b02e1395d247f26f",
        "https://gitlab.com/libeigen/eigen/-/tree/e63d9f6ccb7f6f29f31241b87c542f3f0ab3112b",
        f"https://github.com/{REPO}/tree/{native_source_commit()}/native",
    ))


def distribution_notices(raw: bytes) -> bytes:
    header = ("NON-COMMERCIAL RESEARCH OR EVALUATION ONLY.\n"
              "Includes NVIDIA-licensed cubvh code; see the complete license below.\n"
              "Corresponding sources (pinned upstream and patch files):\n"
              + source_references() + "\n\n")
    return header.encode() + raw


def native_wheel_image(wheel_base):
    """One immutable wheel layer per patched extension, shared by deploy/build."""
    image = (wheel_base.add_local_dir(ROOT / "native", "/tmp/wheel-native", copy=True,
                                     ignore=["build", "**/__pycache__"])
             .run_commands("python - <<'PY'\n" + _CAPTURE + "\nPY"))
    for target in ("cubvh", "cumesh"):
        image = image.run_commands(
            f"set -e; export WHEEL_DIR=/opt/wheels/{target}; mkdir -p \"$WHEEL_DIR\""
            f" && WORK_DIR=/tmp/native-wheel-build bash /tmp/wheel-native/build_native.sh --only {target}",
            "python - <<'PY'\n" + f"import os; os.environ['WHEEL_DIR']='/opt/wheels/{target}'\n"
            + _NOTICES + "\nPY",
            "rm -rf /tmp/native-wheel-build",
        )
    return image


def collect_wheels():
    base = Path("/opt/wheels")
    return {str(p.relative_to(base)): p.read_bytes()
            for p in base.glob("*/*") if p.is_file()}


def read_manifest(directory: Path, key: str) -> dict:
    saved = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (saved["key"] != key or saved.get("gpu_arch") != GPU_ARCH
            or saved["sha256"] != wheel_hashes(directory)
            or digest((directory / "THIRD_PARTY_LICENSES.txt").read_bytes()) != saved["licenses_sha256"]):
        raise RuntimeError("wheel cache does not match its manifest")
    return saved


def build(directory: Path) -> dict:
    key = native_key()
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        return read_manifest(directory, key)
    if urls := published_urls():
        # A fresh checkout can reuse the existing immutable Release, not build again.
        expected = url_hashes(urls)
        with TemporaryDirectory() as tmp:
            fetched = Path(tmp)
            gh("release", "download", release_tag(key), "--repo", REPO, "--dir", tmp,
               "--pattern", "*.whl", "--pattern", "manifest.json",
               "--pattern", "THIRD_PARTY_LICENSES.txt", "--pattern", "verification.json")
            saved = read_manifest(fetched, key)
            if saved["sha256"] != expected:
                raise RuntimeError("published wheel hash differs from the locked release")
            for p in fetched.iterdir():
                (directory / p.name).write_bytes(p.read_bytes())
        return read_manifest(directory, key)

    import modal
    from modal_app import wheel_base

    image = native_wheel_image(wheel_base)
    app = modal.App("modal-sprint3d-wheel-build")

    collect = app.function(image=image, cpu=1, memory=1024, timeout=120)(collect_wheels)

    with modal.enable_output(), app.run():
        assets = collect.remote()
    notices = []
    for name, data in sorted(assets.items()):
        path = Path(name)
        if path.suffix == ".whl":
            (directory / path.name).write_bytes(data)
        elif path.name == "LICENSES.txt":
            notices.append(path.parent.name + "\n" + data.decode("utf-8"))
    if len(notices) != 2:
        raise RuntimeError("missing license notices")
    for p in sorted(ROOT.glob("LICENSE*")) + sorted(ROOT.glob("NOTICE*")):
        if p.is_file():
            notices.append(p.name + "\n" + p.read_text(encoding="utf-8", errors="replace"))
    license_data = distribution_notices("\n\n".join(notices).encode())
    for wheel in directory.glob("*.whl"):
        bundle_notices(wheel, license_data)
    (directory / "THIRD_PARTY_LICENSES.txt").write_bytes(license_data)
    manifest = {"key": key, "tag": release_tag(key), "torch": TORCH, "python": CLOUD_PYTHON,
                "cuda_image": CUDA_IMAGE, "gpu_arch": GPU_ARCH, "triton": TRITON, "sha256": wheel_hashes(directory),
                "licenses_sha256": digest(license_data)}
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def kernel_cache_key() -> str:
    """Invalidate executable cache seeds when runtime/build or model sources change."""
    adapter = (ROOT / "modal_app.py").read_text(encoding="utf-8")
    recipe = adapter.split("# 2. Build CUDA dependencies", 1)[1].split("# Only these cheap runtime mounts", 1)[0]
    files = [ROOT / "weights/sources.json", ROOT / "env/patches/utils3d-moge2-compat.patch"]
    files += sorted((ROOT / "src/sprint3d").rglob("*.py"))
    return digest(json.dumps({
        "format": "sprint3d-kernel-seed-v1",
        "native_key": native_key(), "native_urls": published_urls(),
        "runtime": [GPU, GPU_ARCH, CLOUD_PYTHON, CUDA_IMAGE, TORCH_UPGRADE, FA2_WHEEL,
                    NATTEN_WHEEL, NVDIFFRAST_WHEEL, COMMUNITY_WHEELS],
        # CPU thread count 4/8 shares the validated GPU kernel seed.
        # Keep the original key for existing immutable cache artifacts.
        "adapter_runtime": ["CPU = 8" if line in ("CPU = 4", "CPU = 8") else line
                            for line in adapter.splitlines()
                            if line.startswith(("PIXAL_COMMIT =", "NAF_COMMIT =", "CPU ="))],
        "image_recipe": digest(recipe.encode()),
        "sources": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n"))
                    for p in files},
    }, sort_keys=True).encode())


def verification_key() -> str:
    files = [ROOT / "modal_app.py", ROOT / "weights/sources.json", ROOT / "env/requirements-runtime.lock"]
    files += sorted((ROOT / "src/sprint3d").rglob("*.py"))
    return digest(json.dumps({
        "gpu": [GPU, GPU_ARCH, native_key()],
        "files": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n"))
                  for p in files},
        "wheels": [FA2_WHEEL, NATTEN_WHEEL, NVDIFFRAST_WHEEL,
                   *COMMUNITY_WHEELS] if COMMUNITY_DEFAULT else [FA2_WHEEL, NATTEN_WHEEL, NVDIFFRAST_WHEEL],
    }, sort_keys=True).encode())


def record_verification(directory: Path, manifest: dict, output: Path) -> dict:
    receipts = sorted(output.glob("*/result.json"))
    if not receipts:
        raise RuntimeError("no validated GLB receipts")
    results = []
    for receipt in receipts:
        result = json.loads(receipt.read_text(encoding="utf-8"))
        if result.get("native_wheel_hashes") != manifest["sha256"]:
            raise RuntimeError("smoke did not use the requested wheels")
        if not result.get("smoke", {}).get("passed"):
            raise RuntimeError("full GLB validation missing")
        actual = file_sha256(receipt.parent / "output.glb")
        if actual != result["sha256"]:
            raise RuntimeError("smoke GLB hash mismatch")
        results.append({"job_id": result["job_id"], "glb_sha256": actual,
                        "smoke": result["smoke"], "timings": result["timings"],
                        "stats": result["stats"], "load_s": result["load_s"],
                        "delivery_timings": result.get("delivery_timings", {}),
                        "local_timings": result.get("local_timings", {}),
                        "instance_id": result.get("instance_id"),
                        "benchmark_group": result.get("benchmark_group")})
    evidence = {"key": manifest["key"], "verification_key": verification_key(),
                "wheel_sha256": manifest["sha256"], "results": results}
    (directory / "verification.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence


def verify(directory: Path, manifest: dict, output: Path | None = None) -> dict:
    """Full original-quality inference with exactly the wheels being published."""
    if output is not None:
        return record_verification(directory, manifest, output)
    env = dict(os.environ, SPRINT3D_NATIVE_WHEEL_DIR=str(directory.resolve()),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with TemporaryDirectory() as temporary:
        subprocess.run([sys.executable, "-m", "modal", "run", "modal_app.py::main",
                        "--count", "1", "--delivery", "volume", "--download",
                        "--output", temporary], cwd=ROOT, env=env, check=True)
        return record_verification(directory, manifest, Path(temporary))


def gh(*args: str, check: bool = True):
    return subprocess.run(["gh", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=check)


def reuse_published_release(directory: Path, manifest: dict) -> bool:
    urls = published_urls()
    if not urls:
        return False
    if url_hashes(urls) != manifest["sha256"]:
        raise RuntimeError("published lock differs from local manifest")
    release = json.loads(gh("release", "view", manifest["tag"], "--repo", REPO,
                            "--json", "isDraft,assets,url").stdout)
    if release["isDraft"]:
        raise RuntimeError("locked release is still a draft")
    actual = {asset["name"]: asset.get("digest") for asset in release["assets"]}
    expected = {name: "sha256:" + sha for name, sha in manifest["sha256"].items()}
    expected.update({name: "sha256:" + digest((directory / name).read_bytes())
                     for name in ("manifest.json", "THIRD_PARTY_LICENSES.txt")})
    if any(actual.get(name) != value for name, value in expected.items()):
        raise RuntimeError("published assets differ from the locked release")
    if not actual.get("verification.json", "").startswith("sha256:"):
        raise RuntimeError("published release is missing verification evidence")
    print("Reused immutable release:", release["url"], flush=True)
    return True


def publish(directory: Path, manifest: dict) -> None:
    """No clobber; publish only a complete, hash-verified draft."""
    if wheel_hashes(directory) != manifest["sha256"]:
        raise RuntimeError("wheel bytes changed")
    evidence = json.loads((directory / "verification.json").read_text(encoding="utf-8"))
    if (evidence.get("key") != manifest["key"] or evidence.get("wheel_sha256") != manifest["sha256"]
            or evidence.get("verification_key") != verification_key()
            or not evidence.get("results") or not all(r.get("smoke", {}).get("passed") for r in evidence["results"])):
        raise RuntimeError("publication requires current exact-wheel GLB verification")
    notices = (directory / "THIRD_PARTY_LICENSES.txt").read_bytes()
    if digest(notices) != manifest["licenses_sha256"] or b"3.3 Use Limitation" not in notices:
        raise RuntimeError("required NVIDIA license notice missing")
    tag = manifest["tag"]
    files = [directory / n for n in manifest["sha256"]]
    files += [directory / n for n in ("manifest.json", "THIRD_PARTY_LICENSES.txt", "verification.json")]
    release = gh("release", "view", tag, "--repo", REPO, "--json", "isDraft,assets", check=False)
    if release.returncode:
        if "not found" not in release.stderr.lower():
            raise RuntimeError(release.stderr)
        notes = ("Non-commercial research/evaluation only. Includes NVIDIA-licensed cubvh code. "
                 "Complete notices are bundled in each wheel and attached separately.\n\n"
                 "Corresponding sources:\n" + source_references() + "\n\n"
                 "See manifest and verification assets for runtime compatibility and GLB results.")
        gh("release", "create", tag, "--repo", REPO, "--draft", "--title", tag,
           "--target", native_source_commit(), "--latest=false", "--notes", notes)
    # Read release assets through GitHub REST, including the server SHA-256.
    def remote():
        raw = gh("api", "--paginate", f"repos/{REPO}/releases?per_page=100",
                 "--jq", f'.[] | select(.tag_name=="{tag}")').stdout
        if not raw.strip():
            raise RuntimeError("release not found after create")
        return json.loads(raw)

    current = remote()
    existing = {a["name"]: a for a in current["assets"]}
    for p in files:
        expected = "sha256:" + file_sha256(p)
        if p.name in existing:
            if existing[p.name].get("digest") != expected:
                raise RuntimeError(f"remote asset collision: {p.name}")
        else:
            if not current["draft"]:
                raise RuntimeError("refusing to modify a published release")
            gh("release", "upload", tag, str(p), "--repo", REPO)
    current = remote()
    actual = {a["name"]: a.get("digest") for a in current["assets"]}
    if any(actual.get(p.name) != "sha256:" + file_sha256(p) for p in files):
        raise RuntimeError("GitHub asset digest verification failed")
    if current["draft"]:
        gh("release", "edit", tag, "--repo", REPO, "--draft=false", "--latest=false")
    urls = [f"https://github.com/{REPO}/releases/download/{tag}/{n}#sha256={h}"
            for n, h in sorted(manifest["sha256"].items())]
    lock = {"key": manifest["key"], "urls": urls}
    path = ROOT / "modal_wheels.py"
    s = path.read_text(encoding="utf-8")
    symbol = "PUBLISHED_NATIVE_" + GPU_PROFILE.upper()
    marker = "native-release-lock-" + GPU_PROFILE
    s, count = re.subn(rf"(?m)^{symbol} = .*  # {marker}$",
                       lambda _: f"{symbol} = {lock!r}  # {marker}", s)
    if count != 1:
        raise RuntimeError("published wheels lock marker missing")
    path.write_text(s, encoding="utf-8", newline="\n")
    print(f"https://github.com/{REPO}/releases/tag/{tag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "publish"))
    parser.add_argument("--license-reviewed", action="store_true",
                        help="confirm redistribution review of captured third-party licenses before public release")
    parser.add_argument("--verified-output", type=Path, help="record already completed exact-wheel smoke receipts")
    args = parser.parse_args()
    if args.action == "publish" and not args.license_reviewed:
        parser.error("public publication requires --license-reviewed")
    directory = ROOT / ".wheel-cache" / native_key()
    manifest = build(directory)
    print(json.dumps(manifest, indent=2), flush=True)
    if args.action == "publish" and reuse_published_release(directory, manifest):
        return
    if args.action in ("verify", "publish"):
        evidence_path = directory / "verification.json"
        if args.verified_output is not None:
            verify(directory, manifest, args.verified_output)
        elif evidence_path.exists():
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            if (evidence.get("key") != manifest["key"] or evidence.get("wheel_sha256") != manifest["sha256"]
                    or evidence.get("verification_key") != verification_key()):
                verify(directory, manifest)
        else:
            verify(directory, manifest)
    if args.action == "publish":
        publish(directory, manifest)


if __name__ == "__main__":
    main()
