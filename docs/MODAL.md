# Modal deployment (no Conda)

The original Conda installer remains available for local research. Modal uses
a CUDA 12.8.1 devel image, Python 3.11, the latest workspace image builder,
the upstream pinned runtime lock, and pinned native build scripts. Official
FlashAttention-2 and NATTEN wheels are installed without source fallback;
the actual SM120 CUDA kernels are tested in an image-build step before the
custom extensions are compiled. Nvdiffrast v0.4.0 uses a hash-locked community
wheel candidate (same upstream version) with a real CUDA rasterization probe.
The remaining source extensions explicitly use GCC/G++ for compilation and
linking; this avoids the Modal Python sysconfig's missing clang++ linker.
The initial Torch 2.7.0/NATTEN 0.21.0 combination passed attention probes,
but Triton 3.3.0 failed on SM120 during real sparse convolution. The Modal
runtime now uses Torch 2.7.1+cu128, torchvision 0.22.1 and Triton 3.3.1
without changing the upstream lock. Hopper-only FlashAttention-3 is not built.
The lightweight CPU downloader and Modal CLI use Python 3.12. The full
inference image uses Python 3.11. The upstream Conda research environment
remains Python 3.10.21; the package metadata supports both Python 3.10 and 3.11.
Do not install the Modal SDK into the Python 3.10 research environment: Modal
1.6.4 warns that Python 3.10 support is ending, and Modal 1.7 removes it.
Use the Python 3.12 `.venv-client` for deployments and a Python 3.11 test
environment for tests that import the Modal adapter.

Create the Python 3.11 test environment from the repository root:

```bash
uv venv --python 3.11 .venv-test
uv pip install --python .venv-test/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -e '.[test]' -r requirements-modal.txt
.venv-test/bin/python -m pytest -q tests eval/tests
```

## Validated GPU compatibility (2026-11-28)

On Modal RTX PRO 6000 Blackwell Server Edition (SM120), Python 3.11.17:

| Runtime | FlashAttention 2.8.3 | NATTEN 0.21.0 | nvdiffrast 0.4.0 |
| --- | --- | --- | --- |
| Torch 2.7.0+cu128 / torchvision 0.22.0 | CUDA dense + varlen pass | CUDA na2d pass | CUDA rasterization pass |
| Torch 2.7.1+cu128 / torchvision 0.22.1 | CUDA dense + varlen pass, numerical comparison to SDPA | Same torch270cu128 wheel: CUDA na2d pass | Same wheel: CUDA rasterization pass |

The 2.7.1 probe upgraded only Torch and torchvision in a copy of the cached
2.7.0 image; it did not recompile these three wheels. NATTEN's package metadata
requires torch without a patch-version constraint. The official wheel index
does not list a dedicated torch271cu128 asset. This is observed compatibility
for the tested kernels, not a general ABI guarantee.

Evidence: 2.7.0 attention image `im-LkhMlkDZO6Z35jb11jxQ6r`;
raster image `im-Fl74S6yW6dO5hleiHFH48o`; isolated 2.7.1 probe image
`im-UzkgYpZEa59ktsztclZicw`. The fixed-commit FlexGEMM 2.7.0 layer
`im-pdGsZ3Llt6Skb64QszvpIm` also built successfully with GCC/G++.

The later end-to-end test revealed a real SM120 matmul bug in Triton 3.3.0.
The Modal-only runtime uses the paired Torch 2.7.1 / Triton 3.3.1 official
wheels to address it; full inference with that pair has passed. Do not silently
upgrade Torch, or use a floating wheel URL without a digest.

Full model loading, the remaining custom extensions, and original-quality GLB
validation are separate acceptance gates; the kernel probes alone do not
certify the complete inference pipeline.

## Validated prebuilt wheel dependencies

The three Linux cp311/torch2.7/cu128 assets from PozzettiAndrea/cuda-wheels
are pinned by SHA-256 in `modal_wheels.py`.
CuMesh, FlexGEMM and o-voxel were installed together in 9.90 s in Modal
image `im-ugX4GFoTCPNbnGsFdVaFj3`, overlaying the cached source-built image.
The GPU import check passed (image `im-Ody59v3lJyzt0J0i0Gzptz`).
The release builds are not proven identical to the original pinned commits.
However, all three community wheels passed the original-quality GLB smoke
on Torch 2.7.1 / Triton 3.3.1 and are now the Modal default. Native extension
publication requires a separate smoke using the exact exported wheel bytes.

The final dependency import test must run on a GPU: FlexGEMM initializes the
Triton active driver on import. A CPU-only import step fails despite a valid
compiled wheel. The corrected GPU import check passed for the source-built
image as well.

## Native wheel build and publication

All Modal-specific binary dependency definitions and the release workflow live
in `modal_wheels.py`; the upstream native build script and project layout are
unchanged. A temporary copy of the native installer in the Modal image emits
the two patched Wheels and installs them. Each build layer is cached; only the
Wheel bytes and license notices are fetched to the ignored local
`.wheel-cache/<build-key>/` directory. No extra Volume or long-lived CPU
service is used.

Run from the repository root with the local Modal SDK environment:

```powershell
.venv-client\Scripts\python.exe modal_wheels.py build
.venv-client\Scripts\python.exe modal_wheels.py verify
# Only after reviewing the captured upstream/submodule redistribution licenses:
.venv-client\Scripts\python.exe modal_wheels.py publish --license-reviewed
```

The build key includes pinned runtime lock, native installer, aliasing code,
patch hashes, Python, Torch, CUDA image, GPU architecture and build recipe.
Verify runs the original-quality GPU smoke with the exact built Wheel hashes.
Publish creates a draft GitHub Release, uploads immutable assets, checks the
server's SHA-256 digests, then publishes and writes the exact URLs and build
key into `modal_wheels.py`. A matching release is reused; a changed native
build key requires new assets. No GitHub credential is sent to Modal.

The first publication is gated on full GLB acceptance and license review.
The native wheels include complete upstream and submodule license notices,
including the NVIDIA non-commercial research/evaluation restriction.
A matching published Release is now the default. If the native build key
changes, the original native build remains the bootstrap path.

## First successful end-to-end run (2026-11-28)

Modal app: https://modal.com/apps/huaianer/main/ap-GavnChGVol1lDmEQKME6ZW

- RTX PRO 6000 Blackwell, Python 3.11, Torch 2.7.1+cu128, Triton 3.3.1.
- Community FlexGEMM, CuMesh and o-voxel; original source-built patched extensions.
- Input: upstream 11_img.png, seed 0.
- Model load: 77.019 s; pipeline wall time: 82.799 s.
- GLB: 69,567,396 bytes, 945,651 faces, 4096 x 4096 textures, PBR.
- Peak CUDA allocated memory: 36,134.9 MiB.
- GLB SHA-256: 7e71fa88570c9fe5fa773e14af3d7b15100e9a1291dd1c8961fdd2acb9522710.

| Stage | Seconds |
| --- | ---: |
| Preprocess | 0.441244 |
| Camera | 9.580525 |
| Structure conditioning | 0.164771 |
| Structure initial noise | 0.000231 |
| Structure rollout | 2.195398 |
| Structure decode support | 0.078234 |
| Low-res conditioning | 0.407514 |
| Low-res initial noise | 0.000294 |
| Low-res rollout | 0.243160 |
| High-res upsample support | 44.255032 |
| High-res conditioning | 0.311880 |
| High-res initial noise | 0.005187 |
| High-res rollout | 1.141000 |
| Shape decode | 18.395672 |
| Shape fill holes | 0.032466 |
| Texture condition (overlapped) | 0.145531 |
| Texture rollout (overlapped) | 2.624223 |
| Texture decode (overlapped) | 0.917789 |
| GLB finish (within to_glb) | 0.001246 |
| GLB bake/finalize (within to_glb) | 0.641411 |
| Mesh/texture/bake critical path | 4.672885 |
| GLB export | 0.229854 |
| End-to-end | 82.345942 |
| Critical-path accounted | 82.155347 |
| Residual | 0.190595 |

Do not sum overlapping timings. First-inference measurements include JIT and
autotuning costs; they are not warm performance.

## GPU profiles and reusable build layers

The default is `l40s` (SM89). `pro6000` (SM120) remains an independent rollback
profile. Both configuration files are versioned in `env/gpu-*.json`. Set
`SPRINT3D_GPU_PROFILE=pro6000` before deploy to explicitly select the old GPU.
The CUDA/Python/Torch/Triton versions currently match, so a single shared parent
image contains all GPU-independent installation steps and community wheels.
Only the target architecture, custom CUDA wheel layers, hardware validation and
runtime configuration branch from the common image.

The original SM120 GitHub release lock remains unchanged. A missing SM89 lock
builds the two pinned native wheels in separate immutable Modal image layers;
`modal_wheels.py build` reuses those layers and collects the wheel files and
notices into the architecture-specific `.wheel-cache/<native_key>` directory.
Production may install a verified local manifest via `SPRINT3D_NATIVE_WHEEL_DIR`.
Neither profile can reuse the other's native key or executable kernel seed.
Public publication remains gated on exact-wheel GLB validation and license
review; a successful local/Modal build alone does not publish a release.

```powershell
$env:SPRINT3D_GPU_PROFILE = "l40s"
.venv\Scripts\python.exe modal_wheels.py build
.venv\Scripts\python.exe -m modal deploy modal_app.py::app
# Rollback: set SPRINT3D_GPU_PROFILE to pro6000 before deploy.
```

## Single-container benchmark

```powershell
$key = .venv\Scripts\python.exe -c "import modal_wheels as w; print(w.native_key())"
$env:SPRINT3D_NATIVE_WHEEL_DIR = (Resolve-Path (Join-Path .wheel-cache $key)).Path
.venv\Scripts\python.exe -m modal run modal_app.py::main --same 6 --varied 10 --output outputs/benchmark
.venv\Scripts\python.exe modal_wheels.py verify --verified-output outputs/benchmark
```

The benchmark uses one remote call and one model instance, unique job IDs,
one cold request, five repeats, and up to ten additional distinct bundled
samples. Each GLB is validated for face count, 4096 texture and PBR; local
download verifies SHA-256. The summary explicitly records actual sample
counts and instance IDs; a smaller sample set is not reported as ten.
Each local result records input validation, volume reload, PNG normalization,
pipeline stages, artifact integrity, publication/commit, download and local
validation. Historical receipts retain the old separate hash/copy/two-commit
timings; the new delivery v2 timings are described below. Post-commit duration
is returned to the caller and written to its local receipt, not committed again.
The per-result submit-to-verified timing in a batch includes the batch
completion wait and earlier downloads, not independent single-job latency.

### Exact native-wheel acceptance (2026-11-28)

Published immutable wheel release: https://github.com/xiaoqianran/modal-sprint3d/releases/tag/wheels-py311-torch271-cu128-sm120-0a8ed33c829768be

Both uploaded Wheel SHA-256 values were verified by the GitHub asset API;
manifest, complete notices, and exact-wheel GLB verification are attached.

Modal app: https://modal.com/apps/huaianer/main/ap-YHZRgaSUHQC0xlb5V1ZRCR

The dedicated native-wheel source build took 70.38 s (cubvh) and 362.40 s
(CuMesh). Installing both prepared wheels, including SHA-256 verification,
took 4.87 s in image im-EvkVmaxuQROb2AG4UlTkaE. The GPU import check took
11.77 s in image im-ivwhvGiJRcXRrQn5SS6Rx0. No CUDA source build was performed
for the inference image. The complete notices are bundled in both wheels.

Single instance 3e246bf51e62484daa24f9c6c35e2507, seed 0, same 11_img.png:

| Request | Inference (s) | Remote including delivery (s) | Faces |
| --- | ---: | ---: | ---: |
| Cold | 82.794958 | 88.371372 | 945545 |
| Warm 1 | 7.483058 | 11.853880 | 943175 |
| Warm 2 | 7.388315 | 11.099735 | 945023 |
| Warm 3 | 7.366315 | 11.097849 | 943905 |
| Warm 4 | 7.371978 | 11.051489 | 946517 |
| Warm 5 | 7.394414 | 11.636617 | 943095 |

Model load 72.901 s; complete enter 73.321 s; warm median 7.388315 s.
Every same-image result passed the original face/texture/PBR check.
Output face counts vary slightly; this is not a byte-identical parity claim.
The first exact-wheel GLB was independently downloaded and parsed on PC2:
69,566,872 bytes, 945,545 faces, both PBR textures 4096 x 4096, SHA-256
7f97873ee5499c72b5d10945e8966e4d25430dee2b268e7f1886bccf49c929b1.
Download 9.403586 s; local hash and GLB validation 0.063420 s.

### Different-input benchmark (same instance)

| Sample | Inference (s) | Remote including delivery (s) | Faces |
| --- | ---: | ---: | ---: |
| 12_img.png | 24.893762 | 28.971223 | 982928 |
| 17_img.png | 8.574822 | 11.114822 | 982046 |
| 1_img.png | 23.134653 | 25.341211 | 988339 |
| 21_img.png | 13.231892 | 15.421319 | 991861 |
| 4_img.png | 7.652888 | 10.049860 | 945251 |
| 6_img.png | 9.966018 | 13.948289 | 963622 |
| 7_img.png | 5.122765 | 9.716254 | 996800 |
| 9_img.png | 10.146286 | 12.360190 | 987755 |
| s_15_img.png | 7.456615 | 10.216636 | 984621 |
| s_16_img.png | 5.222443 | 7.617262 | 952683 |

All ten distinct samples and six same-image requests passed the remote GLB
validation (16/16). Different-input median 9.270420 s;
mean 11.540214 s; range 5.122765–24.893762 s.
Cold-input compilation/tuning overhead can recur at new shapes: 12_img.png
spent 15.759385 s in support upsampling, and 1_img.png spent 8.519367 s in
upsampling and 9.251791 s in shape decoding. A warm container alone is not
a guarantee of warm kernels for every input. The full per-stage records
and client download timings are generated under outputs/benchmark-20261128/.

### Completed local delivery baseline

All 16 GLBs were downloaded and verified on PC2 (1,199,953,924 bytes).
Serial client downloads took 191.4922258 s, with a per-file median of
10.9541276 s. Local validation median was 0.10045025 s. Remote total
request median (including artifact persistence) was 11.37571959 s.
Input preparation median was 1.86693930 s. The complete local receipts and
aggregate are in outputs/benchmark-20261128/benchmark.json.

### Delivery and input normalization optimization

Four existing GLBs were downloaded twice per mode, alternating 1/4/4/1
workers. Each transfer streamed SHA-256 and checked exact byte length:

| Workers | Batch wall time (s) |
| --- | ---: |
| 1 | 75.331208 |
| 4 | 31.638034 |
| 4 | 60.763817 |
| 1 | 49.893606 |

Mean wall time 62.612407 s (one worker) vs 46.200925 s (four workers),
26.21% lower in this small test. Network variance is substantial; this is
not a guaranteed speedup. Default four concurrent client downloads,
bounded by available results; override with --download-workers 1..8.
Hashing is integrated into the transfer, and failed partial files are
removed before publication.

For plain, non-interlaced 8-bit RGB/RGBA PNGs, the adapter verifies the file
with Pillow and additionally rejects ancillary chunks, extra bytes and
other representations, then copies the original PNG bytes rather than
decode/re-encode. Everything else retains the upstream-compatible
normalization path. Four original sample images were decoded and checked
pixel-for-pixel against Pillow's normalized PNG. On PC2, default level-6
encoding alone took approximately 0.993 s (11_img.png), 1.321 s (12_img.png),
0.163 s (17_img.png), and 0.022 s (1_img.png); representation checking took
under 1 ms for all four. The input file may be slightly larger than the
re-encoded PNG; no lossy compression or resolution change is applied.
Cloud measurements are still required to quantify the end-to-end gain.

### GitHub-only native wheel installation

With the local wheel override unset, the default image installed both exact
hash-locked GitHub release wheels in 8.47 s (im-RKEIXzXWiZJA44DQj7VZxy).
GPU dependency imports passed in 6.49 s (im-aXy31c6zMEJ74O7A2cfC0L).
The complete image build returned im-BRQ5C7PGkabr8tS7nFXXTM in 63.400 s
(reusing existing base layers, no CUDA source compilation). Repeated publish
verified and reused the immutable GitHub release without rebuilding or uploading.

## Cross-container kernel cache (2026-11-28)

Exact published-wheel environment, RTX PRO 6000, seed 0; three independent
container instances, identical two public sample images.
App: https://modal.com/apps/huaianer/main/ap-KzkB97qjC6dwcEi0p7jWRx

| Cache mode | Restore (s) | 11_img.png e2e (s) | 12_img.png e2e (s) |
| --- | ---: | ---: | ---: |
| Empty | 0 | 81.121427 | 25.142776 |
| Triton only | 1.704494 | 62.810130 | 26.006223 |
| Triton + CUDA + FlexGEMM | 1.200517 | 26.417546 | 9.425847 |

All six GLBs passed remote quality checks and local SHA-256. For each input,
camera parameters, HR token counts, resolution, and original decoded mesh
face counts matched across modes. Final remeshed face counts varied (including
982642 vs 931792 for 12_img.png); this is not byte-identical or a visual
quality parity claim. The original export settings were unchanged.

For 11_img.png, HR support upsampling decreased from 44.498309 s to
0.533934 s and shape decode from 18.432227 s to 0.549627 s. Camera latency
rose from 8.277493 s to 14.818160 s on the combined-cache worker, and its
CUDA driver cache grew from 63 to 117 files. Driver-dependent cache reuse
is not guaranteed. These comparisons do not isolate CUDA cache benefits
from FlexGEMM autotune benefits.

The baseline created 515 Triton files (25,528,779 bytes), 63 CUDA cache
files (149,943,858 bytes), and FlexGEMM JSON (49,358 bytes). Gzip archive
38,076,599 bytes; save including Volume commit 2.491271 s.
SHA-256: 269f71d9052dbdf4f04e8d7c957f95e0923e0ed562869d5585c23c77dd9a9ba1.
The production seed is content-addressed in the existing artifacts Volume:

    kernel-cache/4d47fc6c92c29fb60b8e96cc252b136ff488c5e245605ae0da0f46ceb2e64ea9/269f71d9052dbdf4f04e8d7c957f95e0923e0ed562869d5585c23c77dd9a9ba1.tar.gz

The final fingerprint includes the exact GPU, runtime, published native
wheel hashes, original sources, image build recipe, Pixal3D source commit,
and CPU configuration. The final alias was verified by streaming the
entire 38,076,599-byte archive and matching its SHA-256; the actual GPU
integration test used the same bytes under the earlier fingerprint.
At startup the seed is restored into private /tmp directories before
importing CUDA/FlexGEMM. No shared mutable cache, background scanner,
extra Volume or per-request cache upload. Missing, incompatible or corrupt
seeds fall back to normal inference. A new workspace without this Volume
seed also falls back. Set SPRINT3D_DISABLE_KERNEL_CACHE=1 to disable.
Seed coverage is limited to tested inputs; new shapes may still tune.
Cache seed refresh is an explicit experimental operation, not an automatic
production task.

### Kernel seed restore: CPU-only check (2026-12-24)

The restore verifies the compressed archive SHA-256 before extraction, then
validates all members while extracting selected entries into a private staging
directory. This avoids rewinding and decompressing the gzip a second time; a bad
entry late in the archive still prevents installation of any staged cache.

Against `795fb69`, PC2 WSL/Linux Python 3.12 restored the same synthetic seed
(289 files, 37,325,136 compressed bytes / 182,452,226 expanded bytes) in
0.224 s vs 0.358 s median, including checksum and installation. After one
warm-up per version, four measured runs per version were interleaved; all
restored file hashes matched. A smaller Windows fixture (12.84 MB compressed)
showed no improvement: 0.359 s vs 0.329 s. Neither is a Modal GPU startup or
inference measurement.

A subsequent Modal CPU-only run (ap-HssTRsORVIavyxrO0ts4H7, 2 vCPU,
1 GiB, Python 3.12) used a temporary Volume holding a 35,954,085-byte synthetic
archive (175,521,751 bytes expanded, 579 files). With four measured restores
per implementation after warm-ups, median old/new restore was 1.366586 s /
1.368537 s: no meaningful wall-clock improvement in the cloud. Every file
matched its original SHA-256 on every restore; wrong SHA and a late unsafe
unselected member were both rejected without installing any cache. The App
was stopped, the Volume contents were recovered and verified before deleting
it, and no GPU was requested. This is an algorithmic removal of redundant
decompression, not a demonstrated production latency improvement. No GPU
trial was possible because the checked Modal workspaces did not contain the
required existing Sprint3D weight release.

The older RTX PRO 6000 results above do not establish seed coverage for the
current source. At this revision the default L40S profile has no published
native-wheel lock; PRO 6000 selects two published native wheels, but its
kernel fingerprint no longer matches the published seed. Neither selects a
prebuilt kernel seed by default. To inspect a specific checkout and profile
without starting Modal, set `SPRINT3D_GPU_PROFILE` to `l40s` or `pro6000` and
run `python -c "import modal_wheels as w, modal_app as m; print(w.GPU_PROFILE, len(w.published_urls()), w.kernel_cache_key(), m.selected_kernel_seed())"`.
Do not rebind an old archive to the new key; capture and validate a matching
seed in a separate trial first.

### Integrated adapter regression

App: https://modal.com/apps/huaianer/main/ap-rnrHFW94xXz1skrt9z93SN
Restore 2.903141 s; load 71.172913 s; enter 74.671 s.
No native recompile; environment-only image layer took 2.42 s.

| Sample | Inference (s) | Input prepare (s) | Remote total (s) | Faces |
| --- | ---: | ---: | ---: | ---: |
| 11_img.png | 26.235915 | 0.029208 | 27.910343 | 946407 |
| 12_img.png | 8.985081 | 0.028107 | 10.652554 | 932746 |

Both passed original GLB checks and concurrent local streaming SHA-256.
Client network was unusually slow in this run (56.454 s for two parallel
downloads); no guaranteed transfer-speed claim is made. The original
1.985 s / 1.910 s PNG normalization is reduced to roughly 0.03 s for
these exact plain PNGs. All stage timings and receipts are in
outputs/cache-trial-20261128 and outputs/cache-integrated-20261128.

### GPU Snapshot exploratory trial

Separate deployed app, no production snapshot setting changed.
Initial model load 91.702689 s, warmup 83.891793 s, first remote call wall
210.177164 s, first inference 7.465309 s. The second container restored
the same capture ID (c5fb945a957c4865859dc18115efc3aa) with a different
post-restore instance ID. Platform logs show restore at 16:45:24 and
post-enter at 16:45:45 local log time (about 21 s); full second remote call
wall 80.964640 s includes scheduling and delivery, inference 7.519843 s.
The third independent container again restored the same capture ID. Remote
call wall time was 36.488873 s, inference 7.719965 s, and remote processing
9.646995 s. All three GLBs passed remote and local verification, and the
temporary deployment was stopped. The initial snapshot is expensive, and
cross-worker coverage and end-to-end latency need further measurement
before default activation. See outputs/snapshot-trial-20261128.

### Deployed snapshot mode (2026-11-28)

GPU memory snapshots are now enabled by default for the deployed
modal-sprint3d app. The snapshot entry restores the immutable kernel seed,
loads the model and runs one bundled public sample through the full GLB
pipeline in a temporary directory. It synchronizes CUDA and releases
unused allocations before capture. No warmup artifact is published.
The post-restore entry creates a fresh instance ID and resets the request
counter. Capture ID, model loading, warmup and capture-entry timings
are included in each result receipt; those timings describe snapshot
creation, not the latency of subsequent restoration.

Deployment: https://modal.com/apps/huaianer/main/deployed/modal-sprint3d

The deployed app scales from zero to one RTX PRO 6000 container (4 CPU, 16384 MiB RAM (request, not a hard limit)), keeps
each idle container for 60 seconds and reuses warm containers. It is not
configured to charge for a permanently warm GPU. The SDK can call
the persistent deployment directly without creating a new inference app:

```python
import modal, uuid, time
from modal_app import download_result

model = modal.Cls.from_name("modal-sprint3d", "Sprint3DModel")()
started = time.perf_counter()
result = model.smoke.remote(uuid.uuid4().hex, 0)
download_result(result, "outputs", started)
```

For a custom image use model.generate.remote(image_bytes, job_id, seed).
The existing Modal CLI retains ephemeral execution for development; pass
--deployed to target the deployed class instead. The first invocation may
create a snapshot; actual restoration performance depends on scheduling
and snapshot availability, and new input shapes can still incur tuning.

## Profiled model initialization and frozen DINOv3 reuse

The pinned upstream pipeline loads seven base models serially, constructs four
independent DINOv3 backbones and then loads the student adapters. Startup
instrumentation and the validated shared-backbone path are confined to
the Modal adapter. No upstream Python or weight file was changed.

Independent container baseline and shared-backbone experiment:
https://modal.com/apps/huaianer/main/ap-lSDQIpoda4U3jF7prui5P6

| Stage / metric | Baseline | Shared DINOv3 |
| --- | ---: | ---: |
| Total load (s) | 73.603689 | 74.395622 |
| Pixal3D init_pipeline (s) | 57.961889 | 63.236210 |
| Student checkpoint reads (s) | 5.195621 | 2.435135 |
| DINOv3 instances | 4 | 1 |
| Resident allocated GPU bytes | 22853896704 | 19216339968 |
| 11_img.png e2e (s) | 27.161002 | 26.813847 |
| 12_img.png e2e (s) | 9.114442 | 9.264038 |

Both modes produced two valid 4K PBR GLBs, with all four local downloads
passing SHA-256. For each input, camera, structure/HR token counts,
resolution, and decoded source face counts matched. Final atlas/mesh
simplification is not byte-deterministic. A visual/latent parity claim
requires additional tests. Shared backbone saves 3.39 GiB of allocated
resident memory, not a proven startup speedup. Snapshot restore timing
must be revalidated on the new adapter before deploying.

The four 1.3B flow loads totalled 47.330457 s in the baseline. LoRA folding
was just 0.425271 s, so generating multi-GB folded checkpoint copies is
not justified. A strict meta-device assignment attempt rejected six
checkpoint contracts on dtype/layout differences and safely fell back.
The revised loader preserves the original CPU copy dtype and stride via
explicit copy_ for mismatching tensors. A real 5,359,822,584-byte structure
flow checkpoint was tested on GPU: upstream load 11.298099 s (constructor
8.998417 s) versus meta/CPU assign and transfer 1.529379 s. All 701 state
tensors matched exactly in value, shape, dtype and stride; 480 required
conversion. This was a same-container sequential probe and can benefit
from filesystem caching.

Meta V2 loaded all seven models but failed real inference because
SparseRotaryPositionEmbedder.freqs is an ordinary unregistered tensor.
V3 invokes the pinned original sparse RoPE constructor on CPU and audits
model parameters, buffers and ordinary tensor/container attributes for
remaining meta tensors, falling back to the upstream loader on a
contract mismatch. No upstream source is modified.

V3 independent container:
https://modal.com/apps/huaianer/main/ap-ocVdU3ft1al9RuIlNVV1yU

| Metric | Baseline | V3 fast |
| --- | ---: | ---: |
| Base model loads (sum, s) | 52.314 | 17.5484756 |
| Total model load (s) | 73.603689 | 43.684084 |
| Resident GPU bytes | 22853896704 | 19216339968 |
| 11_img.png e2e (s) | 27.161002 | 27.172121 |
| 12_img.png e2e (s) | 9.114442 | 9.522744 |

All seven base checkpoints used the exact-assignment route, no fallback.
Both V3 GLBs passed the original quality checks and local SHA-256.
Camera, structure/HR tokens, resolution and decoded source mesh counts
match baseline for both inputs. This is not a claim of bitwise latent or
visual parity; the final remeshed GLBs are not deterministic.
Default adapter load mode is now fast; the deployed service is unchanged
until the new production deployment is activated. Retain full GLB warmup, GPU snapshot
and 60-second idle window. No new storage or persistent service is
required. Parallel loading, direct GPU assignment, reduced warmup and
alternative idle windows have not been validated and are not enabled.
The large constructor optimization is preferable to introducing
unmeasured read concurrency or pre-folded weight copies.

### Fast loader snapshot trial

Two independent single-use containers generated valid GLBs and passed local
SHA-256. Load times were 36.993471 and 23.848147 s, warmup 27.443491 and
27.045648 s, capture initialization 68.037282 and 53.825297 s, inference
7.327648 and 7.666194 s. Capture IDs differed: the second request created
another snapshot rather than restoring the first. Snapshot reuse is not
certified by this trial. Production retains normal reusable containers,
GPU snapshots, full warmup and the 60-second idle window. Validate actual
production restoration separately. The temporary deployment was stopped
by the trial cleanup.

## Local SDK

PowerShell (from the repository root):

```powershell
uv venv --python 3.12 .venv
uv pip install --no-config --python .venv\Scripts\python.exe --upgrade-package modal-benchmark -r requirements-modal.txt
.venv\Scripts\python.exe -m modal --version
.venv\Scripts\python.exe -m unittest discover -s tests -p test_modal_app.py
```

The Python 3.12 client is separate from the upstream Python 3.10 package;
do not install the full Sprint3D package on Windows. No GPU is needed locally.
The local SDK uses the latest compatible official PyPI modal-benchmark release (>=1.5.4,<2)
(>=1.5.2,<2) for shared tooling (the requirements file selects the official
index). The install command above also upgrades an
existing local SDK. The prepare_weights pipeline still uses the pinned upstream
downloader and SHA-256 manifest; do not install modal-benchmark into the Python
3.10 GPU image.

## Prepare, smoke test, deploy

On Windows, use UTF-8 output for Modal CLI:

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
```

```powershell
.venv\Scripts\python.exe -m modal run modal_app.py::prepare_weights --check-only
.venv\Scripts\python.exe -m modal run modal_app.py::prepare_weights
.venv\Scripts\python.exe -m modal run modal_app.py::main
.venv\Scripts\python.exe -m modal run modal_app.py::main --image-path input.png --count 3
.venv\Scripts\python.exe -m modal deploy modal_app.py::app
```

- Preparation runs on CPU in a temporary app; the HF secret must grant access
  to all pinned repositories (including gated weights). Use the existing
  `huggingface-secret` secret, with `HF_TOKEN` set.
- `model-store` v2 holds immutable versions under `sprint3d/<manifest hash>`.
  First preparation verifies all weights; subsequent requests check the
  ready receipt and file sizes. Prepare before starting the GPU app.
- One RTX PRO 6000 (SM120, 96 GB) per container, one request at a time; default maximum one container.
  No Conda, background scheduler, or runtime model downloads.
- Without `--image-path`, the smoke test uses an upstream bundled sample.
- Completed GLBs, normalized inputs, camera metadata and result receipts are
  in `sprint3d-artifacts` v2. The CLI streams the GLB and checks SHA-256 before
  renaming it locally. A reused job ID returns an existing matching result;
  never submit two concurrent requests using the same job ID.
- Non-commercial use only unless all relevant model and component licenses
  permit the intended use. See the upstream license notices.

Cold starts, GPU memory, and warm performance must be measured on Modal;
the original H200 paper timings are not a guarantee of cloud performance.

## Loader experiment: direct GPU checkpoint materialization

Default production selects `gpu` (whole checkpoint on CUDA), 4H16G, one
reusable container, 60-second idle window, GPU Snapshot. This is an
engineering choice to reduce CPU materialization and transfer overhead;
the full comparative experiment has not established that it is the fastest.
The previous `fast` CPU loader remains an explicit rollback option.
The tests roll the **same** `modal-sprint3d` App, never create an extra App.
Run in an agreed maintenance/test window with no competing requests. All variants
reuse the immutable Volume v2 release, published native wheels, and validated kernel
seed. The only image change is a lightweight runtime environment layer.
A deployment or a resource change can invalidate snapshots; do not claim cross-version
reuse. Verify a new instance restores the same capture *within* a variant.

| Mode | Base model materialization | Resources |
| --- | --- | --- |
| fast | Current Meta + full CPU checkpoint + original CPU dtype/layout | 4H16G |
| gpu | Meta + whole checkpoint on CUDA; convert on CUDA | 4H16G |
| gpu_stream | Meta + one checkpoint tensor at a time on CUDA | 4H16G |
| winning GPU mode | Repeat after passing 4H16G | 2H8G |

Direct CUDA load does not assert GPUDirect Storage: host file pages and staging
buffers may still exist. GPU modes now also materialize the four pinned Student
checkpoints directly on CUDA and construct LoRA layers on Meta. The original
release parser, target-module/name validation, FP32 adapter dtype, target stride,
sampling grids, and BF16 fold policy remain unchanged. Exact-layout student
tensors are assigned rather than copied into randomly initialized parameters.
The startup-only patches are removed before inference. The shared DINOv3
backbone skips redundant self-comparison; distinct NAF models are still checked.
GPU candidates reject incomplete seven-base/four-student routes; the CPU
baseline retains its existing loader. Auxiliary GPU loading is now implemented; see the follow-up below.
No changes to upstream inference, weights, sampler, GLB decimation, texture
resolution or GPU model.

**Further startup design (not yet run or deployed):** the previous CPU-based
Student read took approximately 2.4--7.9 s in real trials and the four pinned
files total about 5.2 GB. Direct assignment removes overwritten initialization,
CPU-to-GPU copies after reading, and redundant target allocation where layout
already matches. Do not treat those historical read times as a predicted speedup.
The next operator should first verify the default GPU route on a single normal
production smoke request, inspect all seven base and four student route logs,
then verify decoder-input parity against the CPU baseline and cross-container
snapshot restoration before claiming correctness or a latency gain.

**Further runtime optimization (implemented, not tested/deployed):**

- The GPU request adapter passes the exact preprocessed RGB image directly to
  MoGe2, eliminating a lossless PNG encode/write/read/decode round trip.
  It preserves the pinned upstream camera math, including dtype and FOV constants.
- Normal GPU requests retain reusable CUDA allocator blocks rather than
  unconditionally releasing them at every existing stage boundary and request
  end. Trim if free VRAM is below 16 GiB or unused reserved memory exceeds
  24 GiB; trim after any failure, for audit runs, and before Snapshot capture.
  Request-scoped worker joining and Python GC remain. The 16/24 GiB values are
  conservative initial choices for RTX PRO 6000, not measured optima.
  Report actual allocated/reserved/peak-reserved bytes and trim counts.
- Keep complete real-model Snapshot warmup. In-memory camera preparation also
  applies to GPU warmup, and the receipt now records all warmup stages. Skipping
  GLB export alone would remove only a small measured fraction of initialization,
  and skipping other stages could move the cost into the first restored request.
- Student audit now verifies the original checkpoint bytes and bound LoRA
  parameters before the existing fold operation, in addition to decoder hashes.

The new allocator/preprocessing path is local to the Modal adapter. It relies on
the pinned Sprint3D request lifecycle and single-input containers. The original
source, native kernels, CUDA image recipe and cache fingerprint inputs are
unchanged. Both request optimizations can be disabled for investigation.
For a short deployment acceptance run (one image per round, two rounds):

    .venv/Scripts/python.exe scripts/benchmark_loaders.py --mode gpu --deploy --same 1 --varied 0

Add --legacy-request to restore the original PNG and cleanup path, or
--no-retain-allocator to isolate the in-memory camera improvement. Run a
matching CPU-reference audit when establishing numerical parity. No GPU test
results for these changes have been collected yet.

**Optional immutable converted checkpoint cache (implemented, disabled by
default).** An explicit CPU-reference build converts pinned originals to the
constructor's exact target dtype, preserving byte values and target-layout
metadata. Only store checkpoints with a reduction of at least 128 MiB AND 10%.
Artifacts live in the existing writable sprint3d-artifacts Volume v2 under
converted-weights/<identity>/<sha256>.safetensors. Identity includes original
checkpoint/config hashes, release, Pixal3D commit, Torch version and tensor
layout signature. Verify original source hashes and serialized tensor bytes
before publishing data, then publish the receipt in a separate commit. The
reader rejects missing/invalid metadata, size, keys, shape and dtype and falls
back to originals; reconstruct non-contiguous layouts as required. Normal
reads trust the verified immutable receipt instead of hashing multi-GiB files
again; audit reads also hash the payload and compare every tensor with the
original CPU reference. This is not quantization or a guarantee of GPUDirect
Storage. Build/read mode is experimental and off in normal deployments.
The one-time builder may require substantial host memory and temporary
storage; do not run it in the critical startup path.

To build and later read in the same App (operator only, not run during design):

    .venv/Scripts/python.exe scripts/benchmark_loaders.py --mode fast --deploy --converted-cache build --same 1 --varied 0
    .venv/Scripts/python.exe scripts/benchmark_loaders.py --mode gpu --deploy --converted-cache read --audit --reference $auditBaseline --same 1 --varied 0

A read experiment requires at least one actual cache hit and no loader fallback;
otherwise do not claim benefit. After the audit, compare normal performance
with --converted-cache off versus read. Do not enable this cache by default
until measured startup benefit justifies the storage and publication cost.
Use --restore-default to roll back to the last CPU-reference fast configuration.

### Execution handoff (PC2, PowerShell)

All commands use the existing production App. Run the baseline audit first:

```powershell
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode fast --deploy --audit
```

Copy its printed `REPORT` path (with status `passed`) into `$auditBaseline`.
Then audit each GPU candidate, one at a time:

```powershell
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode gpu --deploy --audit --reference $auditBaseline
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode gpu_stream --deploy --audit --reference $auditBaseline
```

Audit compares **every** base checkpoint tensor's bytes against the CPU copy
semantics and compares upstream decoder-input SHA-256, source mesh statistics,
camera and export settings on identical inputs/seeds. Audit incurs extra
reads/copies and parity export, so audit timings are not performance results.
If parity fails, stop that candidate, investigate, and restore default if needed.
If snapshot status is inconclusive, investigate the same variant rather than
claiming it passed.

For performance, run the fast baseline without audit; capture its passed
`REPORT` path as `$perfBaseline`. Only run GPU modes that passed audit:

```powershell
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode fast --deploy
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode gpu --deploy --reference $perfBaseline
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode gpu_stream --deploy --reference $perfBaseline
```

Each command defaults to two batches of three real images, with at least 75
seconds idle between batches, new job IDs, complete GLB validation and local
streaming SHA-256. Use `--rounds 3` to replicate restoration. Reports include
deployment/capture/load/warmup/remote wall/inference/download timing, stage
RSS/PSS/anonymous memory and cgroup counters if exposed, GPU peak and native
Modal minute-mean resource metrics. Missing counters are omitted, not zero.
Minute means and RSS high-water marks are not interchangeable with container
peaks or typical per-request memory. Audit and performance use identical profiling.
A positive minute-metric bucket is a sampled active-minute statistic, not an
unweighted per-container billing measurement. Native metrics may lag.

If the winner is `gpu_stream`, for example, use its passed 4H16G report as
`$winner4H` and test 2H8G only afterwards:

```powershell
.venv\Scripts\python.exe scripts/benchmark_loaders.py --mode gpu_stream --deploy --cpu 2 --memory 8192 --reference $winner4H
```

Keep a candidate only if all outputs, bitwise audit, and independent snapshot
restoration pass, and normal CPU memory or latency improves materially.
Check native metrics and repeated runs before reducing the reservation further.
If a candidate or deployment fails, do not keep it live; roll back explicitly:

```powershell
.venv\Scripts\python.exe scripts/benchmark_loaders.py --restore-default
```

No automatic promotion or rollback is hidden in the runner. The rollback
command explicitly deploys the previously validated fast CPU route; a later
ordinary deployment selects the source default again. Do not claim measured
speedup or bitwise parity until the corresponding GPU evidence is collected.


### Auxiliary startup and bounded prefetch follow-up (code only)

The new GPU path defaults to direct device-map loading for pinned DINOv3 and
RMBG through the existing Transformers loaders, without dtype overrides,
quantization, auto-sharding or changing their model architecture. MoGe2 uses
its pinned checkpoint config and Meta constructor with the DINOv2 drop-path
scalar schedule kept on CPU. It then binds CUDA tensors with exact target
dtype, stride, key and shape checks. Unsupported auxiliary loading falls
back to its original loader, with the actual route logged; CUDA OOM is not
silently suppressed. Auxiliary loading is not yet numerically or performance
validated. Disable it with --legacy-aux / SPRINT3D_AUX_GPU=0.

Two more candidates are explicit opt-ins until GPU acceptance:

- --prefetch-base / SPRINT3D_PREFETCH_BASE=1: read at most one next checkpoint
  from the pinned pipeline order on a single worker and dedicated CUDA stream.
  CPU Meta construction and current checkpoint conversion can overlap with
  the next read. Wait for the transfer stream and record returned tensors on
  the consumer stream before use. Check free VRAM against file size plus
  16 GiB, otherwise use synchronous loading. Join the worker before capture.
  Disable for the CPU reference, audit, gpu_stream and converted cache modes.
  Reports count actual prefetch hits; a cache miss or disabled prefetch is
  not a measured benefit.
- --share-naf / SPRINT3D_SHARE_NAF=1: share the one frozen NAF loaded from the
  pinned local release on the same device, while keeping all extractor
  configurations distinct. Install the guide encoder hook exactly once per
  encoder object per request, and restore it at exit, including entry failure.
  NAF has a small checkpoint; the potential benefit is mostly avoiding
  repeated module construction. Shared mutable state and guide-cache
  correctness still require actual multi-image regression.

Neither candidate creates a new Modal App or modifies original weights.
Use the same rolling deployment commands, adding one of the flags at a time
if debugging is needed. For fast first acceptance, run the default gpu mode
on one real sample; inspect all base/student/auxiliary route logs. Then try
the two opt-in flags together if the default succeeds, and check independent
snapshot restoration, memory headroom, and source/decoder parity against the
CPU reference. A direct loader fallback must not be counted as a direct-load
speedup. Full Snapshot warmup remains enabled. No test or deployment was
performed in this design round.


### GLB delivery v2 (implemented, not yet deployed or tested)

The original adapter generated a complete GLB and normalized PNG on local
scratch, read the GLB to hash it, copied both files to the Volume, then
committed the assets and the result receipt separately. The new path writes
final files directly into /artifacts/.staging/<job_id>, keeping intermediate
preprocessing and audit scratch local. The existing GLB exporter still writes
its partial file and renames it on close. A single sequential read checks
GLB header, exact length and SHA-256. Smoke requests also validate mesh face
count, 4096x4096 base color and metallic-roughness material before publishing.
A closed input, GLB, camera metadata and result.json are promoted together
by same-Volume directory rename to the unchanged jobs/<job_id> path.

- Normal generate/smoke: one explicit commit after publication.
- Serial benchmark: one reload at batch entry; commit at most four complete
  new job directories together. A 16-new-image benchmark uses four explicit
  commits instead of 32 and one explicit reload instead of 16. A batch
  failure attempts to persist earlier completed jobs and still raises.
- Retry: verify request identity and actual GLB length/SHA-256 before returning
  a previous receipt. New receipts also check normalized input length and
  camera metadata. If a complete receipt survived in .staging, verify it and
  publish without inference. Only incomplete private scratch for the same
  job ID is cleaned; an ambiguous/incomplete public directory is preserved
  and rejected for explicit investigation. Existing v1 job paths and GLB
  receipts remain readable. The same job ID must never be submitted
  concurrently, including during rolling deployment.
- Local download: use a unique partial file, stream header/length/SHA-256,
  atomically replace only after validation, and skip the network if an
  existing local GLB independently matches the exact receipt. The loader
  benchmark uses four concurrent downloads by default (1..8 configurable).

Modal documents that successful commit persists closed writes and reload
refreshes a mounted view; background commits may occur independently:
https://modal.com/docs/guide/volumes
The directory promotion is a local filesystem publication boundary, not
a documented distributed multi-file transaction. A consumer must require a
valid receipt and verify actual files, not assume any visible directory is
complete. The code does not claim exactly-once behavior for concurrent
same-ID writers or automatic repair of a partially visible public directory.
No new CPU worker, storage service, queue or background commit thread.

Delivery v2 records glb_integrity_s (combined header/length/hash),
artifact_copy_s=0 (no post-generation copy), directory_publish_s and
artifact_commit_s in the returned receipt. In a benchmark, the commit time is
shared by all members of that microbatch, and remote_total_s includes each
member's wait for the group commit. Do not sum shared commit durations.
Post-publication timings cannot be stored in the Volume receipt without a
second commit, so cached receipts may lack them. Direct mounted writes and
reads may be slower than local scratch depending on Volume caching; reduced
copy/commit counts are structural improvements, not measured wall-time gains.

Next acceptance: exercise direct Volume write, directory rename, commit and
read in a real v2 mount; inject exit before rename, after rename and during
commit; retry same input/seed and reject mismatches; verify all three payloads
and download SHA-256. Compare single-request and 4-image/16-image delivery
wall time against the previous two-commit release, and verify that the
existing single-container and GPU snapshot behavior is unchanged.


### Mesh and texture critical path (code only, not tested/deployed)

The 16 existing outputs/benchmark-20261128 receipts show median e2e 7.568 s,
to_glb 3.8705 s, mesh worker 2.9604 s, texture overlap window 3.4237 s,
texture rollout 2.5939 s, bake/finalize 0.4257 s (finalize 0.371 s),
and export 0.2457 s. Texture stage timings previously included device-wide
waits for unrelated mesh work, so they are not isolated GPU kernel durations.

A separate small runtime adapter, modal_mesh.py, installs request-scoped
hooks only on the optimized GPU path. The pinned src/native code and
kernel seed inputs are unchanged. No change to decimation, remeshing,
sampling, atlas parameters, resolution, PBR materials or PNG encoder.

- SPRINT3D_DEVICE_ATLAS=1 (default): retain vertices, face indices and the
  identity vertex map on GPU instead of copying them to CPU and back.
  Eliminate unused chart-vertex gather, chart offsets and duplicate read.
  The tiled CPU atlas fallback still uses the original geometry function.
  Native geometry and final producer/consumer synchronization are retained.
  Revert with --legacy-atlas.
- SPRINT3D_STREAM_OVERLAP=1 (opt-in): replace the global stage fences for
  tex_condition, tex_rollout and tex_decode with waits on the current
  stream. Explicitly order the texture side stream after its producer and
  hand results back with a CUDA event; retain the final full-device fence
  and mesh worker join before bake. The existing native mesh stream
  behavior is not changed. Stage wall times under the two policies are
  not directly comparable; compare end-to-end and overlap window instead.
- SPRINT3D_GPU_TEXTURE_PACK=1 (opt-in): perform the existing FP32 multiply,
  clip and truncation on CUDA before copying uint8 maps to the host.
  For four 4096-square float32 maps totaling six channels, the map data
  transfer is 96 MiB rather than 384 MiB, excluding other geometry data.
  The original CPU map conversion remains the fallback for other dtypes.
  Audit mode compares each of the four maps byte-for-byte against the
  actual CPU reference conversion (including non-finite behavior).
  The CPU reference/audit path incurs additional transfers and must not be
  used as a performance measurement.

For acceptance after the default GPU loader is validated, use the existing
benchmark runner with --mode gpu --deploy --same 1 --varied 2; compare
--legacy-atlas against the default. Then enable --stream-overlap and
--gpu-texture-pack individually (and jointly only after acceptance).
For correctness, use --audit --reference $auditBaseline with the
candidate switches. Reports enforce actual routes and map byte audit,
and retain decoder hashes and smoke validation. Inspect output mesh
geometry/UVs and decoded PBR textures in the final GLB before promotion;
do not infer mesh byte equality solely from decoder-input hashes.
The optional paths default off because native stream concurrency and
GPU/CPU byte equivalence have not yet been demonstrated on the real GPU.
No measured speedup or real GPU acceptance is claimed for this round.


## Consolidated release acceptance (handoff, code only)

Entry point: scripts/acceptance.py. Do not run every historical loader
combination. Default is local preflight, with no remote calls:

    .venv/Scripts/python.exe scripts/acceptance.py --stage preflight

For the real Volume v2 gate, use the existing ephemeral prepare App (CPU only),
with isolated /artifacts/.acceptance/accept_<uuid> fixtures:

    .venv/Scripts/python.exe scripts/acceptance.py --stage volume --hard-faults

This checks closed-file rename, grouped commit, fresh single-use container
reads, SDK streaming SHA, staged recovery, mismatched ID refusal, and
preservation of ambiguous public directories. The opt-in hard faults terminate
the isolated worker after a committed staged receipt and after rename/before
the next explicit commit, then inspect whichever complete view is durable.
Platform retry/cancellation and background commit timing are not assumed.
Synthetic fixture GLBs exercise the delivery protocol only. Real GLB parsing
and 4K PBR checks are done in GPU stages. The local adapter regression injects
an exception from commit; that is NOT a controlled hard kill during the
actual Volume commit RPC. Such a specific in-flight failure remains a
separate fault-injection item. Failed fixtures are preserved under their
unique acceptance namespace; successful fixtures are cleaned.

After reserving an exclusive maintenance window and confirming the currently
deployed commit, run:

    .venv/Scripts/python.exe scripts/acceptance.py --stage all --hard-faults --allow-rollout --rollback-commit b1bd49e

The b1bd49e value is the last deployment observed during design, not an
assertion that production has not changed since. Replace it if the operator
has since deployed a different commit. No new GPU App, no downloads of
pinned weights, no native rebuild. One 4H16G RTX PRO 6000, 60 s scale-down.

| Phase | Mode | Requests | Purpose |
| --- | --- | ---: | --- |
| 01_reference_audit | fast, CPU reference | 4 | Three same-input repeats and one distinct input; early stage and decoder hashes |
| 02_candidate_audit | gpu, base only | 4 | Exact base weight audit; original Student, auxiliary and request paths |
| 03_reference_perf | fast, no audit | 4 | Same-build baseline; 3 repeats + 1 different input |
| 04_candidate_perf | gpu, no audit | 5 | Same 4 inputs, then 1 after >60 s idle; verify same capture/new instance |

Total 17 real inference requests, excluding deployment warmup and two
idempotence RPCs (no regeneration expected). Audit runs do not count as
performance measurements. CPU-reference and GPU candidate both use delivery
v2; they do not isolate old versus new delivery wall time. Historical v1
results are context only. Record actual commits, reloads, and download
verification rather than inferring wall-time gains from operation counts.

Acceptance gates:
- Local adapter tests and all configuration imports pass; original native
  recipe/cache fingerprint is unchanged. Require seven base routes and
  successful exact audits; core uses original Student and auxiliary paths.
  Explicit GPU Student/auxiliary candidates require actual direct routes
  (a fallback is not counted as accepted optimization).
- Original 1,000,000 face target, accepted actual triangle count 1..1,010,000,
  4096-square base color AND metallic-roughness, FA2, original decoder hashes.
  Local independent GLB parser checks chunk/offset/accessor and both embedded
  texture dimensions. It fingerprints position, normal, UV, indices and
  encoded PBR payloads. Different final geometry/encoded PNG fingerprints
  halt with review_required, not an automatic quality regression claim:
  GPU topology may be nondeterministic and encoded PNG differences may
  preserve pixels. Inspect both GLBs, decoded texture pixels and geometric
  equivalence before making a manual promotion decision. No silent bypass.
- Each new benchmark job uses delivery v2, zero post-generation copies,
  no per-job reload, one shared explicit commit for each group of <=4.
  Downloaded bytes/length/SHA match. Same job and seed return original
  artifact; changed seed must fail.
- For the final performance run, require distinct instance IDs with the
  same capture ID after the idle interval. Repeated captures are NOT
  successful snapshot reuse. If an idle container is still alive, repeat
  just the restore phase with a longer idle interval.
- Initial conservative review thresholds (operator can tune before the
  run): GPU allocated/reserved peak <=80 GiB; no more than 5% regression
  in median matched pipeline wall time and 10% in recorded load duration.
  CPU RSS/PSS/cgroup/native minute metrics are reported separately, not
  treated as the 16 GiB reservation or exact billing. Missing native
  telemetry is not zero and does not prove a cost reduction.
- Default behavior on success or normal failure is to roll back to the
  exact operator-confirmed previous Git commit using a detached worktree.
  This preserves the uncommitted candidate files. --keep-candidate retains
  the exact profiled candidate only if all gates pass. An interrupted run
  requires manual verification that remote work stopped before rollback.
  A rollback deployment failure is explicitly reported. A restored source
  commit is not a new GPU inference verification. The production default
  without profiling is a different runtime policy and needs a final
  smoke/restore check if selected for promotion.

Optional candidates: once the core acceptance has passed, the same
CPU reference phases can be reused without re-running them:

    .venv/Scripts/python.exe scripts/acceptance.py --stage gpu --allow-rollout --rollback-commit b1bd49e --advanced --reference-run outputs/acceptance/<completed-core-directory>

This audits NAF sharing, texture stream overlap and all four GPU texture
maps, then also enables bounded checkpoint prefetch in the normal
performance phase. If a gate fails, isolate only the affected switch
using scripts/benchmark_loaders.py. Source fingerprints must match before
reusing reference reports. Converted checkpoint build/read, gpu_stream,
and 2H8G are separate optional experiments; do not promote or execute
them as part of the default gate. Existing explicit flags remain available.

Every run writes outputs/acceptance/accept-<id>/acceptance.json, per-phase
execution logs, raw benchmark report.json, downloaded GLBs and quality.json.
A one-round reference pass has snapshot_required=false; it is not a
snapshot acceptance pass. Only the complete requested scope is reported
as passed. All code in this section is unexecuted at design handoff.


## hr_tokens parity investigation (code-only handoff)

The previous GPU audit failed at hr_tokens, before texture/mesh delivery.
Its candidate raw receipts were not retained. Do not infer a specific model
or kernel regression from that report alone. Core defaults now isolate GPU
base checkpoint materialization: Student/LoRA, auxiliary model loading,
in-memory request preparation and GPU atlas are opt-in. The Volume v2
delivery path is unchanged. The older default descriptions above describe
historical experiments, not the new isolated default.

Audit requests now fingerprint prepared pixels, camera, structure
conditioning/noise/rollout/support, coarse conditioning/noise/latent,
raw upsampled coordinates and selected fine support. Coordinate receipts
include both ordered and sorted hashes. Audit instrumentation copies
intermediates to CPU and may affect allocation/timing; never use it as a
performance result. Warmup and ordinary requests do not use the trace.
All raw round receipts are saved before parity gates, including on failure;
report.json records parity_failure.first_stage_difference. Strict parity
gates remain in place. The old reference reports lack the trace; regenerate
the CPU reference, with three repeats to detect reference nondeterminism.

Only in the operator-approved maintenance window, first run:

    .venv/Scripts/python.exe scripts/acceptance.py --stage preflight

Then run the isolated core acceptance with the confirmed rollback commit:

    .venv/Scripts/python.exe scripts/acceptance.py --stage gpu --allow-rollout --rollback-commit <verified-commit>

If the base audit passes and before a cumulative candidate, run separate
benchmark_loaders.py --deploy --mode gpu --audit --rounds 1 --same 3
--varied 1 --reference <new-fast-audit-report.json> arms, adding exactly one
of --gpu-students, --gpu-aux, or --optimized-request to each arm. These
commands roll the existing App and do not automatically roll back; confirm
idle status and restore the known deployed revision after each experiment.
Only after each passes combine switches; atlas/stream/texture flags require
--optimized-request. Do not promote a candidate on a missing trace, failed
repeatability, or any source/decoder parity mismatch. If reference and
candidate match through coarse latent but raw upsample coordinates differ,
investigate the shape decoder's sparse kernel/cache/algorithm selection.
If they differ earlier, investigate that stage first. Do not change TF32,
seed handling, support sorting, or acceptance thresholds to hide a failure.
No new GPU, deployment, or performance measurements were executed for this
handoff.


### Independent GPU parameter storage (follow-up candidate)

GPU and gpu_stream still read checkpoints directly on CUDA, but now copy
each tensor into an independent torch.empty_strided allocation, even
when dtype/stride already match. This matches the reference's independent
parameter storage more closely and avoids retaining checkpoint views.
The conversion counter still counts dtype/stride changes only.
The explicit audit also rejects nonzero storage offsets or nonempty
CUDA tensors not aligned to 256 bytes. GPU Student and MoGe opt-in
paths likewise materialize independent allocations. No source model
math, sparse coordinate ordering, precision or GLB delivery is changed.

This is a defensive fix for a previously unchecked storage/layout
difference, not a proven root cause of hr_tokens. Extra GPU copies may
affect startup time and peak memory; measure both during acceptance.
GPU stream mode bounds temporary checkpoint residency if whole-file
loading exceeds memory headroom. Run the isolated reference/candidate
audit before enabling any additional optimization. Local upstream
submodules are not initialized; native sparse kernel internals were
not inspected or modified. No GPU tests were run in this follow-up.


## Single-App parameterized loader (local candidate)

The following replaces the earlier per-variant environment deployment
workflow. One production App and one shared image expose a parameterized
Sprint3DModel. Each immutable RuntimeConfig binds a distinct Modal
container pool and snapshot; all pools reuse the pinned Volume v2 model
store and verified kernel seed. Existing flags are command parameters,
not image layers. The 2H8G experiment binds an explicit resource override.

Deploy once, then run these commands in independent terminals (the
candidate audit requires an already-passed reference report):

    python -m modal deploy modal_app.py::app
    python scripts/benchmark_loaders.py --mode fast --audit --rounds 1 --same 3 --varied 1
    python scripts/benchmark_loaders.py --mode gpu --audit --rounds 1 --same 3 --varied 1 --reference <report.json>
    python scripts/benchmark_loaders.py --mode gpu_stream --audit --rounds 1 --same 3 --varied 1 --reference <report.json>

Do not pass --deploy to each parallel invocation. The acceptance script
deploys once and retains all existing audit gates. Per-class Modal minute
metrics can include concurrent parameter pools; use per-request receipts
for configuration-specific performance. The explicit --restore-default
command remains an emergency production redeploy with fast as the
default parameter. Ordinary calls without parameters use the deployed
default (gpu on normal deployment).

Local SDK binding and preflight do not demonstrate remote snapshot
reuse, actual pool separation, resource override behavior or throughput.
Verify those on the next controlled remote acceptance before promotion.


## Direct streaming candidate and next GPU test

The --mode gpu_stream --stream-direct option reads each source tensor
from the CPU safetensors mapping. Matching contiguous dtype/stride copies
directly into independent, aligned GPU storage; mismatched dtype/stride
retains the previous CUDA staging/conversion route. No storage is shared
with the checkpoint and no asynchronous copy outlives its mapping.
The route is opt-in until real GPU audit and performance tests pass.
load_profile.transfer and each base event expose direct/staged tensor
counts and source bytes. Counts are checked against the weight audit.

Next run, in the single-App worktree (use the existing environment):

    python -m unittest discover -s tests -p test_modal_app.py -v
    python scripts/acceptance.py --stage preflight

After confirming the production App is idle, the new acceptance command
deploys once, runs CPU and direct GPU audit, staged-stream and direct-stream
non-audited A/B, validates snapshot recovery and idempotence, and retains
all original quality/performance gates:

    python scripts/acceptance.py --stage gpu --allow-rollout --rollback-commit <verified_previous_sha> --candidate-mode gpu_stream --stream-direct

The rollback SHA must actually identify the previous deployed revision.
The staged/direct performance comparison is reported as direct_stream_ab;
only matching first-round inputs enter performance calculations.
Final mesh/texture signature differences still prevent automatic promotion,
but acceptance records performance and snapshot evidence before returning
review_required. Do not interpret a single cold-load measurement as a
guaranteed speedup; repeat if the difference is small. Direct CPU mmap can
increase host RSS or storage page faults; compare per-request memory and
per-checkpoint receipts rather than class-aggregated metrics.

For a focused parallel experiment, deploy the shared App once, obtain a
passed audit reference report, and run the following commands in separate
terminals without --deploy. Use the same reference for both:

    python scripts/benchmark_loaders.py --mode gpu_stream --audit --rounds 1 --same 3 --varied 1 --reference <audit_report.json> --output outputs/stream-ab/staged-audit
    python scripts/benchmark_loaders.py --mode gpu_stream --stream-direct --audit --rounds 1 --same 3 --varied 1 --reference <audit_report.json> --output outputs/stream-ab/direct-audit

For non-audited A/B, use a passed non-audited reference and two rounds
with --restore-single --check-idempotence. Both variants must use identical
CPU/memory, seed and input selection; compare first-round load, capture
init, pipeline wall, host/GPU memory and snapshot capture/instance IDs.
Production default remains gpu until remote results justify promotion.


## Converted Stream v2: one-time preconversion plus direct GPU reads

The derived checkpoint cache now uses schema 2 with source/config hashes,
pinned release and Torch version, target layout hash, byte and tensor
counts. The original checkpoints remain immutable. Only files expected
to save at least 128 MiB and 10 percent are converted (allowing 1 MiB
for the safetensors header). The explicit fast CPU-reference build route
verifies original hashes and round-trip tensor bytes before publishing a
content-addressed payload and then its receipt, in separate Volume commits.
Schema 1 cache entries are not reused or removed.

Read mode checks the immutable receipt, expected identity, file size
and Safetensors tensor metadata before binding GPU weights. Published
payloads are content-addressed, never mutated in place, fully hashed and
round-trip verified before the payload commit; the receipt is committed
only afterwards. Ordinary cold starts trust that durable immutable
Volume v2 receipt and do not rescan 11 GiB of payload. Explicit audit
loads do a full streaming SHA-256 and compare GPU tensor bytes/layout
against the CPU reference. Cache corruption or a failed Safetensors read
falls back to pinned source weights. This trades per-start full-file
verification for immutable publication semantics; periodic explicit
audit remains mandatory before promotion. Misses or unreadable caches fall back to
original weights, but benchmark/acceptance require every eligible
checkpoint to hit and all build/read keys and payload SHA values to
match, including after snapshot restoration. OOM is not hidden by fallback.

Transfer receipts now distinguish dtype, layout, and policy staging,
with both source and target byte counts. Layout-incompatible tensors
still use the proven staging path. The A/B control is uncached Direct
Stream; only converted-cache read differs. Compare first-round load,
pipeline wall, staging target bytes and cache payload size. Snapshot
failure remains a release blocker but completed performance evidence is
saved before review_required. First handshake wall and per-round
snapshot state are recorded separately from model load time.

Next round (no commands executed by the code-writing task):

    python scripts/acceptance.py --stage preflight
    python scripts/acceptance.py --stage gpu --allow-rollout --app-name modal-sprint3d-trial-single-app --candidate-mode gpu_stream --stream-direct --converted-stream --snapshot-rounds 4

The isolated trial command checks that the selected trial App is idle,
deploys it once, builds the cache with the existing CPU-reference loader
inside a GPU Class, audits the converted reader, compares uncached and
cached direct-stream performance, and checks snapshot/idempotence.
The CPU-only Volume probe still uses the separate prepare App. Production
is not redeployed or rolled back by the trial command; an explicit
production invocation still requires the verified rollback SHA.

For parallel performance measurement, after the builder has completed
and a matching non-audit CPU reference report is available, run these in
separate terminals without redeploying the shared App:

    python scripts/benchmark_loaders.py --app-name modal-sprint3d-trial-single-app --mode gpu_stream --stream-direct --rounds 3 --same 3 --varied 1 --restore-single --check-idempotence --reference <perf_report.json> --output outputs/converted-ab/raw
    python scripts/benchmark_loaders.py --app-name modal-sprint3d-trial-single-app --mode gpu_stream --stream-direct --converted-cache read --rounds 3 --same 3 --varied 1 --restore-single --check-idempotence --reference <perf_report.json> --output outputs/converted-ab/cached

Do not start reader pools before the build finishes. A pre-existing
reader snapshot may contain fallback-loaded weights; the strict receipt
gate detects this, and a fresh deployment is then necessary. Prefer a
new deployment for cold-load comparisons; restored load_s describes
the captured initialization, not actual restore latency. Keep the
production default unchanged until GPU acceptance and repeated timings
justify promotion.


## High-risk review: regression handoff

This review is isolated in modal-sprint3d-review while the earlier
modal-sprint3d-single-app experiment runs. Do not modify the running
worktree or redeploy its App before it has stopped. The schema-2 cache
key format is unchanged, so the four verified converted files already
published by the previous run may be reused after full SHA validation.
No production changes are implied.

- Resolve actual and logical Modal volume paths before checking manifest
  identity. This fix was already proven by the preceding build/audit run.
- Reject same-size corrupted cache files on cold load; report verification
  time as cache.verify_s. CUDA RuntimeError and OOM are not recoverable
  cache-format errors. Fall back only for known I/O or format failures.
- After the build container's snapshot restore, reload the artifact
  volume and confirm durable receipts still refer to the expected
  payloads. Missing/stale receipts fail; do not claim cache creation.
- Benchmark calls use spawn/get with recorded call IDs and bounded
  deadlines, default 900s for startup, 2100s per inference RPC. Cancel
  timed-out/interrupt calls without stopping the shared App. A failed
  cancel is reported, not silently treated as successful.
- Handshake and fresh result receipts must match the actual adapter
  source SHA, not merely the requested parameters. CRLF/LF differences
  are normalized. Legacy reference results remain usable only as
  reference evidence, not as current deployment proof.
- Require complete stats, decoder and stage receipts, per-batch and
  cross-round cache provenance, matching audit scope, and nonempty
  snapshot IDs. Keep existing strict final GLB review gates unchanged.

Next operator commands, run only after the previous experiment is idle:

    ..\modal-sprint3d\.venv\Scripts\python.exe scripts/acceptance.py --stage preflight
    ..\modal-sprint3d\.venv\Scripts\python.exe scripts/acceptance.py --stage gpu --allow-rollout --app-name modal-sprint3d-trial-single-app --candidate-mode gpu_stream --stream-direct --converted-stream --snapshot-rounds 4

The second command includes preflight again and deploys the selected
isolated App only once. Deadline overrides are available as
--startup-wait and --remote-timeout. Check all eligible cache hits and
SHA values, actual load and cache verification timings, and two genuine
snapshot restorations. Hashing approximately 11.14 GB on a fresh
cached load can reduce the earlier speedup; no performance conclusion
should be drawn until this version is measured. Restored capture
load_s is not actual restore latency. A build snapshot with deleted
receipts requires a fresh capture/redeployment, not a fake pass.


The normal converted-cache read path reports integrity_mode=immutable_receipt;
audit and build report full_sha256. Acceptance requires the correct mode
for each phase. The performance A/B should demonstrate that cached cold
load no longer pays a second full payload scan. The cache payload is
content-addressed and must never be modified after its successful commit;
repair publishes a new content hash and then atomically switches the
receipt. A same-size corruption that still parses as valid Safetensors is
not detected on an ordinary receipt-only load, so full audit is required
for integrity assurance and the immutable Volume is part of the trust
boundary.


Snapshot acceptance treats the first new_capture transition as the
initial post-deploy snapshot establishment; every subsequent transition
must be a different instance restoring that same capture. Default is
four rounds: initial capture establishment followed by two independent
restores. Two rounds cannot prove restoration; three rounds prove one
restore, while four provide one additional repeated restore.


## Volume-first HF delivery (pending acceptance)

See [DELIVERY.md](DELIVERY.md) for the new default, explicit download option,
HF configuration, and deferred test handoff.
