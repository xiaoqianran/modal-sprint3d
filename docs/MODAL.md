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
The lightweight CPU downloader uses Python 3.12. The Python 3.11 full
inference pipeline passed the real SM120 GLB smoke test described below.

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
.venv\Scripts\python.exe modal_wheels.py build
.venv\Scripts\python.exe modal_wheels.py verify
# Only after reviewing the captured upstream/submodule redistribution licenses:
.venv\Scripts\python.exe modal_wheels.py publish --license-reviewed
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
pipeline stages, artifact hashing/copy/commit, receipt publication,
download and local validation. Receipt publication time is measured after
the remote receipt commit and therefore is available in the local result.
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
uv pip install --python .venv\Scripts\python.exe -r requirements-modal.txt
.venv\Scripts\python.exe -m modal --version
.venv\Scripts\python.exe -m unittest discover -s tests -p test_modal_app.py
```

The Python 3.12 client is separate from the upstream Python 3.10 package;
do not install the full Sprint3D package on Windows. No GPU is needed locally.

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
- One RTX PRO 6000 (SM120, 96 GB) per container, one request at a time; scale to three containers.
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
buffers may still exist. DINOv3 sharing and all student/MoGe/NAF loaders are
unchanged to isolate the variable. GPU candidates reject any incomplete seven-model
route; CPU baseline retains existing fallback. No changes to upstream inference,
weights, sampler, GLB decimation, texture resolution or GPU model.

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
