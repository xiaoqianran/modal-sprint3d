# Sprint3D Gallery

A read-only, static 3D asset archive for the existing public Hugging Face Bucket.
Local startup uses Vite and browser Fetch directly against HF. No Python service,
database, global catalog, service worker, R2 or application-managed GLB store.
The optional cloud deployment retains its existing Cloudflare Worker.

## Start (Node.js >= 22.12)

    cd gallery
    npm install
    npm run dev

Windows: start.bat. Linux/macOS: sh start.sh.
Both scripts invoke Vite directly on 127.0.0.1:15173 with a strict port.
Only Node.js and npm dependencies are needed. No uv or Python at startup.

Default public bucket: seachen/modal-vllm-sglang-assets.
Optionally set VITE_HF_BUCKET in .env (see .env.example). Never place an HF write
token, read token, or other credential in any VITE_* variable. The app performs
anonymous public reads only. A private bucket requires a separately designed,
authenticated access mechanism; do not bypass CORS or embed secrets.

## Architecture

- src/assets.ts: official HF JS listFiles with paginated, scoped directory
  metadata; current immutable v1 per-job index validation, bounded streaming GLB
  read, cancel gate and optional native SSE follow. Production and trial
  namespaces are isolated. No metadata for unrelated media is queried.
- src/viewer.ts: one WebGLRenderer, one visible model, shared PMREM room lighting,
  serialized GLB decode, mesh/material/texture/ImageBitmap disposal, orbit
  controls, four display modes, on-demand rendering and bounded pixel ratio.
- src/main.ts: DOM, URL navigation, search, selected job metadata, progress, retry,
  copy share link, PNG capture and explicit original link.
- src/style.css: responsive three-column archive layout.

The HF index is published only after verified original upload; gallery discovery
is based on jobs/*.json, not on files under assets/sha256. Job identity is
separate from SHA-256 content identity. Re-selecting an already visible content
hash reuses the model. Local startup automatically selects the latest published
job once; an explicit share link takes precedence. Cloud startup remains
metadata-only. The default collection merges production and all discovered trial job indexes; the scope filter remains available. Only the selected model is downloaded.
Only the selected job's JSON and GLB are fetched. Large lists show 60 entries
at a time; no GLB prefetch, thumbnail generation or per-card WebGL contexts.

Example share URL: /#job=release_aca8023181f64769a8fa67c18d127b1d
Trial URLs: /#scope=sprint3d%2Ftrials%2Fmodal-sprint3d-trial-delivery-c4da3b02fbff&job=JOB_ID

The page shows only metadata in the current index or derived from the loaded
GLB. It does not fabricate pipeline timings, input images or generation time.
Upload date is optional directory metadata, not generation time. Geometry
counts are estimates from rendered mesh primitives; dimensions are source units.

The preview limit is 512 MiB; larger files can be opened via the original link.
Every complete preview verifies the receipt SHA-256, exact byte length and
self-contained GLB v2 structure before decoding. Direct HF fetch uses no-store;
no application-managed persistent GLB files. Secondary external resource URLs
are blocked.
Meshopt decoding is available; Draco and KTX2 derivative support are deferred
until a real compression experiment. No production delivery protocol changes.

Real-time updates are enabled by default and can be disabled. The SSE stream filters job
index changes, coalesces refreshes, remembers HF's cursor in memory, and re-lists
after each ready event. Cursor reset discards the stale cursor and triggers a
fresh listing. An unavailable connection retries with bounded exponential
backoff; manual Refresh remains available. EventSource does not expose HTTP
Retry-After or heartbeat comments. A failed listing retains the previous view.

## Build and deploy

    npm run build
    npm run preview

dist/ is a portable static site with relative asset paths and hash routing.
Serve it over HTTP(S), not file://. For Hugging Face Static Spaces, build
locally and upload the contents of dist/ to a separate public Static Space.
Use its README metadata (sdk: static, app_file: index.html). Do not upload
the project .env or Modal credentials. This is optional; no Space is created
by this implementation. No Modal redeploy is required.

## Handoff — execute next round, not during implementation

1. From gallery/, run npm install (generate and commit package-lock.json after
   verification); npm run test; npm run build.
2. Install browser tooling: npx playwright install chromium; npm run test:e2e.
   If the matching Chromium executable is missing, install it before running
   the automated suite. Ego Lite is preferred for real hardware/browser QA.
   The browser suite intercepts HF requests and generates a tiny triangle GLB;
   no real GPU inference, HF writes or real assets are needed. Keep the browser
   failure screenshot/trace if any checks fail. Chromium software rendering
   checks functionality, not real GPU performance.
3. Run npm run dev and open http://127.0.0.1:15173 in a hardware-accelerated browser.
   Inspect DevTools Network and verify the real public bucket tree endpoint,
   pagination Link visibility, uploadedAt, job index GET, redirects/CORS, exact
   GLB size, WebGL first frame and texture quality. No GLB requests on ordinary
   gallery startup. Check production and trial namespace selection.
4. Select a production archive, then all four real trial assets in sequence.
   Rapidly switch during downloading and decoding. Final UI and mesh must
   match the latest selection. Compare memory/renderer resources after repeated
   switches; only one canvas, no monotonically growing texture/geometry count.
   Check PBR, clay, wireframe, normal, rotate, exposure, resize, fullscreen,
   screenshot, direct URL/back-forward, original link and mobile layout.
5. Enable SSE and verify ready/reconnect/reset behavior using existing or
   controlled test-index events; no Modal generation or HF writes unless
   separately authorized. Disable SSE and verify manual refresh. Simulate
   offline/403/404/invalid index/truncated GLB; no stale models or arbitrary URLs.
6. Record listing time, GLB transfer bytes/time, parse-to-first-frame duration,
   browser memory and GPU memory where available. Only after this comparison
   decide whether a separate optimized GLB/texture preview is warranted.
   If real HF CORS blocks direct access, record exact failing URL, status and
   headers before considering a narrow read-only proxy. Do not disable browser
   security or put credentials in frontend code.

## Second-round performance and stability implementation

The previous revision built successfully and passed 24 unit tests. Real HF listing
and CORS were observed in Ego Lite; the user confirmed the model was visible.
Playwright initially could not launch because its matching Chromium was missing.
This second-round revision has not been built or tested yet.

### Diagnostics and rendering

Expand PERFORMANCE / 性能诊断 and export a JSON report for each measurement.
The load record includes list/index latency, serialized decode queue wait,
time to first delivered data chunk, transfer plus format validation, GLTF parse,
scene preparation, initial synchronous renderer submission, and total selection
latency. A same-SHA reuse records zero transfer/parse instead of pretending that
a new download happened. Timings include browser caching and scheduling, not
isolated network or GPU hardware timings. The first-render measurement means
CPU-side submission returned with a live WebGL context, not GPU completion or
a verified screen presentation. Use screenshots to confirm visual output.

The renderer record contains draw calls, triangles, allocated geometry/texture
counts, actual drawing-buffer size and pixel ratio, total submitted frames,
last CPU render duration and sampled interaction/rotation FPS. Counts include
shared environment/grid resources; they are not VRAM bytes or exact memory
usage. FPS is shown only during active interaction/rotation. At rest the
renderer must stop producing frames. The JSON report is generated only on
explicit export; no logging service or persistent asset cache is introduced.

Auto quality reduces pixel ratio to 70 percent while moving (roughly 49 percent
of the resting pixel count) and restores it after interaction. Full keeps the
resting pixel budget; Low uses 65 percent. All modes cap device pixel ratio at
2 and drawing area at about 2.5 million pixels, without changing GLB geometry
or texture resolution. The default Studio preset uses neutral tone mapping and
slightly stronger environment light; Neutral and Cinematic are alternatives.
Texture anisotropy is capped at 8 and device capability. Camera presets provide
perspective/front/side/top. Context recovery regenerates the shared PMREM
environment. Parsed but outdated models are disposed; embedded resource errors
are surfaced instead of intentionally presenting a textureless success.

### Next-round real Ego Lite acceptance

1. Start the updated dev server with start.bat (or sh start.sh) after checking
   that port 15173 is free or restarting only the old Gallery dev server.
   Read the installed ego-browser skill and usage guide before opening the page.
   Use the same existing task space when continuing earlier Ego Lite work.
2. Open the production collection and record initial list time, count and zero
   GLB requests on a normal startup. Select the known production job and each
   of the four delivered trial jobs. Verify the original material is visible,
   the selected ID and SHA agree, and capture an actual browser screenshot.
   Do not generate new Modal jobs or write to HF for this read-only test.
3. Export JSON diagnostics after each selection. Distinguish cold browser
   transfer from repeat viewing; do not clear the user's whole browser cache.
   Record index, transfer, decode, preparation, first submission, total and
   rendered pixel count. Compare the default Studio, Neutral and Cinematic
   presets at the same camera/exposure. Inspect texture fidelity and lighting.
4. In Auto mode, drag/orbit and enable rotation; observe reduced pixel ratio
   and sampled FPS. Disable rotation; confirm quality restores and frame count
   stops increasing after settling. Repeat Full and Low. Measure comparable
   viewport sizes, not FPS from an idle scene. Check top/front/side/reset and
   screenshot export.
5. Alternate the real production/trial assets at least ten times. Record
   geometry/texture counts after each settled model, comparing the same model
   at the same settings. Ensure only one canvas. Treat counts as leak proxies;
   actual browser/GPU memory, if available, must be measured separately.
   Rapidly select a different job during transfer and decode; only the latest
   job may remain. Validate context loss/restore through the synthetic test.
6. Enable HF Live Follow. Observe real ready status and reconnect; test
   simulated changes/reset/offline using unit/E2E fixtures. Real new-item event
   delivery requires an authorized independent upload or an existing producer;
   do not create/delete HF assets just to test. Record limitations explicitly.
7. Run npm run test and npm run build, then the Playwright suite after installing
   its pinned Chromium. The new tests cover quality bounds, instance disposal,
   cursor/reconnect/reset, timings, idle rendering, repeated switching, export
   and WebGL context recovery. Do not label the revision passed until these
   checks actually run.

For Ego Lite, browser-side diagnostics can be read without private app state:

    JSON.parse(document.querySelector('#load-metrics').dataset.report)
    JSON.parse(document.querySelector('#render-metrics').dataset.report)

The real-browser QA should use Ego Lite and verify screenshots. Automated
Playwright tests remain separate repeatable regression coverage.

Implementation status: second-round code and regression sources written;
new tests, build, real CORS/SSE recheck, actual visual/performance comparisons
and GPU memory measurements intentionally deferred to the next round.

## Cloudflare deployment

Run `npm ci` in gallery, then `deploy.bat` (Windows), `sh deploy.sh` (Linux),
or `node deploy.mjs`. The deploy script builds a same-origin HF proxy version,
then deploys the `sprint3d-gallery` Worker with Static Assets and Workers Cache.
Credentials come from the parent `.env` or the process environment; only
Wrangler receives the Cloudflare API token. No R2, D1, KV or Modal CPU required.
The local `npm run dev` / `npm run build` retain direct HF transport. Canonical
receipts and the direct original-download fallback remain unchanged.

The proxy permits only public Sprint3D job indexes, SHA-256 GLB assets, the
required tree listing endpoints and bucket event stream. It does not forward
user credentials. Response caching is disabled for live listings, one day for
published immutable receipts, one year for content-addressed GLBs; errors,
partial responses and SSE are not cached. Cache eviction remains possible.
Cloudflare origin access and HIT/MISS must be measured after deployment.


## HF-first transfer policy

The real PC2 Ego Lite comparison for the 69.31 MB production GLB measured
HF 16.36 s and Cloudflare 39.39 s; JSON was 7.25 s and 0.98 s respectively.
These are separate runs, not controlled throughput benchmarks. A subsequent
PC2 curl request to workers.dev timed out before connecting; CDN HIT/MISS
was not observed. The new default therefore favors Cloudflare metadata and
direct HF GLB bytes, instead of forcing all bytes through the Worker.

- Cloud Auto: HF first; on network failure, incomplete body or 8 s without data,
  cancel the active stream and try Cloudflare. There is a 300 s global budget.
- HF / Cloudflare: explicit source for the next comparison, no route fallback.
  Changing the selector reloads the selected model instead of reusing it.
- Resume: request the missing suffix; accept only an exact 206 Content-Range
  and identity encoding. A full 200 replaces the incomplete prefix. An
  unverifiable range or combined SHA-256 mismatch allows one full retry.
  No speculative parallel full downloads or application-managed GLB files.
- Metadata: Cloudflare first, up to 5 s to receive headers; network and
  transient HTTP failures fall back to HF within the existing 20 s budget.
  A 404 preserves the existing missing-namespace handling.
- Diagnostics: transfer attempts, source, offset, application-received
  bytes (including discarded bytes), elapsed time, CF-Cache-Status and CF-Ray
  colo when available; the UI displays current source, observed rate and ETA.
  A missing cache header means UNKNOWN, not a hit. Successful transfers
  preserve the original GLB and rendering settings.

Next acceptance: run unit tests and build, deploy a separate revision, then
use Ego Lite to compare Auto / HF / Cloudflare using identical GLB assets and
viewport. Record cold and warm requests separately, actual HTTP cache status,
TTFB, full download time, bytes, route changes and render time. Exercise an
interrupted download and malformed 206 before claiming recovery works. Do
not infer a cache hit from fast loading alone; distinguish browser cache
from CDN cache. Compression (Meshopt / KTX2) and R2 replication are separate
experiments, not enabled by this change.

## Independent Xet experiment

Xet is not a Gallery dependency. PC2 measured 13.00 s native (including two
metadata lookups), 15.37 s through the former Python service, and 16.36 s for
HF direct in separate runs of the 69,310,184-byte GLB. The small observed
Gallery gain did not justify a Python service, watchdog, or subprocess.
The original model bytes were verified by SHA-256. The numbers are not a
controlled network comparison.

To measure the native stream independently from the repository root:

    uv run --python 3.12 --script experiments/xet_stream_benchmark.py --path sprint3d/assets/sha256/1ba9a74303f904f1d813ec539165ac900c10141c312dd5eb3443da9bc2a95070.glb --size 69310184

This optional script uses anonymous HF metadata, native Xet, and incremental
SHA-256 without writing a GLB file. No server, browser bridge, cache or
startup integration. Local Gallery does not use it.

Run `npm test`, `npm run build`, and `npm run test:e2e` in gallery.
Local startup selects the latest job once; no background model prefetch.
A failure on direct HF is shown for manual retry; Cloudflare is available
as a fallback only when running the optional Worker deployment.
