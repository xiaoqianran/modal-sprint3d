# Volume-first GLB delivery

Event-driven delivery does not change the GPU loader defaults, cache format,
model weights, mesh quality or existing artifact paths.

## Runtime contract

- The GPU writes the original GLB, input, camera and full result into the existing
  unpublished directory. For HF jobs it also writes a small immutable
  delivery.intent.json into that same directory. The existing directory rename
  and Volume V2 commit publish them together.
- The GPU returns a small persisted receipt after the commit. It never calls
  Hugging Face or waits for HF delivery. The existing 60-second GPU scale-down
  window is unchanged; physical GPU capacity can remain warm independently.
- After commit, the GPU submits an explicit job ID to `deliver_committed` and
  returns the child call ID. The deployed App has no periodic schedule or
  client-side notification. If dispatch raises, the parent is retried by Modal
  and reuses the verified persisted GLB. HF mode requires a deployed App.
- The CPU function uses one container, up to eight jobs per call and up to four
  concurrent content groups. It verifies source bytes and the public HF object
  with streaming SHA-256. It does not copy GLBs to a temporary local file.
  Repeated content addresses are serialized within a batch.
- HF errors never request GPU inference. Delivery retries are independent from
  generation. Integrity mismatch fails closed; transient errors persist retry
  evidence before raising to Modal's native retry policy (five retries).
  Explicit retry by job ID is available after exhaustion or cancellation. Each
  explicit retry performs one recovery attempt; it does not replay the force flag
  through Modal's automatic retries.
- Existing result.json files without an intent are not migrated or uploaded.
  A retry with an existing job ID cannot change the original delivery policy.
  No Volume originals, historical outputs, or HF objects are automatically
  deleted. The deployed CPU function requires explicit IDs and never enumerates
  historical directories. Before migrating an old deployment, audit any
  unfinished intents once and explicitly retry their IDs if appropriate.
- The CPU return/receipt contains only small metadata. Remote HF indices contain
  the GLB content hash, size, release, job ID and URL, not the original input or
  full diagnostic report.

## Configuration

Default bucket: seachen/modal-vllm-sglang-assets, the bucket documented by
modal-vllm-sglang. The CPU image alone uses huggingface-hub>=2.4,<3.
The GPU and weight downloader retain the original pinned dependencies.

Set SPRINT3D_HF_BUCKET in the deployment environment to override the bucket.
The selected bucket and App are frozen into every new HF intent. The
huggingface-secret Modal Secret must contain HF_TOKEN with bucket write access.
The implementation verifies public URLs without passing credentials; the bucket
must support public read access. **HF mode publishes public GLBs.** Use
--delivery volume for sensitive or non-public work. No credential is stored in
Volume or local reports.

Production paths:
  sprint3d/assets/sha256/<sha256>.glb
  sprint3d/jobs/<job_id>.json

Trial paths:
  sprint3d/trials/<trial-app>/assets/sha256/<sha256>.glb
  sprint3d/trials/<trial-app>/jobs/<job_id>.json

Neither trial nor production Apps enable a recovery schedule. Do not deploy two
writers with the same production App identity concurrently. Trial and
production workers select only their own immutable intents.

## CLI after successful deployment

    python -m modal run modal_app.py::main --image-path picture.png
    python -m modal run modal_app.py::main --image-path picture.png --delivery volume
    python -m modal run modal_app.py::main --job-id <job_id>
    python -m modal run modal_app.py::main --job-id <job_id> --download
    python -m modal run modal_app.py::main --job-id <job_id> --retry-delivery

Default local output is outputs/<job_id>/result.json. Refresh by job ID to
retrieve a verified HF URL. Explicit --download uses the existing integrity
checked Volume-to-local GLB path. Existing local GLB files are never removed.
The benchmark mode (--same/--varied) is Volume-only by default and uses small
RPC receipts. It downloads GLBs only with --download. The loader benchmark
and focused cache acceptance scripts only download with --verify-download.
The comprehensive scripts/acceptance.py still requests local GLB validation
explicitly because its final-geometry gate requires actual local files.

## Test handoff (not executed)

Run offline tests first using the existing SDK environment, from this repo:

    python -m unittest discover -s tests -p test_delivery.py -v
    python -m unittest discover -s tests -p test_hf_bucket.py -v
    python -m unittest discover -s tests -p test_modal_app.py -v
    python scripts/cache_acceptance.py --stage preflight

Then run a real four-job trial, with explicit public-HF permission and
optionally a lost-receipt recovery. The script uses an isolated App, never
deploys production, and records GPU/CPU call identities and times.

    python scripts/delivery_acceptance.py --deploy --allow-public-hf --count 4 --fault-receipt-loss

Use --count 1 for the cheapest smoke. Use --app-name <existing-trial-app>
without --deploy to reuse a matching idle deployment. No GLB is downloaded
locally by the script. For the optional fault, only a receipt newly created by
that same run is removed and then restored; no original artifact is deleted.
Source/hash corruption, upload failure and index/receipt failure are tested
with offline fakes; no external network outage is injected.

Check the report under outputs/delivery-acceptance/<run_id>/report.json:
all jobs persisted, correct trial namespace, verified HF receipt and index,
idempotent replay, cloud-side dispatch, no local GLBs. Inspect the Modal GPU/CPU
container timeline separately: a successful RPC proves the GPU call returned
without waiting for HF, not that the GPU container was instantly destroyed.

Only after these tests succeed should the changes be reviewed for merge,
committed/pushed and rolled out to production. Trial App, trial HF objects and
Volume originals are retained for examination; stop the trial App explicitly
when finished. No automatic cleanup is part of this change.
