"""Explicit remote acceptance of Volume-first HF delivery.

Run only after the offline tests pass. Uses fresh jobs in an isolated trial App;
no production deployment, no local GLB files, and no deletion of original media.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from delivery import INTENT, RECEIPT, namespace, object_paths, valid_receipt
from hf_bucket import DEFAULT_BUCKET, validate_bucket


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, report):
    from delivery import write_json
    write_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-name", help="modal-sprint3d-trial-*; omit for a fresh App")
    parser.add_argument("--deploy", action="store_true", help="deploy only the isolated trial App")
    parser.add_argument("--allow-public-hf", action="store_true", help="explicitly allow public test GLBs")
    parser.add_argument("--bucket", default=os.environ.get("SPRINT3D_HF_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--count", type=int, choices=(1, 4), default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--fault-receipt-loss", action="store_true",
                        help="delete only this run's newly written trial delivery receipt, then recover")
    parser.add_argument("--output", default="outputs/delivery-acceptance")
    args = parser.parse_args()
    if not args.allow_public_hf:
        parser.error("--allow-public-hf is required")
    if not args.app_name and not args.deploy:
        parser.error("--app-name is required when reusing a deployment")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    run_id = uuid.uuid4().hex[:12]
    app_name = args.app_name or f"modal-sprint3d-trial-delivery-{run_id}"
    if not app_name.startswith("modal-sprint3d-trial-"):
        parser.error("production App is forbidden")
    prefix = namespace(app_name)
    validate_bucket(args.bucket)
    os.environ["SPRINT3D_APP_NAME"] = app_name
    os.environ["SPRINT3D_HF_BUCKET"] = args.bucket
    import modal
    import modal_app as m
    from scripts.acceptance import previous_app_idle

    base = Path(args.output)
    out = (base if base.is_absolute() else ROOT / base) / run_id
    out.mkdir(parents=True, exist_ok=False)
    target = out / "report.json"
    report = {"status": "running", "app": app_name, "bucket": args.bucket,
              "hf_prefix": prefix, "calls": [], "jobs": [], "started_at": time.time()}
    save(target, report)

    def submit(label, method, *parameters):
        call = method.spawn(*parameters)
        row = {"stage": label, "call_id": call.object_id, "submitted_at": time.time(), "status": "running"}
        report["calls"].append(row)
        save(target, report)
        return call, row

    def collect(handle):
        call, row = handle
        try:
            value = call.get(timeout=args.timeout)
        except Exception as error:
            row.update(status="failed", error=type(error).__name__, finished_at=time.time())
            try:
                call.cancel()
            except Exception:
                row["cancel_failed"] = True
            save(target, report)
            raise
        row.update(status="passed", finished_at=time.time())
        save(target, report)
        return value

    def verify_job(result):
        jid = result["job_id"]
        require(result["status"] == "persisted", "GPU did not return a persisted receipt")
        require(result["delivery"]["status"] == "pending", "GPU unexpectedly waited for HF")
        intent = m.read_volume_json(f"jobs/{jid}/{INTENT}", max_bytes=65536)
        require(intent["app_name"] == app_name and intent["bucket"] == args.bucket,
                "trial intent scope mismatch")
        require(intent["sha256"] == result["sha256"] and intent["size"] == result["size"],
                "persisted intent does not match GPU result")
        require(all(p.startswith(prefix + "/") for p in object_paths(intent)), "unsafe HF namespace")
        return intent

    try:
        previous_app_idle(app_name, allow_missing=args.deploy)
        if args.deploy:
            subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"],
                           cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"), check=True)
        model = modal.Cls.from_name(app_name, "Sprint3DModel")()
        worker = modal.Function.from_name(app_name, "deliver_pending")
        identity = collect(submit("runtime_identity", model.runtime_identity))
        require(identity["source_sha256"] == m.runtime_source_sha256(), "deployed source differs")
        # Submit generation once per job. CPU delivery never calls the GPU.
        ids = [uuid.uuid4().hex for _ in range(args.count)]
        handles = [submit(f"generate_{jid}", model.smoke, jid, i, "huggingface")
                   for i, jid in enumerate(ids)]
        results = []
        intents = {}
        first_cpu = None
        for i, handle in enumerate(handles):
            result = collect(handle)
            require(result["job_id"] == ids[i], "wrong generation job")
            intents[ids[i]] = verify_job(result)
            results.append(result)
            m.save_local_result(result, str(out), time.perf_counter())
            if args.count == 4 and i == 0:
                # First job's delivery may overlap later GPU requests.
                first_cpu = submit("notify_first", worker, [ids[0]])
        if first_cpu:
            rows = collect(first_cpu)
            require(any(row["job_id"] == ids[0] and row["status"] == "delivered" for row in rows),
                    "first asynchronous delivery did not complete")
        # No notification for remaining jobs: exercise the same recovery scan
        # used by the scheduled production function.
        report["recovery_scan"] = collect(submit("recovery_scan", worker))
        save(target, report)
        for result in results:
            jid = result["job_id"]
            receipt = m.read_volume_json(f"jobs/{jid}/{RECEIPT}", max_bytes=65536)
            require(valid_receipt(receipt, intents[jid]), "invalid or missing durable HF receipt")
            refreshed = m.load_job_status(jid)
            require(refreshed["delivery"]["status"] == "delivered", "status refresh failed")
            m.save_local_result(refreshed, str(out), time.perf_counter())
            report["jobs"].append({"job_id": jid, "sha256": result["sha256"],
                                   "size": result["size"], "load_s": result.get("load_s"),
                                   "pipeline_wall_s": result.get("pipeline_wall_s"),
                                   "instance_id": result.get("instance_id"),
                                   "receipt": receipt})
            save(target, report)
        require(collect(submit("idempotent_repeat", worker, ids)) == [],
                "already delivered jobs were scheduled again")
        if args.fault_receipt_loss:
            jid = ids[0]
            # Scope is restricted to an ID generated by this run and a verified trial intent.
            require(intents[jid]["app_name"] == app_name and app_name.startswith("modal-sprint3d-trial-"),
                    "receipt fault scope mismatch")
            m.artifacts.remove_file(f"jobs/{jid}/{RECEIPT}")
            recovered = collect(submit("lost_receipt_recovery", worker, [jid]))
            require(len(recovered) == 1 and recovered[0]["status"] == "delivered"
                    and recovered[0]["asset_reused"] is True, "lost receipt did not reuse original HF object")
            receipt = m.read_volume_json(f"jobs/{jid}/{RECEIPT}", max_bytes=65536)
            require(valid_receipt(receipt, intents[jid]), "recovered receipt is invalid")
            report["receipt_loss"] = "passed"
        require(not any(out.rglob("*.glb")), "unexpected local GLB download")
        report["status"] = "passed"
        return 0
    except BaseException as error:
        report.update(status="failed", error=type(error).__name__)
        raise
    finally:
        report["finished_at"] = time.time()
        save(target, report)
        print("DELIVERY_ACCEPTANCE_REPORT", target, report["status"], flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
