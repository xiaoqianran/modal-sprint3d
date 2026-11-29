"""Volume-first GLB delivery. Pure Python; no Modal/CUDA imports."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

from hf_bucket import HuggingFaceBucket, IntegrityError, public_url, sha256_file, validate_bucket

PRODUCTION_APP = "modal-sprint3d"
MAX_BATCH = 8
MAX_WORKERS = 4
MAX_ATTEMPTS = 6
INTENT = "delivery.intent.json"
RECEIPT = "delivery.receipt.json"
RETRY = "delivery.retry.json"
_JOB = re.compile(r"[A-Za-z0-9_-]{1,80}")
_SHA = re.compile(r"[a-f0-9]{64}")


def job_id(value):
    if not isinstance(value, str) or not _JOB.fullmatch(value):
        raise ValueError("invalid job ID")
    return value


def namespace(app_name):
    if app_name == PRODUCTION_APP:
        return "sprint3d"
    if (isinstance(app_name, str) and app_name.startswith(PRODUCTION_APP + "-trial-")
            and len(app_name) <= 64 and re.fullmatch(r"[A-Za-z0-9-]+", app_name)):
        return f"sprint3d/trials/{app_name}"
    raise ValueError("HF delivery requires production or an isolated Sprint3D trial App")


def validate_policy(policy, app_name, bucket):
    if policy not in ("volume", "huggingface"):
        raise ValueError("delivery must be volume or huggingface")
    if policy == "huggingface":
        namespace(app_name)
        validate_bucket(bucket)


def write_json(path: Path, value: dict):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_intent(result, app_name, bucket):
    intent = {
        "version": 1, "provider": "huggingface", "app_name": app_name,
        "bucket": bucket, "job_id": result["job_id"], "path": result["path"],
        "size": result["size"], "sha256": result["sha256"],
        "release": result["request"]["release"],
    }
    validate_intent(intent)
    return intent


def validate_intent(intent, expected_job=None):
    if not isinstance(intent, dict) or intent.get("version") != 1 or intent.get("provider") != "huggingface":
        raise ValueError("invalid delivery intent")
    jid = job_id(intent.get("job_id"))
    if expected_job is not None and jid != expected_job:
        raise ValueError("delivery job mismatch")
    if intent.get("path") != f"jobs/{jid}/output.glb":
        raise ValueError("invalid source path")
    if type(intent.get("size")) is not int or intent["size"] <= 12:
        raise ValueError("invalid source size")
    for key in ("sha256", "release"):
        if not isinstance(intent.get(key), str) or not _SHA.fullmatch(intent[key]):
            raise ValueError(f"invalid {key}")
    namespace(intent.get("app_name"))
    validate_bucket(intent.get("bucket"))
    return intent


def assert_frozen_policy(folder, result, policy, app_name, bucket):
    expected = make_intent(result, app_name, bucket) if policy == "huggingface" else None
    stored = result.get("delivery_intent")
    if stored != expected:
        raise ValueError("job_id already used with a different delivery policy")
    if stored is not None and read_json(folder / INTENT) != stored:
        raise IntegrityError("delivery intent does not match published result")


def compact_result(result):
    """Small RPC result; full diagnostics remain in the Volume."""
    keys = ("job_id", "path", "size", "sha256", "request", "timings", "load_s",
            "pipeline_wall_s", "delivery_timings", "instance_id", "snapshot_capture_id",
            "smoke", "cache_hit", "native_wheel_hashes")
    value = {key: result[key] for key in keys if key in result}
    value["status"] = "persisted"
    intent = result.get("delivery_intent")
    value["delivery"] = {"status": "pending", "bucket": intent["bucket"]} if intent else {"status": "not_requested"}
    return value


def object_paths(intent):
    prefix = namespace(intent["app_name"])
    return (f"{prefix}/assets/sha256/{intent['sha256']}.glb",
            f"{prefix}/jobs/{intent['job_id']}.json")


def index_bytes(intent):
    asset_path, _ = object_paths(intent)
    record = {"version": 1, "job_id": intent["job_id"], "release": intent["release"],
              "size": intent["size"], "sha256": intent["sha256"],
              "asset_path": asset_path, "url": public_url(intent["bucket"], asset_path)}
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def valid_receipt(receipt, intent):
    if not isinstance(receipt, dict) or receipt.get("status") != "delivered":
        return False
    asset, index = object_paths(intent)
    return (
        receipt.get("intent") == intent and receipt.get("verification") == "sha256"
        and receipt.get("url") == public_url(intent["bucket"], asset)
        and receipt.get("index_url") == public_url(intent["bucket"], index)
        and receipt.get("index_sha256") == hashlib.sha256(index_bytes(intent)).hexdigest()
    )


def optional_json(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def status(intent, receipt=None, retry=None, *, now=None):
    if intent is None:
        return {"status": "not_requested"}
    if valid_receipt(receipt, intent):
        return {k: receipt[k] for k in ("status", "url", "index_url", "verification")}
    if isinstance(retry, dict) and retry.get("intent") == intent:
        attempts, error = retry.get("attempts"), retry.get("error")
        if type(attempts) is int and attempts > 0 and isinstance(error, str):
            if retry.get("permanent") is True:
                return {"status": "failed", "attempts": attempts, "error": error}
            # Modal owns retry scheduling. The persisted record is evidence,
            # not a second timer that could suppress the next native retry.
            return {"status": "retry_wait", "attempts": attempts, "error": error}
    return {"status": "pending"}


def verified_source(root, intent):
    source = root / intent["path"]
    if (source.resolve() != root.resolve() / intent["path"]
            or source.is_symlink() or source.parent.is_symlink()):
        raise IntegrityError("unsafe source location")
    if not source.is_file():
        raise FileNotFoundError("committed GLB is missing")
    if source.stat().st_size != intent["size"] or sha256_file(source) != intent["sha256"]:
        raise IntegrityError("Volume GLB does not match its published receipt")
    return source


def failure_record(intent, previous, error, now):
    prior = previous.get("attempts", 0) if isinstance(previous, dict) and previous.get("intent") == intent else 0
    attempts = (prior if type(prior) is int and 0 <= prior < MAX_ATTEMPTS else 0) + 1
    code = error.code if isinstance(error, HTTPError) else None
    permanent = (isinstance(error, IntegrityError) or code in (400, 401, 403, 413, 422)
                 or attempts >= MAX_ATTEMPTS)
    # Do not persist exception strings, URLs with query credentials, or tokens.
    return {"intent": intent, "attempts": attempts, "error": type(error).__name__,
            "http_status": code, "permanent": permanent,
            "next_retry_at": None}


def discover(root, app_name, ids=None, *, force=False, now=None, strict=False):
    jobs = root / "jobs"
    if ids is not None:
        candidates = [jobs / job_id(jid) for jid in dict.fromkeys(ids)]
        if len(candidates) > MAX_BATCH:
            raise ValueError("too many targeted jobs")
    else:
        if strict:
            raise ValueError("delivery requires explicit job IDs")
        if force:
            raise ValueError("force retry requires explicit job IDs")
        candidates = sorted(jobs.iterdir()) if jobs.is_dir() else []
    found = []
    for folder in candidates:
        # No reading large result.json files or legacy jobs without an intent.
        if folder.is_symlink() or not (folder / INTENT).is_file() or not (folder / "result.json").is_file():
            if strict:
                raise FileNotFoundError(f"committed delivery intent missing: {folder.name}")
            continue
        intent = optional_json(folder / INTENT)
        try:
            validate_intent(intent, folder.name)
        except ValueError:
            if strict:
                raise
            print(f"INVALID_DELIVERY_INTENT job={folder.name}", flush=True)
            continue
        if intent["app_name"] != app_name:
            if strict:
                raise ValueError("delivery App mismatch")
            continue
        receipt = optional_json(folder / RECEIPT)
        retry = optional_json(folder / RETRY)
        state = status(intent, receipt, retry, now=now)["status"]
        if state == "delivered" or (state == "failed" and not force):
            continue
        found.append((folder, intent))
        if len(found) >= MAX_BATCH:
            break
    return found


def deliver_job(root, folder, intent, *, provider_factory=HuggingFaceBucket, now=None):
    previous = optional_json(folder / RETRY)
    try:
        source = verified_source(root, intent)
        provider = provider_factory(intent["bucket"])
        asset_path, index_path = object_paths(intent)
        asset = provider.publish(source, asset_path, intent["size"], intent["sha256"])
        index = index_bytes(intent)
        index_sha = hashlib.sha256(index).hexdigest()
        published_index = provider.publish(index, index_path, len(index), index_sha)
        receipt = {"status": "delivered", "intent": intent, "verification": "sha256",
                   "url": asset["url"], "index_url": published_index["url"],
                   "index_sha256": index_sha, "asset_reused": asset["reused"],
                   "delivered_at": time.time() if now is None else now}
        if not valid_receipt(receipt, intent):
            raise IntegrityError("HF receipt does not match frozen intent")
        write_json(folder / RECEIPT, receipt)
        return {"job_id": intent["job_id"], "status": "delivered", "url": receipt["url"],
                "asset_reused": receipt["asset_reused"]}
    except Exception as error:
        retry = failure_record(intent, previous, error, time.time() if now is None else now)
        write_json(folder / RETRY, retry)
        return {"job_id": intent["job_id"], "status": "failed" if retry["permanent"] else "retry_wait",
                "error": retry["error"], "attempts": retry["attempts"]}


def deliver_batch(root, app_name, ids=None, *, force=False, provider_factory=HuggingFaceBucket, now=None, strict=False):
    """One caller at a time per App; disjoint content groups can run in parallel."""
    pending = discover(root, app_name, ids, force=force, now=now, strict=strict)
    groups = {}
    for folder, intent in pending:
        groups.setdefault((intent["bucket"], intent["sha256"]), []).append((folder, intent))
    if not groups:
        return []

    def run_group(group):
        return [deliver_job(root, folder, intent, provider_factory=provider_factory, now=now)
                for folder, intent in group]

    # Equal content addresses must not race each other in a batch.
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(groups))) as pool:
        return [row for batch in pool.map(run_group, groups.values()) for row in batch]
