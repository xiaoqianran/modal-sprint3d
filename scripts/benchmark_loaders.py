"""Benchmark parameterized loader variants in one deployed Modal App.

Deploy once; subsequent benchmark commands select independent parameter pools.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP = "modal-sprint3d"
MODES = ("fast", "gpu", "gpu_stream")
ENV_KEYS = ("SPRINT3D_DEFAULT_MODE", "SPRINT3D_APP_NAME", "SPRINT3D_LOAD_MODE", "SPRINT3D_LOAD_AUDIT", "SPRINT3D_PROFILE_MEMORY",
            "SPRINT3D_RESOURCE_CPU", "SPRINT3D_RESOURCE_MEMORY",
            "SPRINT3D_OPTIMIZE_REQUEST", "SPRINT3D_RETAIN_ALLOCATOR", "SPRINT3D_CONVERTED_CACHE",
            "SPRINT3D_AUX_GPU", "SPRINT3D_STUDENT_GPU", "SPRINT3D_PREFETCH_BASE", "SPRINT3D_SHARE_NAF",
            "SPRINT3D_DEVICE_ATLAS", "SPRINT3D_STREAM_OVERLAP", "SPRINT3D_GPU_TEXTURE_PACK")


def bounded_remote(method, args, timeout, on_call):
    """Persist call identity, then bound waiting including queue/startup time."""
    from modal.exception import TimeoutError as ModalTimeoutError

    call = method.spawn(*args)

    def cancel():
        try:
            # Do not stop the shared App or terminate unrelated containers.
            call.cancel()
            return None
        except Exception as error:
            return f"cancel failed for {call.object_id}: {error}"

    try:
        on_call(call.object_id)
    except BaseException as error:
        failure = cancel()
        if failure:
            error.add_note(failure)
        raise
    try:
        return call.get(timeout=timeout)
    except KeyboardInterrupt as error:
        failure = cancel()
        if failure:
            error.add_note(failure)
        raise
    except (ModalTimeoutError, TimeoutError) as error:
        failure = cancel()
        detail = f"remote call {call.object_id} exceeded {timeout}s; inspect Modal startup logs"
        if failure:
            detail += f"; {failure}"
        raise TimeoutError(detail) from error


def snapshot_verified(states):
    """The first new capture establishes the reusable snapshot; all later hops must restore."""
    if not states:
        return False
    restorations = states[1:] if states[0] == "new_capture" else states
    return bool(restorations) and all(state == "restored" for state in restorations)


def validate_kernel_cache_status(status, seed_selected):
    expected = "restored" if seed_selected else "disabled"
    if status != expected:
        raise RuntimeError(f"kernel cache status {status!r}; expected {expected!r}")


def snapshot_status(first, second):
    for row in (first, second):
        if not all(isinstance(row.get(k), str) and row[k] for k in ("instance_id", "capture_id")):
            raise RuntimeError("missing snapshot identity")
    if first["instance_id"] == second["instance_id"]:
        if first["capture_id"] != second["capture_id"]:
            raise RuntimeError("one live instance reported different snapshot captures")
        return "same_instance"
    return "restored" if first["capture_id"] == second["capture_id"] else "new_capture"


EARLY_STAGE_ORDER = ("preprocess_s", "camera_s", "ss_condition_s", "ss_initial_noise_s",
                     "ss_rollout_s", "ss_decode_support_s", "lr_condition_s", "lr_initial_noise_s",
                     "lr_rollout_s", "hr_upsampled_coords", "hr_upsample_support_s")


def first_stage_difference(reference, actual):
    left, right = reference.get("parity_stages", {}), actual.get("parity_stages", {})
    for key in EARLY_STAGE_ORDER:
        if key not in left or key not in right:
            return {"stage": key, "reason": "missing trace"}
        if left[key] != right[key]:
            return {"stage": key, "reference": left[key], "actual": right[key]}
    return None


def validate_runtime_receipt(receipt, config, policy, source_sha, handshake=False):
    """Require the deployed adapter revision as well as the parameter handshake."""
    if receipt.get("source_sha256") != source_sha:
        raise RuntimeError("remote adapter source fingerprint mismatch; redeploy the intended revision")
    if receipt.get("experiment") != config or receipt.get("runtime_policy") != policy:
        raise RuntimeError("runtime receipt mismatch")
    if handshake and receipt.get("load_profile_mode") != config["mode"]:
        raise RuntimeError("runtime loader mode mismatch")


PARITY_FIELDS = ("camera", "prepared_size", "ss_tokens", "hr_tokens", "resolution",
                 "source_vertices", "source_faces", "export_settings")
DECODER_HASH_KEYS = {"fine_coords", "fine_latent", "texture_latent"}


def validate_parity_receipt(row, audit):
    """Even a one-sample standalone run must contain complete parity evidence."""
    stats = row.get("stats", {})
    if any(k not in stats or stats[k] is None for k in PARITY_FIELDS):
        raise RuntimeError("source parity evidence missing")
    if audit:
        hashes = row.get("parity_sha256", {})
        if (set(hashes) != DECODER_HASH_KEYS or
                not all(isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha)
                        for sha in hashes.values())):
            raise RuntimeError("incomplete decoder input hashes")
        stages = row.get("parity_stages", {})
        if set(stages) != set(EARLY_STAGE_ORDER) or not all(stages.values()):
            raise RuntimeError("incomplete early-stage trace")


def parity_check(reference, actual, audit):
    """Compare same input/seed geometry and decoder inputs, not nondeterministic GLB bytes."""
    for key in PARITY_FIELDS:
        if key not in reference["stats"] or key not in actual["stats"]:
            raise RuntimeError(f"source parity evidence missing: {key}")
        if reference["stats"][key] != actual["stats"][key]:
            raise RuntimeError(f"source parity differs: {key}: {reference['stats'][key]!r} != "
                               f"{actual['stats'][key]!r}")
    if audit:
        expected = reference.get("parity_sha256")
        if not expected or actual.get("parity_sha256") != expected:
            raise RuntimeError("decoder input hash parity failed or missing")
        if reference.get("parity_stages") or actual.get("parity_stages"):
            difference = first_stage_difference(reference, actual)
            if difference:
                raise RuntimeError(f"early stage parity differs: {difference['stage']}")


def converted_cache_evidence(routes, action, audit=False):
    """Fail closed for benchmarks; production cache reads may fall back."""
    if action not in ("build", "read"):
        raise ValueError("cache evidence requires build or read")
    if len(routes) != 7 or len({e["label"] for e in routes}) != 7:
        raise RuntimeError("incomplete converted checkpoint coverage")
    payloads = {}
    source_bytes = 0
    eligible_count = 0
    for event in routes:
        info = event.get("cache", {})
        status = event.get("converted_cache")
        if type(info.get("eligible")) is not bool or not info.get("key"):
            raise RuntimeError("missing converted checkpoint identity")
        if not info["eligible"]:
            if (status != "not_worth_storing" or info.get("payload_bytes") != 0
                    or info.get("payload_sha256") is not None):
                raise RuntimeError(f"unexpected cache for ineligible checkpoint: {event['label']}")
            continue
        eligible_count += 1
        allowed = ("prepared", "already_prepared") if action == "build" else ("hit",)
        if status not in allowed:
            raise RuntimeError(f"eligible checkpoint did not {action}: {event['label']}: {status}")
        integrity = info.get("integrity_mode")
        expected_integrity = "full_sha256" if action == "build" or audit else "immutable_receipt"
        if integrity != expected_integrity:
            raise RuntimeError(f"unexpected cache integrity mode for {event['label']}: {integrity}")
        key, size = info["key"], info.get("payload_bytes", 0)
        sha = info.get("payload_sha256")
        if (key in payloads or not re.fullmatch(r"[a-f0-9]{64}", key)
                or not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                or not info["target_bytes"] < size < info["source_bytes"]):
            raise RuntimeError("invalid converted checkpoint receipt")
        payloads[key] = {"size": size, "sha256": sha}
        source_bytes += info["source_bytes"]
    if not payloads:
        raise RuntimeError("no checkpoint eligible for conversion")
    payload_bytes = sum(item["size"] for item in payloads.values())
    return {"eligible": eligible_count, "covered": len(payloads),
            "payloads": payloads, "source_bytes": source_bytes,
            "payload_bytes": payload_bytes, "saved_bytes": source_bytes - payload_bytes}


def summarize(rows):
    memory = []
    for row in rows:
        stages = row.get("memory", {})
        memory.extend(stages.get("capture", {}).values())
        memory.extend(v for k, v in stages.items() if k != "capture")
        memory.extend(e.get("memory", {}) for e in row["load_profile"]["events"])
    peaks = {}
    for key in ("rss_peak_bytes", "VmRSS_bytes", "VmHWM_bytes", "RssAnon_bytes",
                "Pss_bytes", "Private_Dirty_bytes", "cgroup_current_bytes", "cgroup_peak_bytes"):
        values = [sample[key] for sample in memory if isinstance(sample.get(key), int)]
        if values:
            peaks[key] = max(values)
    summary = {"samples": len(rows), "observed_memory_max_bytes": peaks,
               "inference_median_s": median(r["timings"]["e2e_s"] for r in rows),
               "inference_max_s": max(r["timings"]["e2e_s"] for r in rows),
               "gpu_peak_mib": max(r["stats"]["cuda_peak_allocated_mib"] for r in rows)}
    walls = [r["pipeline_wall_s"] for r in rows if "pipeline_wall_s" in r]
    if walls:
        summary["pipeline_wall_median_s"] = median(walls)
    allocator = [r["stats"]["allocator"] for r in rows if "allocator" in r["stats"]]
    if allocator:
        summary["allocator"] = {
            "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in allocator),
            "end_reserved_max_bytes": max(r["reserved_bytes"] for r in allocator),
            "stage_kept": sum(r["stage_kept"] for r in allocator),
            "stage_trimmed": sum(r["stage_trimmed"] for r in allocator),
            "end_trimmed": sum(r["end_trimmed"] for r in allocator),
        }
    mesh_runtime = [r["stats"]["mesh_runtime"] for r in rows if "mesh_runtime" in r["stats"]]
    if mesh_runtime:
        summary["mesh_runtime"] = {
            key: sum(r.get(key, 0) for r in mesh_runtime)
            for key in ("texture_maps", "texture_bytes_transferred", "texture_reference_bytes",
                        "texture_audited_maps", "texture_stage_stream_waits")
        }
    summary["mesh_stage_median_s"] = {}
    for key in ("to_glb_s", "tex_condition_s", "tex_rollout_s", "tex_decode_s",
                "glb_bake_finalize_s", "export_s"):
        durations = [r["timings"][key] for r in rows if key in r["timings"]]
        if durations:
            summary["mesh_stage_median_s"][key] = median(durations)
    return summary


def runtime_policy(args):
    return {"optimize_request": args.optimized_request,
            "retain_allocator": not args.no_retain_allocator,
            "converted_cache": args.converted_cache, "aux_gpu": args.gpu_aux,
            "student_gpu": args.gpu_students,
            "prefetch_base": args.prefetch_base, "share_naf": args.share_naf,
            "device_atlas": args.device_atlas, "stream_overlap": args.stream_overlap,
            "gpu_texture_pack": args.gpu_texture_pack, "stream_direct": args.stream_direct,
            "autotune_policy": "full" if args.audit else "one",
            "model_quality": "student"}


def run(args):
    # Remove stale shell values; selection is explicit and scoped to this subprocess.
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    config = {"mode": args.mode, "audit": args.audit, "memory_profile": True,
              "cpu": args.cpu, "memory_mib": args.memory}
    policy = runtime_policy(args)
    env["SPRINT3D_APP_NAME"] = args.app_name
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for key in ENV_KEYS:
        os.environ.pop(key, None)
        if key in env:
            os.environ[key] = env[key]
    if args.restore_default:
        # Emergency production rollback only; normal variants never redeploy.
        env["SPRINT3D_DEFAULT_MODE"] = "fast"
        subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"],
                       cwd=ROOT, env=env, check=True)
        return 0

    if args.audit and args.mode != "fast" and not args.reference:
        raise ValueError("candidate audit requires --reference to the fast audit report")
    if (args.cpu, args.memory) == (2, 8192) and not args.reference:
        raise ValueError("2H8G requires --reference to a validated 4H16G report")
    reference = {}
    if args.reference:
        baseline = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        if baseline.get("status") != "passed":
            raise ValueError("reference report must have passed")
        if baseline["config"]["audit"] != args.audit:
            raise ValueError("reference and candidate audit scopes must match")
        if not baseline.get("results"):
            raise ValueError("reference report contains no samples")
        if (args.cpu, args.memory) == (2, 8192):
            expected = {"mode": args.mode, "cpu": 4, "memory_mib": 16384}
            if any(baseline["config"].get(k) != v for k, v in expected.items()) or baseline.get("runtime_policy") != policy:
                raise ValueError("2H8G must reference the same validated 4H16G GPU loader and policy")
        for row in baseline["results"]:
            validate_parity_receipt(row, args.audit)
            key = (row["request"]["release"], row["request"]["input_sha256"], row["request"]["seed"])
            if key in reference:
                parity_check(reference[key], row, args.audit)
            else:
                reference[key] = row
    out = ROOT / args.output / f"{args.mode}-{args.cpu}h-{args.memory}m-{'audit' if args.audit else 'perf'}-{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    from modal_app import RuntimeConfig, bind_runtime, atomic_json, save_local_result, selected_kernel_seed, runtime_source_sha256, read_benchmark_receipt
    import modal

    runtime = RuntimeConfig(**config, **policy)
    source_sha = runtime_source_sha256()
    kernel_seed_selected = bool(selected_kernel_seed())
    report = {"source_sha256": source_sha, "app_name": args.app_name, "config": config, "runtime_policy": policy,
              "kernel_seed_selected": kernel_seed_selected, "status": "running", "deployment_s": None,
              "snapshot_required": args.rounds > 1, "rounds": [],
              "results": [], "raw_rounds": [], "snapshot": None, "metrics_file": None,
              "remote_calls": []}
    path = out / "report.json"
    atomic_json(path, report)
    start_utc = datetime.now(timezone.utc).isoformat()

    def invoke(name, method, *call_args, timeout=None):
        record = {"stage": name, "status": "submitting"}
        report["remote_calls"].append(record)
        atomic_json(path, report)
        def submitted(call_id):
            record.update(call_id=call_id, status="running")
            atomic_json(path, report)
            print("REMOTE_CALL", name, call_id, flush=True)
        try:
            result = bounded_remote(method, call_args, timeout or args.remote_timeout, submitted)
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            atomic_json(path, report)
            raise
        record["status"] = "passed"
        atomic_json(path, report)
        return result

    try:
        if args.deploy and not args.snapshot_only:
            assert kernel_seed_selected, "validated kernel seed was not selected"
        if args.deploy:
            started = time.perf_counter()
            subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"],
                           cwd=ROOT, env=env, check=True)
            report["deployment_s"] = time.perf_counter() - started
            atomic_json(path, report)
        # Let the prior revision scale down before routing to the new revision.
        # Probing an old live instance repeatedly would extend its idle lifetime.
        if args.deploy:
            time.sleep(75)
        model = bind_runtime(modal.Cls.from_name(args.app_name, "Sprint3DModel"), runtime)
        handshake_started = time.perf_counter()
        identity = invoke("runtime_identity", model.runtime_identity, timeout=args.startup_wait)
        report["runtime_identity_wall_s"] = time.perf_counter() - handshake_started
        report["runtime_identity"] = identity
        atomic_json(path, report)
        validate_runtime_receipt(identity, config, policy, source_sha, handshake=True)
        print("RUNTIME_IDENTITY_OK", json.dumps(identity), flush=True)
        audit_seen = {}
        for i in range(args.rounds):
            started = time.perf_counter()
            same, varied = (1, 0) if args.restore_single and i > 0 else (args.same, args.varied)
            batch_id = uuid.uuid4().hex
            receipt = invoke(f"benchmark_round_{i + 1}", model.benchmark, batch_id, same, varied, 0, True)
            results = read_benchmark_receipt(receipt, batch_id)
            elapsed = time.perf_counter() - started
            raw_path = out / f"round-{i + 1:02d}-raw.json"
            atomic_json(raw_path, results)
            report["raw_rounds"].append(raw_path.name)
            atomic_json(path, report)
            if len(results) != same + varied:
                raise RuntimeError("incomplete benchmark batch")
            round_cache = None
            for result in results:
                try:
                    validate_runtime_receipt(result, config, policy, source_sha)
                except RuntimeError:
                    report["unexpected_receipt"] = {k: result.get(k) for k in
                        ("job_id", "source_sha256", "experiment", "runtime_policy", "instance_id", "snapshot_capture_id")}
                    atomic_json(path, report)
                    raise
                if not result["smoke"]["passed"] or result["smoke"]["texture_size"] != [4096, 4096]:
                    raise RuntimeError("GLB quality validation failed")
                validate_kernel_cache_status(result["kernel_cache"]["status"], kernel_seed_selected)
                if result.get("delivery_version") != 2 or result.get("cache_hit"):
                    raise RuntimeError("expected fresh delivery v2 job")
                if result.get("commit_scope") != "batch" or not result.get("batch_commit_id"):
                    raise RuntimeError("missing batch commit evidence")
                if result["delivery_timings"].get("artifact_copy_s") != 0 or result["delivery_timings"].get("volume_reload_s") != 0:
                    raise RuntimeError("unexpected per-job copy or reload")
                profile = result["load_profile"]
                routes = [e for e in profile["events"] if e["stage"] == "base"]
                expected_route = "meta_assign" if args.mode == "fast" else args.mode
                if profile["mode"] != args.mode or len(routes) != 7 or any(e["route"] != expected_route for e in routes):
                    raise RuntimeError("incomplete loader route")
                if policy["stream_direct"]:
                    transfer = profile.get("transfer", {})
                    if transfer.get("direct_tensors", 0) <= 0 or transfer.get("direct_bytes", 0) <= 0:
                        raise RuntimeError("direct stream did not transfer any real tensors")
                    if any(e.get("transfer", {}).get("direct_tensors", 0)
                           + e.get("transfer", {}).get("staged_tensors", 0) <= 0 for e in routes):
                        raise RuntimeError("incomplete checkpoint transfer evidence")
                    if args.audit and any(e["transfer"]["direct_tensors"] + e["transfer"]["staged_tensors"]
                                          != e["audited_tensors"] for e in routes):
                        raise RuntimeError("transfer count differs from weight audit")
                elif profile.get("transfer", {}).get("direct_tensors", 0):
                    raise RuntimeError("unexpected direct stream route")
                if policy["student_gpu"]:
                    student_reads = [e for e in profile["events"] if e["stage"] == "students_read" and e.get("route") == "gpu"]
                    student_binds = [e for e in profile["events"] if e["stage"] == "students_bind" and e.get("route") == "gpu_assign"]
                    if (profile.get("student_route") != "gpu_assign" or len(student_reads) != 1
                            or student_reads[0]["adapters"] != 4 or len(student_binds) != 4
                            or sum(e["tensors"] for e in student_binds) != student_reads[0]["tensors"]):
                        raise RuntimeError("incomplete GPU student route")
                    if args.audit:
                        audits = [e for e in profile["events"] if e["stage"] == "students_audit"]
                        if (len(audits) != 1 or audits[0]["tensors"] != student_reads[0]["tensors"]
                                or any(e["audited_tensors"] != e["tensors"] for e in student_binds)):
                            raise RuntimeError("incomplete GPU student byte audit")
                elif profile.get("student_route") != "upstream":
                    raise RuntimeError("unexpected GPU student route")
                if policy["aux_gpu"]:
                    aux = {stage: [e.get("route") for e in profile["events"] if e["stage"] == stage]
                           for stage in ("dinov3", "moge", "rmbg")}
                    if aux["dinov3"].count("gpu") != 1 or aux["moge"] != ["gpu_meta_assign"] or aux["rmbg"] != ["gpu"]:
                        raise RuntimeError(f"incomplete direct auxiliary route: {aux}")
                elif profile.get("aux_gpu"):
                    raise RuntimeError("unexpected direct auxiliary route")
                if args.mode != "fast":
                    if policy["optimize_request"] and result["stats"].get("camera_input") != "memory_rgb":
                        raise RuntimeError("in-memory camera path was not used")
                    if policy["optimize_request"]:
                        stats = result["stats"]
                        mesh_runtime = stats.get("mesh_runtime", {})
                        if policy["device_atlas"] and stats.get("mesh_timings", {}).get("atlas_input_route") != "gpu_resident":
                            raise RuntimeError("GPU-resident atlas route not used")
                        if args.stream_overlap and mesh_runtime.get("texture_stage_stream_waits") != 3:
                            raise RuntimeError("texture stream-local timing route not used")
                        if args.gpu_texture_pack:
                            if mesh_runtime.get("texture_maps") != 4:
                                raise RuntimeError("incomplete GPU texture packing")
                            if mesh_runtime["texture_reference_bytes"] != 4 * mesh_runtime["texture_bytes_transferred"]:
                                raise RuntimeError("unexpected texture transfer size")
                            if args.audit and mesh_runtime.get("texture_audited_maps") != 4:
                                raise RuntimeError("incomplete CPU/GPU texture byte audit")
                    if policy["optimize_request"] and not args.audit:
                        allocator = result["stats"].get("allocator", {})
                        if allocator.get("retain") != policy["retain_allocator"]:
                            raise RuntimeError("wrong CUDA allocator policy")
                if args.prefetch_base and (not profile.get("prefetch_base") or profile.get("prefetch_hits", 0) < 1):
                    raise RuntimeError("no actual checkpoint prefetch")
                if args.share_naf and (not profile.get("naf_shared") or profile.get("naf_instances") != 1):
                    raise RuntimeError("NAF sharing did not take effect")
                if args.converted_cache != "off":
                    evidence = converted_cache_evidence(routes, args.converted_cache, audit=args.audit)
                    if round_cache is None:
                        round_cache = evidence
                    elif round_cache != evidence:
                        raise RuntimeError("converted cache provenance differs within batch")
                    if report["rounds"] and evidence != report["rounds"][0]["cache_evidence"]:
                        raise RuntimeError("converted cache provenance changed across rounds")
                if args.audit and args.mode != "fast" and not all(e["audited_tensors"] > 0 for e in routes):
                    raise RuntimeError("missing GPU tensor audit")
                validate_parity_receipt(result, args.audit)
                key = (result["request"]["release"], result["request"]["input_sha256"], result["request"]["seed"])
                expected = reference[key] if reference else audit_seen.setdefault(key, result) if args.audit else None
                if expected is not None and expected is not result:
                    try:
                        parity_check(expected, result, args.audit)
                    except RuntimeError as exc:
                        report["parity_failure"] = {
                            "kind": "candidate" if reference else "reference_repeatability",
                            "reference_job": expected["job_id"], "candidate_job": result["job_id"],
                            "reference_stats": expected["stats"], "actual_stats": result["stats"],
                            "first_stage_difference": first_stage_difference(expected, result) if args.audit else None,
                            "error": str(exc)}
                        atomic_json(path, report)
                        raise
            groups = {}
            for row in results:
                groups.setdefault(row["batch_commit_id"], []).append(row)
            if len(groups) != (len(results) + 3) // 4 or any(
                    not 1 <= len(members) <= 4 or any(r["batch_commit_size"] != len(members) for r in members)
                    for members in groups.values()):
                raise RuntimeError("unexpected explicit commit grouping")
            with ThreadPoolExecutor(max_workers=min(args.download_workers, len(results))) as executor:
                for downloaded in executor.map(lambda result: save_local_result(result, str(out), started, download=args.verify_download), results):
                    report["results"].append(downloaded)
                    atomic_json(path, report)
            r = results[0]
            if any(v["instance_id"] != r["instance_id"] for v in results):
                raise RuntimeError("batch unexpectedly spans containers")
            report["rounds"].append({"instance_id": r["instance_id"], "capture_id": r["snapshot_capture_id"],
                                     "remote_wall_s": elapsed, "load_s": r["load_s"],
                                     "commit_groups": len(groups), "batch_reload_s": r["batch_reload_s"],
                                     "warmup_s": r["snapshot_warmup_s"], "capture_init_s": r["enter_s"],
                                     "warmup_timings": r.get("warmup_timings"),
                                     "transfer": r["load_profile"].get("transfer", {}),
                                     "aux_routes": [e for e in r["load_profile"]["events"]
                                                    if e["stage"] in ("dinov3", "moge", "rmbg", "naf")],
                                     "prefetch_hits": r["load_profile"].get("prefetch_hits", 0),
                                     "naf_instances": r["load_profile"].get("naf_instances"),
                                     "converted_cache": {e["label"]: e.get("converted_cache") for e in routes},
                                     "cache_evidence": round_cache,
                                     "memory": r.get("memory"), "summary": summarize(results)})
            if len(report["rounds"]) > 1:
                report["rounds"][-1]["snapshot_state"] = snapshot_status(*report["rounds"][-2:])
            atomic_json(path, report)
            print("LOADER_ROUND", json.dumps(report["rounds"][-1]), flush=True)
            if i + 1 < args.rounds:
                time.sleep(args.idle_seconds)
        report["snapshot"] = [snapshot_status(a, b) for a, b in zip(report["rounds"], report["rounds"][1:])]
        report["summary"] = summarize(report["results"])
        report["snapshot_verified"] = snapshot_verified(report["snapshot"])
        if args.check_idempotence:
            first = results[0]
            repeated = invoke("idempotent_retry", model.smoke, first["job_id"], first["request"]["seed"])
            if not repeated.get("cache_hit") or any(repeated[k] != first[k] for k in ("job_id", "path", "size", "sha256", "request")):
                raise RuntimeError("idempotent retry did not return original verified job")
            try:
                invoke("idempotent_conflict", model.smoke, first["job_id"], first["request"]["seed"] + 1)
            except ValueError as exc:
                if "different request" not in str(exc):
                    raise
                report["remote_calls"][-1]["status"] = "expected_rejection"
            else:
                raise RuntimeError("same job ID accepted a different seed")
            report["idempotence"] = "passed"
        report["status"] = ("passed" if not report["snapshot_required"] or report["snapshot_verified"]
                            else "snapshot_unverified")
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "operator interrupted"
        raise
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        atomic_json(path, report)
        # Minute buckets can arrive late; this export is supplemental, not a peak measurement.
        try:
            metrics = subprocess.run([sys.executable, "-m", "modal", "function", "metrics",
                                      f"{args.app_name}/Sprint3DModel.*", "--since", start_utc,
                                      "--bucket-size", "1m", "--group", "cpu", "--group", "memory",
                                      "--group", "gpu", "--json"], cwd=ROOT, env=env,
                                     capture_output=True, text=True, encoding="utf-8", timeout=90)
            if metrics.returncode == 0:
                data = json.loads(metrics.stdout)
                atomic_json(out / "modal-metrics.json", data)
                report["metrics_file"] = "modal-metrics.json"
                report["metrics_scope"] = "app/class aggregate; may include other parameter pools"
                report["minute_metrics"] = {}
                for series in data["series"]:
                    if series["name"] not in ("cpu_usage_avg", "cpu_requested_avg",
                                              "memory_usage_avg", "memory_requested_avg", "gpu_memory_avg"):
                        continue
                    values = [p["value"] for p in series["points"]
                              if p["value"] is not None and p["value"] > 0]
                    if values:
                        report["minute_metrics"][series["name"]] = {
                            "positive_buckets": len(values), "unit": series["unit"],
                            "median": median(values), "max_minute_mean": max(values)}
            else:
                report["metrics_error"] = metrics.stderr[-1000:]
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
            report["metrics_error"] = str(error)
        atomic_json(path, report)
        print("REPORT", path, flush=True)
    return 0 if report["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-name", default=APP, help="isolated experiment App; default is production")
    parser.add_argument("--mode", choices=MODES, default="fast")
    parser.add_argument("--deploy", action="store_true", help="deploy the shared App once; omit for additional configurations")
    parser.add_argument("--snapshot-only", action="store_true",
                        help="verify memory snapshot restoration without requiring a published kernel-cache seed")
    parser.add_argument("--restore-default", action="store_true", help="roll back to fast 4H16G without running GPU tests")
    parser.add_argument("--audit", action="store_true", help="weight/decoder bitwise audit; do not use audit timings for performance")
    parser.add_argument("--reference", help="path to passed matching reference report")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory", type=int, default=16384, help="MiB request, no hard limit")
    parser.add_argument("--rounds", type=int, default=2, help="one round does not verify snapshot restoration")
    parser.add_argument("--restore-single", action="store_true", help="after round one, run only one repeated sample")
    parser.add_argument("--check-idempotence", action="store_true", help="retry last round's first job, reject changed seed")
    parser.add_argument("--same", type=int, default=1)
    parser.add_argument("--varied", type=int, default=2)
    parser.add_argument("--idle-seconds", type=int, default=75)
    parser.add_argument("--startup-wait", type=int, default=900,
                        help="client-side handshake deadline including GPU queue/startup, seconds")
    parser.add_argument("--remote-timeout", type=int, default=2100,
                        help="client-side deadline for each benchmark or idempotency call, seconds")
    parser.add_argument("--output", default="outputs/loader-study")
    parser.add_argument("--verify-download", action="store_true", help="explicit local GLB download and SHA-256 verification")
    parser.add_argument("--download-workers", type=int, default=4,
                        help="parallel SDK downloads, between 1 and 8")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--optimized-request", action="store_true", help="enable the optimized GPU request path")
    group.add_argument("--legacy-request", dest="optimized_request", action="store_false")
    parser.set_defaults(optimized_request=False)
    parser.add_argument("--no-retain-allocator", action="store_true", help="clear CUDA allocator at every existing boundary")
    parser.add_argument("--converted-cache", choices=("off", "read", "build"), default="off",
                        help="opt-in derived checkpoint cache; build only on fast CPU-reference route")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu-aux", action="store_true", help="direct auxiliary GPU load")
    group.add_argument("--legacy-aux", dest="gpu_aux", action="store_false")
    parser.set_defaults(gpu_aux=False)
    parser.add_argument("--gpu-students", action="store_true", help="direct Student/LoRA GPU load")
    parser.add_argument("--stream-direct", action="store_true", help="gpu_stream: copy exact-layout CPU mmap tensors straight into final GPU storage")
    parser.add_argument("--prefetch-base", action="store_true", help="prefetch one base checkpoint on a separate CUDA stream")
    parser.add_argument("--share-naf", action="store_true", help="share one frozen NAF and deduplicate guide hooks")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device-atlas", action="store_true", help="GPU-resident atlas input")
    group.add_argument("--legacy-atlas", dest="device_atlas", action="store_false")
    parser.set_defaults(device_atlas=False)
    parser.add_argument("--stream-overlap", action="store_true", help="use stream-local waits for texture stages")
    parser.add_argument("--gpu-texture-pack", action="store_true", help="convert texture maps to uint8 before D2H")
    args = parser.parse_args()
    if args.app_name != APP and not (args.app_name.startswith(APP + "-trial-") and args.app_name.isascii() and all(c.isalnum() or c == "-" for c in args.app_name) and len(args.app_name) <= 64):
        parser.error("isolated App must use modal-sprint3d-trial-<name>")
    if not args.restore_default:
        if (args.device_atlas or args.stream_overlap or args.gpu_texture_pack) and not args.optimized_request:
            parser.error("mesh candidates require --optimized-request")
        if args.mode == "fast" and (args.gpu_aux or args.gpu_students or args.optimized_request):
            parser.error("GPU optimizations require a GPU loader")
        if not 1 <= args.download_workers <= 8:
            parser.error("download-workers must be 1..8")
        if min(args.startup_wait, args.remote_timeout) < 1:
            parser.error("remote deadlines must be positive")
        if args.stream_direct and args.mode != "gpu_stream":
            parser.error("--stream-direct requires --mode gpu_stream")
        if args.prefetch_base and (args.mode != "gpu" or args.audit or args.converted_cache != "off"):
            parser.error("base prefetch requires gpu, no audit and converted cache off")
        if args.share_naf and args.mode == "fast":
            parser.error("NAF sharing is a GPU-mode candidate")
        if args.converted_cache == "build" and args.mode != "fast":
            parser.error("cache build requires --mode fast")
        if args.converted_cache == "read" and args.mode == "fast":
            parser.error("cache read requires a GPU mode")
        if (args.cpu, args.memory) not in ((4, 16384), (2, 8192)):
            parser.error("supported configurations: 4H16G and 2H8G")
        if args.cpu == 2 and args.mode == "fast":
            parser.error("2H8G is only for the validated GPU candidate")
        if not 1 <= args.rounds <= 5 or not 1 <= args.same <= 10 or not 0 <= args.varied <= 10 or args.idle_seconds <= 60:
            parser.error("rounds=1..5, same=1..10, varied=0..10, idle-seconds>60")
        if args.snapshot_only and args.rounds < 2:
            parser.error("--snapshot-only requires at least two rounds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
