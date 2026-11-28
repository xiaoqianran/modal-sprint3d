"""Explicitly roll the existing Modal App and benchmark loader variants.

No GPU work occurs on import. Run only in an agreed production test window.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP = "modal-sprint3d"
MODES = ("fast", "gpu", "gpu_stream")
ENV_KEYS = ("SPRINT3D_LOAD_MODE", "SPRINT3D_LOAD_AUDIT", "SPRINT3D_PROFILE_MEMORY",
            "SPRINT3D_RESOURCE_CPU", "SPRINT3D_RESOURCE_MEMORY")


def snapshot_status(first, second):
    if first["instance_id"] == second["instance_id"]:
        return "same_instance"
    return "restored" if first["capture_id"] == second["capture_id"] else "new_capture"


def parity_check(reference, actual, audit):
    """Compare same input/seed geometry and decoder inputs, not nondeterministic GLB bytes."""
    fields = ("camera", "prepared_size", "ss_tokens", "hr_tokens", "resolution",
              "source_vertices", "source_faces", "export_settings")
    for key in fields:
        if reference["stats"].get(key) != actual["stats"].get(key):
            raise RuntimeError(f"source parity differs: {key}")
    if audit:
        expected = reference.get("parity_sha256")
        if not expected or actual.get("parity_sha256") != expected:
            raise RuntimeError("decoder input hash parity failed or missing")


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
    return {"samples": len(rows), "observed_memory_max_bytes": peaks,
            "inference_median_s": median(r["timings"]["e2e_s"] for r in rows),
            "inference_max_s": max(r["timings"]["e2e_s"] for r in rows),
            "gpu_peak_mib": max(r["stats"]["cuda_peak_allocated_mib"] for r in rows)}


def run(args):
    # Remove stale shell values; selection is explicit and scoped to this subprocess.
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    config = {"mode": args.mode, "audit": args.audit, "memory_profile": True,
              "cpu": args.cpu, "memory_mib": args.memory}
    if args.restore_default:
        # Explicitly select the last validated CPU route even after GPU promotion.
        env["SPRINT3D_LOAD_MODE"] = "fast"
    else:
        env.update(zip(ENV_KEYS, (args.mode, str(int(args.audit)), "1",
                                 str(args.cpu), str(args.memory))))
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for key in ENV_KEYS:
        os.environ.pop(key, None)
        if key in env:
            os.environ[key] = env[key]
    if args.restore_default:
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
        if args.audit and not baseline["config"]["audit"]:
            raise ValueError("audit requires an audit reference report")
        if (args.cpu, args.memory) == (2, 8192):
            expected = {"mode": args.mode, "cpu": 4, "memory_mib": 16384}
            if any(baseline["config"].get(k) != v for k, v in expected.items()):
                raise ValueError("2H8G must reference the same validated 4H16G GPU loader")
        for row in baseline["results"]:
            key = (row["request"]["input_sha256"], row["request"]["seed"])
            reference[key] = row
    out = ROOT / args.output / f"{args.mode}-{args.cpu}h-{args.memory}m-{'audit' if args.audit else 'perf'}-{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    from modal_app import atomic_json, download_result, selected_kernel_seed
    import modal

    report = {"config": config, "status": "running", "deployment_s": None, "rounds": [],
              "results": [], "snapshot": None, "metrics_file": None}
    path = out / "report.json"
    atomic_json(path, report)
    start_utc = datetime.now(timezone.utc).isoformat()
    try:
        if args.deploy:
            assert selected_kernel_seed(), "validated kernel seed was not selected"
            started = time.perf_counter()
            subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"],
                           cwd=ROOT, env=env, check=True)
            report["deployment_s"] = time.perf_counter() - started
            atomic_json(path, report)
        model = modal.Cls.from_name(APP, "Sprint3DModel")()
        for i in range(args.rounds):
            started = time.perf_counter()
            results = model.benchmark.remote(uuid.uuid4().hex, args.same, args.varied, 0)
            elapsed = time.perf_counter() - started
            if len(results) != args.same + args.varied:
                raise RuntimeError("incomplete benchmark batch")
            for result in results:
                if result.get("experiment") != config:
                    raise RuntimeError("wrong deployed mode/resources; inspect current App before retrying")
                if not result["smoke"]["passed"] or result["smoke"]["texture_size"] != [4096, 4096]:
                    raise RuntimeError("GLB quality validation failed")
                if result["kernel_cache"]["status"] != "restored":
                    raise RuntimeError("kernel seed was not restored")
                profile = result["load_profile"]
                routes = [e for e in profile["events"] if e["stage"] == "base"]
                expected_route = "meta_assign" if args.mode == "fast" else args.mode
                if profile["mode"] != args.mode or len(routes) != 7 or any(e["route"] != expected_route for e in routes):
                    raise RuntimeError("incomplete loader route")
                if args.audit and args.mode != "fast" and not all(e["audited_tensors"] > 0 for e in routes):
                    raise RuntimeError("missing GPU tensor audit")
                if args.audit and not result.get("parity_sha256"):
                    raise RuntimeError("missing decoder hash")
                if reference:
                    key = (result["request"]["input_sha256"], result["request"]["seed"])
                    parity_check(reference[key], result, args.audit)
                download_result(result, str(out), started)
                report["results"].append(result)
                atomic_json(path, report)
            r = results[0]
            if any(v["instance_id"] != r["instance_id"] for v in results):
                raise RuntimeError("batch unexpectedly spans containers")
            report["rounds"].append({"instance_id": r["instance_id"], "capture_id": r["snapshot_capture_id"],
                                     "remote_wall_s": elapsed, "load_s": r["load_s"],
                                     "warmup_s": r["snapshot_warmup_s"], "capture_init_s": r["enter_s"],
                                     "memory": r.get("memory"), "summary": summarize(results)})
            atomic_json(path, report)
            print("LOADER_ROUND", json.dumps(report["rounds"][-1]), flush=True)
            if i + 1 < args.rounds:
                time.sleep(args.idle_seconds)
        report["snapshot"] = [snapshot_status(a, b) for a, b in zip(report["rounds"], report["rounds"][1:])]
        report["summary"] = summarize(report["results"])
        report["status"] = "passed" if report["snapshot"] and all(s == "restored" for s in report["snapshot"]) else "snapshot_unverified"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        atomic_json(path, report)
        # Minute buckets can arrive late; this export is supplemental, not a peak measurement.
        try:
            metrics = subprocess.run([sys.executable, "-m", "modal", "function", "metrics",
                                      f"{APP}/Sprint3DModel.*", "--since", start_utc,
                                      "--bucket-size", "1m", "--group", "cpu", "--group", "memory",
                                      "--group", "gpu", "--json"], cwd=ROOT, env=env,
                                     capture_output=True, text=True, encoding="utf-8", timeout=90)
            if metrics.returncode == 0:
                data = json.loads(metrics.stdout)
                atomic_json(out / "modal-metrics.json", data)
                report["metrics_file"] = "modal-metrics.json"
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
    parser.add_argument("--mode", choices=MODES, default="fast")
    parser.add_argument("--deploy", action="store_true", help="roll existing production App before benchmarking")
    parser.add_argument("--restore-default", action="store_true", help="roll back to fast 4H16G without running GPU tests")
    parser.add_argument("--audit", action="store_true", help="weight/decoder bitwise audit; do not use audit timings for performance")
    parser.add_argument("--reference", help="path to passed matching reference report")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory", type=int, default=16384, help="MiB request, no hard limit")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--same", type=int, default=1)
    parser.add_argument("--varied", type=int, default=2)
    parser.add_argument("--idle-seconds", type=int, default=75)
    parser.add_argument("--output", default="outputs/loader-study")
    args = parser.parse_args()
    if not args.restore_default:
        if (args.cpu, args.memory) not in ((4, 16384), (2, 8192)):
            parser.error("supported configurations: 4H16G and 2H8G")
        if args.cpu == 2 and args.mode == "fast":
            parser.error("2H8G is only for the validated GPU candidate")
        if not 2 <= args.rounds <= 5 or not 1 <= args.same <= 10 or not 0 <= args.varied <= 10 or args.idle_seconds <= 60:
            parser.error("rounds=2..5, same=1..10, varied=0..10, idle-seconds>60")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
