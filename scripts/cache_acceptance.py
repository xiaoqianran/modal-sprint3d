"""Focused converted-checkpoint cache acceptance.

Default: cache-only local tests. The opt-in remote stage runs four small phases
on an isolated trial App; it never deploys the production App.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.acceptance import APP, clean_env, compare_cache_provenance, git, previous_app_idle, require, run_logged

BENCHMARK = ROOT / "scripts" / "benchmark_loaders.py"
STATE_LOCK = Lock()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def is_trial_app_name(name: str) -> bool:
    prefix = APP + "-trial-"
    return (
        isinstance(name, str) and name.startswith(prefix) and len(name) <= 64
        and name.isascii() and all(char.isalnum() or char == "-" for char in name)
        and len(name) > len(prefix)
    )


def cache_phase_summary(report: dict, integrity: str, statuses: set[str]) -> dict:
    require(report.get("status") == "passed", "cache phase did not pass")
    results = report.get("results") or []
    require(results, "cache phase has no result")
    routes = [e for e in results[0]["load_profile"]["events"] if e.get("stage") == "base"]
    require(len(routes) == 7, "cache phase must cover all seven base checkpoints")

    eligible = []
    for event in routes:
        info = event.get("cache") or {}
        if info.get("eligible") is True:
            require(info.get("integrity_mode") == integrity, "unexpected cache integrity mode")
            require(event.get("converted_cache") in statuses, "unexpected cache route status")
            eligible.append(info)

    require(eligible, "no checkpoint is eligible for converted caching")
    evidence = report["rounds"][0].get("cache_evidence")
    require(isinstance(evidence, dict), "cache provenance is missing")
    require(evidence.get("eligible") == len(eligible) == evidence.get("covered"),
            "cache coverage is incomplete")
    require(len(evidence.get("payloads", {})) == len(eligible), "cache payload evidence is incomplete")
    times = [float(row.get("verify_s", 0.0)) for row in eligible]
    return {"integrity": integrity, "eligible": len(eligible),
            "verify_s_total": sum(times), "verify_s_max": max(times), "evidence": evidence}


def request_key(row: dict) -> tuple:
    request = row.get("request") or {}
    require(all(k in request for k in ("release", "input_sha256", "seed")),
            "request identity is incomplete")
    return request["release"], request["input_sha256"], request["seed"]


def compare_loads(baseline: dict, cached: dict, min_speedup_pct: float = 5.0) -> dict:
    base_rows, cache_rows = baseline.get("results") or [], cached.get("results") or []
    require(base_rows and len(base_rows) == len(cache_rows), "A/B sample counts differ")
    require([request_key(r) for r in base_rows] == [request_key(r) for r in cache_rows],
            "A/B requests must use identical release, input and seed")
    base = median(float(r["load_s"]) for r in base_rows)
    candidate = median(float(r["load_s"]) for r in cache_rows)
    require(base > 0 and candidate > 0, "invalid model load duration")
    speedup = (base - candidate) / base * 100
    decision = ("faster" if speedup >= min_speedup_pct else
                "inconclusive" if speedup > -min_speedup_pct else "slower")
    return {"baseline_load_s": base, "cached_load_s": candidate,
            "speedup_pct": speedup, "cached_over_baseline_pct": -speedup,
            "minimum_speedup_pct": min_speedup_pct, "decision": decision}


def validate_profile(report: dict, mode: str, audit: bool, cache: str, direct: bool) -> None:
    config, policy = report.get("config", {}), report.get("runtime_policy", {})
    require(config.get("mode") == mode and config.get("audit") is audit, "loader mode/audit mismatch")
    require(policy.get("converted_cache") == cache, "converted-cache mode mismatch")
    require(policy.get("stream_direct") is direct, "Direct Stream setting mismatch")


def run_phase(name: str, flags: list[str], out: Path, app_name: str,
              args: argparse.Namespace, state: dict, report_path: Path,
              deploy: bool = False) -> tuple[Path, dict]:
    phase_dir = out / name
    phase_dir.mkdir(parents=True)
    command = [
        sys.executable, str(BENCHMARK), "--app-name", app_name,
        "--output", str(phase_dir), "--rounds", "1", "--same", "1", "--varied", "0",
        "--startup-wait", str(args.startup_wait), "--remote-timeout", str(args.remote_timeout),
        *flags,
    ]
    if getattr(args, "verify_download", False):
        command.append("--verify-download")
    if deploy:
        command.append("--deploy")
    with STATE_LOCK:
        state["phases"][name] = {"status": "running", "command": command}
        save_json(report_path, state)
    log = phase_dir / "execution.log"
    try:
        run_logged(command, log, env=clean_env())
        reports = list(phase_dir.glob("*/report.json"))
        require(len(reports) == 1, f"expected one report in {phase_dir}")
        path = reports[0]
        report = json.loads(path.read_text(encoding="utf-8"))
        require(report.get("status") == "passed", f"{name} report did not pass")
    except Exception as error:
        with STATE_LOCK:
            state["phases"][name].update(status="failed", error=str(error), log=str(log))
            save_json(report_path, state)
        raise
    with STATE_LOCK:
        state["phases"][name] = {"status": "passed", "report": str(path), "log": str(log)}
        save_json(report_path, state)
    return path, report


def run_preflight() -> dict:
    """Run only cache tests; no Modal API calls or deployments."""
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    subprocess.run(
        ["git", "diff", "HEAD", "--exit-code", "--", "src", "native", "env",
         "modal_wheels.py", "pyproject.toml"],
        cwd=ROOT, check=True,
    )
    import py_compile

    py_compile.compile(str(Path(__file__)), doraise=True)
    py_compile.compile(str(ROOT / "tests" / "test_cache_acceptance.py"), doraise=True)
    sys.path.insert(0, str(ROOT / "tests"))
    from test_cache_acceptance import CacheAcceptanceTests
    from test_modal_app import LoaderExperimentTests

    names = sorted(n for n in dir(LoaderExperimentTests)
                   if n.startswith("test_") and "converted" in n)
    require(names, "no converted-cache unit tests found")
    suite = unittest.TestSuite(LoaderExperimentTests(n) for n in names)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CacheAcceptanceTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful(), "focused cache tests failed")
    return {"status": "passed", "existing_cache_tests": len(names),
            "harness_tests": suite.countTestCases() - len(names), "total": result.testsRun}


def run_remote(args: argparse.Namespace) -> int:
    run_id = uuid.uuid4().hex[:10]
    app_name = args.app_name
    require(is_trial_app_name(app_name), "remote tests only allow modal-sprint3d-trial-* Apps")
    previous_app_idle(app_name, allow_missing=False)

    base = Path(args.output)
    out = (base if base.is_absolute() else ROOT / base) / f"cache-{run_id}"
    out.mkdir(parents=True, exist_ok=False)
    report_path = out / "cache-acceptance.json"
    state = {
        "status": "running", "app_name": app_name, "git_head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short").splitlines(),
        "started_at": datetime.now(timezone.utc).isoformat(), "phases": {}, "parallel_performance": not args.serial_performance,
    }
    save_json(report_path, state)

    try:
        build_path, build = run_phase(
            "01_build_cpu", ["--mode", "fast", "--audit", "--converted-cache", "build"],
            out, app_name, args, state, report_path, deploy=not args.reuse_deployed,
        )
        validate_profile(build, "fast", True, "build", False)
        built = cache_phase_summary(build, "full_sha256", {"prepared", "already_prepared"})

        audit_path, audit = run_phase(
            "02_audit_cached_gpu",
            ["--mode", "gpu_stream", "--stream-direct", "--converted-cache", "read",
             "--audit", "--reference", str(build_path)],
            out, app_name, args, state, report_path,
        )
        validate_profile(audit, "gpu_stream", True, "read", True)
        audited = cache_phase_summary(audit, "full_sha256", {"hit"})
        compare_cache_provenance(build, audit)

        def performance_phase(name, cache):
            flags = ["--mode", "gpu_stream", "--stream-direct", "--converted-cache", cache]
            return run_phase(name, flags, out, app_name, args, state, report_path)

        if args.serial_performance:
            baseline_path, baseline = performance_phase("03_direct_stream", "off")
            cached_path, cached = performance_phase("04_cached_direct_stream", "read")
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                baseline_future = pool.submit(performance_phase, "03_direct_stream", "off")
                cached_future = pool.submit(performance_phase, "04_cached_direct_stream", "read")
                baseline_path, baseline = baseline_future.result()
                cached_path, cached = cached_future.result()
        validate_profile(baseline, "gpu_stream", False, "off", True)
        validate_profile(cached, "gpu_stream", False, "read", True)
        cached_summary = cache_phase_summary(cached, "immutable_receipt", {"hit"})
        compare_cache_provenance(build, cached)

        hashes = {r.get("source_sha256") for r in (build, audit, baseline, cached)}
        require(len(hashes) == 1 and None not in hashes, "source fingerprint changed between phases")
        performance = compare_loads(baseline, cached, args.min_speedup_pct)
        performance["cache_verify_s_total"] = cached_summary["verify_s_total"]
        performance["cache_verify_s_max"] = cached_summary["verify_s_max"]
        evidence = built["evidence"]
        state.update(
            cache={
                "eligible": evidence["eligible"], "covered": evidence["covered"],
                "source_bytes": evidence["source_bytes"], "payload_bytes": evidence["payload_bytes"],
                "saved_bytes": evidence["saved_bytes"],
                "saved_pct": evidence["saved_bytes"] / evidence["source_bytes"] * 100,
                "build_integrity": built["integrity"], "audit_integrity": audited["integrity"],
                "cold_start_integrity": cached_summary["integrity"],
            },
            performance=performance,
            reports={"build": str(build_path), "audit": str(audit_path),
                     "uncached": str(baseline_path), "cached": str(cached_path)},
        )
        state["status"] = {
            "faster": "passed", "inconclusive": "review_required", "slower": "failed"
        }[performance["decision"]]
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["error"] = "verify remote calls stopped before reusing the trial App"
        raise
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_json(report_path, state)
        print("CACHE_ACCEPTANCE_REPORT", report_path, "STATUS", state["status"], flush=True)
    return 0 if state["status"] == "passed" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "remote"), default="preflight")
    parser.add_argument("--allow-rollout", action="store_true",
                        help="allow deployment of an isolated trial App only")
    parser.add_argument("--app-name", help="existing modal-sprint3d-trial-* App name (required for remote runs)")
    parser.add_argument("--verify-download", action="store_true", help="explicit local GLB verification")
    parser.add_argument("--serial-performance", action="store_true", help="disable parallel A/B for isolated timing")
    parser.add_argument("--reuse-deployed", action="store_true", help="reuse an idle trial App without redeploying")
    parser.add_argument("--output", default="outputs/cache-acceptance")
    parser.add_argument("--startup-wait", type=int, default=900)
    parser.add_argument("--remote-timeout", type=int, default=2100)
    parser.add_argument("--min-speedup-pct", type=float, default=5.0)
    args = parser.parse_args()
    if min(args.startup_wait, args.remote_timeout) < 1:
        parser.error("timeouts must be positive")
    if not 0 <= args.min_speedup_pct <= 50:
        parser.error("min-speedup-pct must be between 0 and 50")
    if args.app_name and not is_trial_app_name(args.app_name):
        parser.error("--app-name must start with modal-sprint3d-trial-")
    if (args.stage == "remote" or args.reuse_deployed) and not args.app_name:
        parser.error("specify the existing trial App with --app-name")
    if args.stage == "remote" and not args.allow_rollout:
        parser.error("remote stage requires --allow-rollout; production App is never accepted")
    print("CACHE_PREFLIGHT", json.dumps(run_preflight(), ensure_ascii=False), flush=True)
    if args.stage == "preflight":
        return 0
    return run_remote(args)


if __name__ == "__main__":
    raise SystemExit(main())
