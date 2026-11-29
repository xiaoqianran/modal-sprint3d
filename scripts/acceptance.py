"""Release acceptance for the cumulative Sprint3D optimizations.

Default: local preflight only. GPU stages require explicit maintenance-window
authorization and the exact previous deployed commit. Never deploy on import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_loaders import APP, ENV_KEYS

REQUIRED_STATS = ("camera", "prepared_size", "ss_tokens", "hr_tokens", "resolution",
                  "source_vertices", "source_faces", "output_vertices", "output_faces",
                  "export_settings")
FILES = ("modal_app.py", "modal_mesh.py", "modal_wheels.py", "delivery.py", "hf_bucket.py", "scripts/benchmark_loaders.py",
         "scripts/acceptance.py", "tests/test_modal_app.py", "weights/sources.json")


class ReviewRequired(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, value):
    path = Path(path)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))
    os.replace(temp, path)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return env


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def fingerprints():
    return {name: digest_file(ROOT / name) for name in FILES}


def run_logged(args, log, *, cwd=ROOT, env=None, allowed_exit_codes=(0,)):
    log = Path(log)
    print("RUN", subprocess.list2cmdline([str(a) for a in args]), "LOG", log, flush=True)
    with log.open("wb") as f:
        result = subprocess.run(args, cwd=cwd, env=env or clean_env(), stdout=f, stderr=subprocess.STDOUT)
    if result.returncode not in allowed_exit_codes:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 10000))
            message = f.read().decode("utf-8", errors="replace")
            print(message.encode(sys.stdout.encoding or "utf-8", errors="backslashreplace").decode(sys.stdout.encoding or "utf-8"), flush=True)
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")


def preflight(out):
    """No remote calls; run lightweight adapter regressions and verify cache identity."""
    run_logged(["git", "diff", "--check"], out / "diff-check.log")
    run_logged(["git", "diff", "HEAD", "--exit-code", "--", "src", "native", "env", "modal_wheels.py", "pyproject.toml"],
               out / "pinned-sources.log")
    run_logged([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_modal_app.py", "-v"],
               out / "unit-tests.log")
    code = ("import json, sys, modal_app as m; "
            "runtime=m.RuntimeConfig(**json.loads(sys.argv[1])); "
            "assert m.selected_kernel_seed()==m.KERNEL_CACHE_SEED and m.selected_kernel_seed(); "
            "m.bind_runtime(m.Sprint3DModel,runtime); "
            "print(runtime.parameters(),m.selected_kernel_seed())")
    profiles = {
        "default": {},
        "cpu_reference": {"mode": "fast"},
        "audit": {"audit": True},
        "gpu_stream": {"mode": "gpu_stream"},
        "gpu_stream_direct": {"mode": "gpu_stream", "stream_direct": True},
        "converted_build": {"mode": "fast", "converted_cache": "build"},
        "converted_read": {"converted_cache": "read"},
        "converted_direct_read": {"mode": "gpu_stream", "stream_direct": True, "converted_cache": "read"},
        "advanced": {"prefetch_base": True, "share_naf": True, "student_gpu": True,
                     "aux_gpu": True, "optimize_request": True, "device_atlas": True,
                     "stream_overlap": True, "gpu_texture_pack": True},
        "smaller_reservation": {"cpu": 2, "memory_mib": 8192},
    }
    for name, flags in profiles.items():
        run_logged([sys.executable, "-c", code, json.dumps(flags)], out / f"config-{name}.log")

    return {"status": "passed", "profiles": list(profiles)}


def volume_probe(out, hard_faults=False):
    """Run the existing ephemeral prepare App, not the GPU App."""
    import modal_app as m
    run_id = "accept_" + uuid.uuid4().hex
    path = out / "volume.json"
    result = {"status": "running", "namespace": f"/artifacts/.acceptance/{run_id}",
              "actions": [], "hard_faults": "not_requested"}
    save_json(path, result)
    # CPU probe only. It deliberately uses synthetic fixtures rather than real jobs.
    with m.prepare_app.run():
        def call(action):
            row = m.acceptance_delivery_probe.remote(run_id, action)
            result["actions"].append(row)
            save_json(path, result)
            return row

        try:
            seed, recovered, verified = [call(a) for a in ("seed", "recover", "verify")]
            require(len({r["instance"] for r in (seed, recovered, verified)}) == 3,
                    "CPU probe did not provide independent call evidence")
            task_ids = [r["container_task_id"] for r in (seed, recovered, verified)]
            if all(task_ids):
                require(len(set(task_ids)) == 3, "CPU probe reused a container despite single-use policy")
            result["container_task_ids"] = task_ids
            require(len(verified["rows"]) == 4, "microbatch visibility incomplete")
            # Independent SDK streaming verification, not just a mounted read.
            for row in verified["rows"]:
                sha = hashlib.sha256()
                size = 0
                remote_path = f".acceptance/{run_id}/{row['path']}"
                for chunk in m.artifacts.read_file(remote_path):
                    sha.update(chunk)
                    size += len(chunk)
                require((size, sha.hexdigest()) == (row["size"], row["sha256"]),
                        f"SDK volume read differs: {remote_path}")
            if hard_faults:
                for action in ("fault_stage", "fault_rename"):
                    remote = m.acceptance_delivery_probe.spawn(run_id, action)
                    try:
                        remote.get(timeout=150)
                    except Exception as exc:
                        result["actions"].append({"action": action, "call_id": remote.object_id,
                                                  "error": type(exc).__name__, "message": str(exc)[:500]})
                        # Stop any platform retry before checking committed evidence.
                        try:
                            remote.cancel(terminate_containers=True)
                        except Exception as cancel_error:
                            result["actions"][-1]["cancel_error"] = str(cancel_error)[:300]
                            # Do not proceed if a timeout leaves a possibly live writer.
                            if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
                                raise RuntimeError("hard-fault call may still be running") from cancel_error
                        save_json(path, result)
                    else:
                        raise RuntimeError(f"hard fault unexpectedly returned success: {action}")
                # Verify marker, actual committed filesystem state, and recovery
                # independently; a remote exception alone never counts as a pass.
                repaired = call("fault_recover")
                confirmed = call("fault_verify")
                require(repaired["instance"] != confirmed["instance"], "fault verification instance repeated")
                result["hard_faults"] = "passed"
            call("cleanup")
            result["status"] = "passed"
        except BaseException as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            # Preserve only this isolated namespace for diagnosis on failure.
            raise
        finally:
            save_json(path, result)
    return result


def glb_signature(path, expected):
    """Validate pinned single-mesh GLB and fingerprint final geometry/PBR payloads.

    No new dependencies, no full GLB copy. Encoded image bytes are compared
    conservatively; different PNG encoding is a manual-review condition,
    not evidence of different decoded pixels by itself.
    """
    path = Path(path)
    require(path.stat().st_size == expected["size"], f"wrong GLB length: {path}")
    require(digest_file(path) == expected["sha256"], f"wrong GLB SHA: {path}")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, version, total = struct.unpack_from("<4sII", data)
        require(magic == b"glTF" and version == 2 and total == len(data), "invalid GLB header")
        offset, chunks = 12, {}
        while offset < total:
            require(offset + 8 <= total, "truncated GLB chunk")
            size, kind = struct.unpack_from("<I4s", data, offset)
            start, end = offset + 8, offset + 8 + size
            require(size % 4 == 0 and end <= total and kind not in chunks, "invalid GLB chunk")
            chunks[kind] = (start, end)
            offset = end
        require(offset == total and set(chunks) == {b"JSON", b"BIN\x00"}, "unexpected GLB layout")
        js, je = chunks[b"JSON"]
        doc = json.loads(data[js:je])
        bs, be = chunks[b"BIN\x00"]
        require(len(doc["buffers"]) == 1 and "uri" not in doc["buffers"][0], "external GLB buffer")
        declared = doc["buffers"][0]["byteLength"]
        require(0 < declared <= be - bs and be - bs - declared <= 3, "GLB BIN length mismatch")

        def view_bounds(i):
            view = doc["bufferViews"][i]
            offset, length = view.get("byteOffset", 0), view["byteLength"]
            require(view["buffer"] == 0 and 0 <= offset <= offset + length <= declared, "bufferView out of bounds")
            return bs + offset, bs + offset + length

        def sha_range(start, end):
            with memoryview(data)[start:end] as block:
                return hashlib.sha256(block).hexdigest()

        widths = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
        shapes = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

        def accessor(i):
            acc = doc["accessors"][i]
            require("sparse" not in acc, "unexpected sparse GLB accessor")
            start, end = view_bounds(acc["bufferView"])
            byte_offset = acc.get("byteOffset", 0)
            require(byte_offset >= 0, "negative accessor offset")
            start += byte_offset
            item = widths[acc["componentType"]] * shapes[acc["type"]]
            stride = doc["bufferViews"][acc["bufferView"]].get("byteStride", item)
            count = acc["count"]
            require(count > 0 and stride == item and start + count * item <= end,
                    "unexpected noncontiguous or out-of-bounds GLB accessor")
            for key in ("min", "max"):
                if key in acc:
                    require(all(math.isfinite(v) for v in acc[key]), "nonfinite GLB bounds")
            return {"count": count, "type": acc["type"], "componentType": acc["componentType"],
                    "normalized": acc.get("normalized", False), "sha256": sha_range(start, start + count * item)}

        require(len(doc["meshes"]) == 1 and len(doc["meshes"][0]["primitives"]) == 1,
                "unexpected multi-primitive output")
        prim = doc["meshes"][0]["primitives"][0]
        require(prim.get("mode", 4) == 4, "non-triangular output")
        geom = {key: accessor(prim["attributes"][key]) for key in ("POSITION", "NORMAL", "TEXCOORD_0")}
        geom["indices"] = accessor(prim["indices"])
        vertices = geom["POSITION"]["count"]
        index_count = geom["indices"]["count"]
        require(index_count % 3 == 0 and 0 < index_count // 3 <= 1_010_000, "invalid triangle budget")
        require(geom["NORMAL"]["count"] == vertices == geom["TEXCOORD_0"]["count"], "vertex attributes differ")
        require(geom["POSITION"]["type"] == geom["NORMAL"]["type"] == "VEC3"
                and geom["TEXCOORD_0"]["type"] == "VEC2" and geom["indices"]["type"] == "SCALAR",
                "unexpected accessor types")
        require(all(geom[k]["componentType"] == 5126 for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
                and geom["indices"]["componentType"] in (5121, 5123, 5125), "unexpected accessor dtypes")
        material = doc["materials"][prim["material"]]
        pbr = material["pbrMetallicRoughness"]

        def texture(key):
            tex = doc["textures"][pbr[key]["index"]]
            image = doc["images"][tex["source"]]
            require(image["mimeType"] == "image/png" and "uri" not in image, "unexpected external/non-PNG texture")
            start, end = view_bounds(image["bufferView"])
            require(end - start >= 33 and data[start:start+8] == b"\x89PNG\r\n\x1a\n"
                    and data[start+12:start+16] == b"IHDR", "invalid PNG header")
            width, height = struct.unpack_from(">II", data, start + 16)
            require((width, height) == (4096, 4096), f"{key} is not 4K")
            return {"size": [width, height], "encoded_sha256": sha_range(start, end)}

        return {"geometry": geom, "vertices": vertices, "faces": index_count // 3,
                "textures": {k: texture(k) for k in ("baseColorTexture", "metallicRoughnessTexture")},
                "material": {"alphaMode": material.get("alphaMode", "OPAQUE"),
                             "doubleSided": material.get("doubleSided", False),
                             "baseColorFactor": pbr.get("baseColorFactor", [1, 1, 1, 1]),
                             "metallicFactor": pbr.get("metallicFactor", 1),
                             "roughnessFactor": pbr.get("roughnessFactor", 1)}}


def identity(row):
    request = row["request"]
    return request["release"], request["input_sha256"], request["seed"]


def inspect_report(path, args, allow_snapshot_unverified=False):
    report = json.loads(path.read_text(encoding="utf-8"))
    allowed = ("passed", "snapshot_unverified") if allow_snapshot_unverified else ("passed",)
    require(report["status"] in allowed, f"phase not accepted: {path}: {report['status']}")
    if report["status"] == "snapshot_unverified":
        require(len(report.get("rounds", [])) >= 2 and report.get("idempotence") == "passed",
                "incomplete snapshot experiment")
    require(report["results"], "empty benchmark report")
    signatures = []
    for row in report["results"]:
        stats = row["stats"]
        require(all(k in stats for k in REQUIRED_STATS), "incomplete source/quality receipt")
        require(stats["export_settings"] == {"decimation_target": 1000000, "texture_size": 4096},
                "original export quality changed")
        require(row["gpu"] in ("RTX-PRO-6000", "L40S") and row["attention"] == "flash_attn",
                "unexpected GPU or attention implementation")
        require(0 < stats["cuda_peak_allocated_mib"] <= args.gpu_peak_gib * 1024, "GPU peak outside acceptance limit")
        if "allocator" in stats:
            require(stats["allocator"]["peak_reserved_bytes"] <= args.gpu_peak_gib * 2**30,
                    "GPU reserved peak outside acceptance limit")
        if report["config"]["audit"]:
            require(set(row["parity_sha256"]) == {"fine_coords", "fine_latent", "texture_latent"},
                    "missing exact decoder input hashes")
        glb = path.parent / row["job_id"] / "output.glb"
        sig = glb_signature(glb, row)
        require(sig["faces"] == row["smoke"]["faces"] == stats["output_faces"],
                "final mesh face count differs from receipt")
        signatures.append({"request": list(identity(row)), "job_id": row["job_id"],
                           "file": str(glb), "signature": sig})
    save_json(path.parent / "quality.json", signatures)
    return report, signatures


def compare_quality(reference, candidate):
    """Conservative final-GLB equality gate. Never waive a differing final payload."""
    by_input = {}
    for row in reference:
        by_input.setdefault(tuple(row["request"]), []).append(row)
    diffs = []
    for row in candidate:
        matches = by_input.get(tuple(row["request"]), [])
        require(matches, "candidate input absent from reference")
        if not any(r["signature"] == row["signature"] for r in matches):
            ref = matches[0]
            fields = [key for key, value in ref["signature"].items() if row["signature"].get(key) != value]
            diffs.append({"reference": ref["file"], "candidate": row["file"], "different": fields})
    return diffs


def check_aux(report):
    events = report["results"][0]["load_profile"]["events"]
    routes = {stage: [e.get("route") for e in events if e["stage"] == stage]
              for stage in ("dinov3", "moge", "rmbg")}
    # Shared DINO calls may add 'shared'; require one actual direct load.
    if routes["dinov3"].count("gpu") != 1 or routes["moge"] != ["gpu_meta_assign"] or routes["rmbg"] != ["gpu"]:
        raise ReviewRequired(f"auxiliary direct-load route not fully accepted: {routes}")
    require(report["results"][0]["load_profile"]["dino_instances"] == 1,
            "DINO encoder is not shared")
    return routes


def performance(reference, candidate, args):
    # Round one contains exactly the same ordered input/seed set; round two is
    # a restore-only request. Do not mix audited or restore timings into this.
    count = reference["rounds"][0]["summary"]["samples"]
    base, new = reference["results"][:count], candidate["results"][:count]
    require([identity(r) for r in base] == [identity(r) for r in new], "performance input order differs")
    old_wall = median(r["pipeline_wall_s"] for r in base)
    new_wall = median(r["pipeline_wall_s"] for r in new)
    old_load, new_load = reference["rounds"][0]["load_s"], candidate["rounds"][0]["load_s"]
    return {"pipeline_reference_s": old_wall, "pipeline_candidate_s": new_wall,
            "pipeline_ratio": new_wall / old_wall, "load_reference_s": old_load,
            "load_candidate_s": new_load, "load_ratio": new_load / old_load,
            "pipeline_pass": new_wall <= old_wall * (1 + args.pipeline_regression_pct / 100),
            "load_pass": new_load <= old_load * (1 + args.load_regression_pct / 100),
            "reference_memory": reference["summary"].get("observed_memory_max_bytes"),
            "candidate_memory": candidate["summary"].get("observed_memory_max_bytes"),
            "reference_metrics": reference.get("minute_metrics"), "candidate_metrics": candidate.get("minute_metrics")}


def compare_cache_provenance(build, candidate):
    expected = build["rounds"][0]["cache_evidence"]
    actual = candidate["rounds"][0]["cache_evidence"]
    require(expected["payloads"] and expected == actual,
            "read cache provenance differs from verified build")
    for round_info in candidate["rounds"]:
        require(round_info["cache_evidence"] == expected,
                "cache provenance changed across containers")
    return actual


def previous_app_idle(app_name=APP, allow_missing=False):
    rows = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"],
                                              cwd=ROOT, env=clean_env(), text=True, encoding="utf-8"))
    active = [r for r in rows if r.get("description") == app_name and r.get("state") == "deployed"]
    if not active and allow_missing:
        return None
    require(len(active) == 1 and int(active[0]["tasks"]) == 0,
            f"App {app_name} is not uniquely idle; reserve an exclusive maintenance window first")
    return active[0]


def restore_previous(commit, out):
    """Rollback the exact previous source, not the new fast-loader switch."""
    source = out / "rollback-source"
    run_logged(["git", "worktree", "add", "--detach", str(source), commit], out / "rollback-worktree.log")
    try:
        run_logged([sys.executable, "-c",
                    "import modal_app as m; assert m.selected_kernel_seed()==m.KERNEL_CACHE_SEED and m.selected_kernel_seed()"],
                   out / "rollback-cache.log", cwd=source)
        run_logged([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"],
                   out / "rollback-deploy.log", cwd=source)
    except BaseException:
        print("Rollback worktree preserved:", source, flush=True)
        raise
    try:
        run_logged(["git", "worktree", "remove", str(source)], out / "rollback-cleanup.log")
    except RuntimeError as exc:
        return {"status": "deployed", "commit": commit, "cleanup_warning": str(exc)}
    return {"status": "deployed", "commit": commit}


def gpu_acceptance(out, state, args, report_path):
    require(args.allow_rollout, "GPU run requires --allow-rollout")
    production = args.app_name == APP
    previous = None
    if production:
        require(args.rollback_commit and re.fullmatch(r"[0-9a-fA-F]{7,40}", args.rollback_commit),
                "production rollback commit must be a Git SHA")
        previous = git("rev-parse", "--verify", args.rollback_commit + "^{commit}")
        state["previous_commit"] = previous
        state["production_before"] = previous_app_idle()
    else:
        state["trial_before"] = previous_app_idle(args.app_name, allow_missing=True)
    state["app_name"] = args.app_name
    state["rollback"] = {"status": "not_needed" if production else "not_applicable"}
    state["gpu_status"] = "running"
    save_json(report_path, state)

    def phase(name, flags, reference=None, allow_snapshot_unverified=False):
        nonlocal touched
        require(fingerprints() == state["source_sha256"], "source changed during acceptance")
        phase_dir = out / name
        phase_dir.mkdir()
        command = [sys.executable, "scripts/benchmark_loaders.py", "--app-name", args.app_name,
                   "--startup-wait", str(args.startup_wait), "--remote-timeout", str(args.remote_timeout),
                   "--output", str(phase_dir), "--verify-download", *flags]
        if reference is not None:
            command.extend(["--reference", str(reference)])
        state["gpu_phases"][name] = {"status": "running", "command": command}
        save_json(report_path, state)
        touched = True
        try:
            run_logged(command, phase_dir / "execution.log",
                       allowed_exit_codes=(0, 2) if allow_snapshot_unverified else (0,))
            paths = list(phase_dir.glob("*/report.json"))
            require(len(paths) == 1, f"expected one benchmark report in {phase_dir}")
            path = paths[0]
            result, signatures = inspect_report(path, args, allow_snapshot_unverified)
        except BaseException as exc:
            state["gpu_phases"][name].update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save_json(report_path, state)
            raise
        state["gpu_phases"][name] = {"status": result["status"], "report": str(path),
                                      "samples": len(result["results"]),
                                      "snapshot_verified": result.get("snapshot_verified", False)}
        save_json(report_path, state)
        return path, result, signatures

    def reused_reference(name):
        prior = json.loads((Path(args.reference_run).resolve() / "acceptance.json").read_text(encoding="utf-8"))
        require(prior["source_sha256"] == state["source_sha256"], "reference source fingerprint differs")
        info = prior["gpu_phases"][name]
        require(info["status"] == "passed", "reference phase did not pass")
        path = Path(info["report"])
        result, signatures = inspect_report(path, args)
        require(result["config"]["mode"] == "fast" and result["config"]["cpu"] == 4
                and result["config"]["memory_mib"] == 16384, "reference is not fast 4H16G")
        require(result["config"]["audit"] == (name == "01_reference_audit"), "reference audit scope differs")
        require(len(result["results"]) == 4, "reference sample count differs")
        state["gpu_phases"][name] = {**info, "reused": True}
        save_json(report_path, state)
        return path, result, signatures

    audit = ["--rounds", "1", "--same", "3", "--varied", "1", "--audit"]
    normal = ["--same", "3", "--varied", "1"]
    legacy = ["--mode", "fast", "--legacy-request", "--legacy-atlas", "--legacy-aux"]
    candidate = ["--mode", args.candidate_mode] + (["--stream-direct"] if args.stream_direct else [])
    if args.converted_stream:
        candidate += ["--converted-cache", "read"]
    advanced = (["--gpu-students", "--gpu-aux", "--optimized-request", "--device-atlas",
                 "--share-naf", "--stream-overlap", "--gpu-texture-pack"] if args.advanced else [])
    outcome = "failed"
    touched = False
    interrupted = False
    try:
        # Deploy the parameterized class exactly once for all phases.
        touched = True
        run_logged([sys.executable, "-m", "modal", "deploy", "modal_app.py::app"], out / "shared-deploy.log",
                   env={**clean_env(), "SPRINT3D_APP_NAME": args.app_name})
        time.sleep(75)
        ref_a, ra, qa = (reused_reference("01_reference_audit") if args.reference_run
                         else phase("01_reference_audit", legacy + audit))
        built = None
        if args.converted_stream:
            # One explicit writer; wait for verified Volume receipts before any reader pool starts.
            _, built, _ = phase("01b_converted_build",
                                [*legacy, "--converted-cache", "build", "--audit",
                                 "--rounds", "1", "--same", "1", "--varied", "0"], ref_a)
        cand_a, ca, qc = phase("02_candidate_audit", [*candidate, *advanced, *audit], ref_a)
        if built is not None:
            state["converted_cache"] = compare_cache_provenance(built, ca)
        require(ra["results"][0]["native_wheel_hashes"] == ca["results"][0]["native_wheel_hashes"],
                "reference/candidate native wheel manifests differ")
        if args.advanced:
            state["aux_routes"] = check_aux(ca)
        state["quality_differences"] = compare_quality(qa, qc)
        save_json(report_path, state)
        ref_p, rp, qp = (reused_reference("03_reference_perf") if args.reference_run
                         else phase("03_reference_perf", legacy + normal + ["--rounds", "1"]))
        candidate_flags = [*candidate, *advanced, *normal, "--rounds", str(args.snapshot_rounds),
                           "--restore-single", "--check-idempotence", "--idle-seconds", str(args.idle_seconds)]
        if args.advanced and args.candidate_mode == "gpu":
            candidate_flags.append("--prefetch-base")
        control = None
        comparison_key = "converted_stream_ab" if args.converted_stream else "direct_stream_ab"
        if args.stream_direct:
            # Isolate only the flag under test. The converted candidate is
            # compared with uncached Direct Stream, not with CPU loading.
            control_flags = list(candidate_flags)
            if args.converted_stream:
                index = control_flags.index("--converted-cache")
                del control_flags[index:index + 2]
            else:
                control_flags.remove("--stream-direct")
            control_flags[control_flags.index("--rounds") + 1] = "1"
            control_flags.remove("--restore-single")
            control_flags.remove("--check-idempotence")
            _, control, _ = phase("03b_uncached_direct_perf" if args.converted_stream
                                  else "03b_staged_stream_perf", control_flags, ref_p)
        cand_p, cp, qcp = phase("04_candidate_perf", candidate_flags, ref_p,
                              allow_snapshot_unverified=True)
        state["snapshot_verified"] = bool(cp.get("snapshot_verified"))
        state["idempotence"] = cp.get("idempotence")
        if built is not None:
            compare_cache_provenance(built, cp)
        require(rp["results"][0]["native_wheel_hashes"] == cp["results"][0]["native_wheel_hashes"],
                "performance native wheel manifests differ")
        if args.advanced:
            state["aux_routes_perf"] = check_aux(cp)
        state["performance_quality_differences"] = compare_quality(qp, qcp)
        state["performance"] = performance(rp, cp, args)
        if control is not None:
            comparison = performance(control, cp, args)
            old = control["results"][0]["load_profile"]["transfer"]
            new = cp["results"][0]["load_profile"]["transfer"]
            comparison.update(reference_transfer=old, candidate_transfer=new,
                              faster_load=comparison["load_ratio"] < 1)
            if args.converted_stream:
                comparison["fewer_staged_target_bytes"] = new["staged_target_bytes"] < old["staged_target_bytes"]
            state[comparison_key] = comparison
        save_json(report_path, state)
        if not state["snapshot_verified"] or state["idempotence"] != "passed":
            raise ReviewRequired("cross-container restore or idempotence not proved; A/B evidence retained")
        if state["quality_differences"] or state["performance_quality_differences"]:
            raise ReviewRequired("final geometry/encoded PBR payload differs; inspect quality.json and both GLBs")
        if control is not None and (not state[comparison_key]["faster_load"]
                                    or not state[comparison_key]["pipeline_pass"]
                                    or (args.converted_stream and not state[comparison_key]["fewer_staged_target_bytes"])):
            raise ReviewRequired("candidate did not demonstrate a loading speedup and expected transfer improvement")
        if not state["performance"]["pipeline_pass"] or not state["performance"]["load_pass"]:
            raise ReviewRequired("performance regression beyond chosen threshold; repeat only the affected phase")
        outcome = "passed"
    except KeyboardInterrupt:
        interrupted = True
        outcome = "interrupted"
        raise
    except ReviewRequired:
        outcome = "review_required"
        raise
    finally:
        state["gpu_status"] = outcome
        if touched:
            if not production:
                state["rollback"] = {"status": "not_applicable", "trial_app": args.app_name}
            elif outcome == "passed" and args.keep_candidate:
                state["rollback"] = {"status": "not_requested", "live": "shared parameterized App with production default gpu"}
            elif interrupted:
                state["rollback"] = {"status": "manual_required", "reason": "verify remote call stopped before rolling"}
            else:
                try:
                    state["rollback"] = restore_previous(previous, out)
                except Exception as exc:
                    state["rollback"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    save_json(report_path, state)
                    raise RuntimeError("rollback failed; inspect rollback logs and do not assume production restored") from exc
        save_json(report_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "volume", "gpu", "all"), default="preflight")
    parser.add_argument("--app-name", default=APP, help="production or isolated modal-sprint3d-trial-* App")
    parser.add_argument("--allow-rollout", action="store_true", help="explicit permission to deploy the selected GPU App")
    parser.add_argument("--rollback-commit", help="operator-confirmed previous deployed Git SHA")
    parser.add_argument("--keep-candidate", action="store_true", help="keep the shared parameterized App only if every gate passes")
    parser.add_argument("--hard-faults", action="store_true", help="abruptly exit isolated CPU probe containers")
    parser.add_argument("--candidate-mode", choices=("gpu", "gpu_stream"), default="gpu_stream")
    parser.add_argument("--stream-direct", action="store_true", help="test direct mmap-to-final-GPU candidate")
    parser.add_argument("--converted-stream", action="store_true", help="build verified CPU-reference cache, then compare cached and uncached direct stream")
    parser.add_argument("--advanced", action="store_true", help="also audit NAF/stream/texture and exercise prefetch in performance run")
    parser.add_argument("--reference-run", help="reuse the CPU reference phases of an existing acceptance directory with identical source hashes")
    parser.add_argument("--idle-seconds", type=int, default=75)
    parser.add_argument("--startup-wait", type=int, default=900)
    parser.add_argument("--remote-timeout", type=int, default=2100)
    parser.add_argument("--snapshot-rounds", type=int, choices=range(2, 6), default=4)
    parser.add_argument("--gpu-peak-gib", type=float, default=80)
    parser.add_argument("--pipeline-regression-pct", type=float, default=5)
    parser.add_argument("--load-regression-pct", type=float, default=10)
    args = parser.parse_args()
    if args.stream_direct and args.candidate_mode != "gpu_stream":
        parser.error("--stream-direct requires --candidate-mode gpu_stream")
    if args.converted_stream and not args.stream_direct:
        parser.error("--converted-stream requires --stream-direct")
    if args.app_name != APP and not (args.app_name.startswith(APP + "-trial-")
                                    and args.app_name.isascii()
                                    and all(c.isalnum() or c == "-" for c in args.app_name)
                                    and len(args.app_name) <= 64):
        parser.error("isolated App must use modal-sprint3d-trial-<name>")
    if args.stage in ("gpu", "all") and (not args.allow_rollout or
                                        (args.app_name == APP and not args.rollback_commit)):
        parser.error("GPU stages require --allow-rollout; production also requires --rollback-commit")
    if args.app_name != APP and args.rollback_commit:
        parser.error("isolated trials do not accept a production rollback commit")
    if args.idle_seconds <= 60 or not 0 < args.gpu_peak_gib <= 85:
        parser.error("idle must exceed scaledown window; GPU peak limit must be 0..85 GiB")
    if min(args.startup_wait, args.remote_timeout) < 1:
        parser.error("remote deadlines must be positive")
    if min(args.pipeline_regression_pct, args.load_regression_pct) < 0:
        parser.error("regression thresholds must be nonnegative")

    out = ROOT / "outputs" / "acceptance" / ("accept-" + uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    path = out / "acceptance.json"
    state = {"status": "running", "stage": args.stage, "head": git("rev-parse", "HEAD"),
             "source_sha256": fingerprints(), "settings": vars(args),
             "gpu_phases": {}, "gpu_status": "not_requested", "started_at": time.time()}
    save_json(path, state)
    try:
        if args.stage in ("preflight", "all", "gpu"):
            state["preflight"] = preflight(out)
            save_json(path, state)
        if args.stage in ("volume", "all", "gpu"):
            # Run the cheap storage gate before spending any GPU time.
            state["volume"] = volume_probe(out, args.hard_faults)
            save_json(path, state)
        if args.stage in ("gpu", "all"):
            gpu_acceptance(out, state, args, path)
        state["status"] = "passed"
    except ReviewRequired as exc:
        state["status"] = "review_required"
        state["error"] = str(exc)
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["error"] = "operator interrupted"
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        state["finished_at"] = time.time()
        save_json(path, state)
        print("ACCEPTANCE_REPORT", path, "STATUS", state["status"], flush=True)
    return 0 if state["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
