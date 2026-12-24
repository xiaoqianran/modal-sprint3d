"""Landscape geometry A/B: plan by default; explicit submit to a trial App.

No production deployment, deletion or implicit resubmission. All candidates
share the image digest, seed and background mode; geometry policy alone varies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Each row changes one factor relative to full_1m, except the explicit
# high-budget variant. Diagnostics are enabled for every experimental arm.
VARIANTS = {
    "object": ("student", {"mode": "object"}),
    "full_1m": ("student", {"mode": "landscape"}),
    "full_2m": ("student", {"mode": "landscape", "face_budget": 2000000}),
    "reference": ("student", {"mode": "landscape", "mesh_route": "reference"}),
    "clean": ("student", {"mode": "landscape", "mesh_route": "clean"}),
    "fill_holes": ("student", {"mode": "landscape", "sparse_fill": "fill_holes"}),
    "closing": ("student", {"mode": "landscape", "sparse_fill": "closing"}),
    "structure_teacher": ("structure_teacher", {"mode": "landscape"}),
    "shape_teacher": ("shape_teacher", {"mode": "landscape"}),
    "teacher": ("teacher", {"mode": "landscape"}),
}
DEFAULT_VARIANTS = ("object", "full_1m", "reference", "clean", "fill_holes", "closing",
                    "structure_teacher", "shape_teacher", "teacher")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(args):
    batch = "geo_" + uuid.uuid4().hex[:12]
    rows = []
    root = args.images.resolve()
    if len({name.lower() for name in args.samples}) != len(args.samples):
        raise ValueError("duplicate sample names")
    for image in args.samples:
        # Keep generated job IDs portable and below Modal's 80-character limit.
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", image)
                or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", image)):
            raise ValueError(f"invalid JPG sample stem: {image!r}")
        path = (root / (image + ".jpg")).resolve()
        if path.parent != root:
            raise ValueError("sample must be inside the images directory")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for variant in args.variants:
            quality, geometry = VARIANTS[variant]
            rows.append({"input": str(path.resolve()), "input_sha256": digest,
                         "sample": image, "variant": variant, "seed": args.seed,
                         "background_mode": args.background_mode, "model_quality": quality,
                         "geometry": {**geometry, "diagnostics": True},
                         "job_id": f"{batch}_{image}_{variant}"})
    return {"app": args.app, "delivery": args.delivery, "rows": rows}


def collect(row, volume):
    from modal.functions import FunctionCall
    from modal.exception import TimeoutError as ModalTimeoutError

    path = f"jobs/{row['job_id']}/result.json"
    # The committed receipt is authoritative, even after a Modal call result
    # expires or the client is interrupted. Never wait behind a slow sibling.
    try:
        receipt = json.loads(b"".join(volume.read_file(path)))
        result = None
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as read_error:
        if not row.get("call_id"):
            return {**row, "status": "submission_unknown", "error": repr(read_error)}
        try:
            result = FunctionCall.from_id(row["call_id"]).get(timeout=1)
        except (TimeoutError, ModalTimeoutError):
            return {**row, "status": "pending"}
        try:
            receipt = json.loads(b"".join(volume.read_file(path)))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            # A concurrently committed Volume file can briefly be invisible or
            # empty to a remote reader. Never accept an unreadable receipt or
            # relaunch inference; retry in the bounded collection window.
            return {**row, "status": "pending", "error": repr(exc)}
    if (receipt.get("job_id") != row["job_id"]
            or receipt.get("path") != f"jobs/{row['job_id']}/output.glb"
            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("sha256", "")))
            or receipt.get("size", 0) <= 0
            or (result is not None and receipt["sha256"] != result.get("sha256"))):
        raise RuntimeError("remote result receipt mismatch")
    request = receipt["request"]
    if request.get("input_sha256") != row["input_sha256"] or request.get("seed") != row["seed"]:
        raise RuntimeError("input or seed mismatch")
    if request.get("background_mode", "auto") != row["background_mode"]:
        raise RuntimeError("background policy mismatch")
    if request.get("model_quality", "student") != row["model_quality"]:
        raise RuntimeError("model quality mismatch")
    policy = {"mode": "object", "diagnostics": False,
              "face_budget": 1000000, "remesh_band": 1,
              "mesh_route": "auto", "sparse_fill": "none"}
    policy.update(row["geometry"])
    if request.get("geometry") != policy:
        raise RuntimeError("geometry policy mismatch")
    stats = receipt["stats"]
    if "background_mode" in stats and stats["background_mode"] != row["background_mode"]:
        raise RuntimeError("actual runtime background mode mismatch")
    if stats.get("model_quality") != row["model_quality"]:
        raise RuntimeError("actual runtime quality mismatch")
    if "glb" not in stats.get("topology", {}):
        raise RuntimeError("missing actual GLB topology audit")
    return {"job_id": row["job_id"], "sample": row["sample"], "variant": row["variant"],
            "status": "succeeded", "receipt": receipt}


def summarize(results):
    rows = []
    for result in results.values():
        row = {k: result[k] for k in ("job_id", "sample", "variant", "status")}
        if result["status"] == "succeeded":
            receipt = result["receipt"]
            stats = receipt["stats"]
            topo = stats["topology"]
            request = receipt["request"]
            row.update(input_sha256=request["input_sha256"], seed=request["seed"],
                       background_mode=request.get("background_mode", "auto"),
                       actual_background_mode=stats.get("background_mode"),
                       prepared_size=stats.get("prepared_size"), resolution=stats.get("resolution"),
                       hr_raw_tokens=stats.get("hr_raw_tokens"), hr_tokens=stats.get("hr_tokens"),
                       fine_support=stats.get("fine_support"), export_settings=stats.get("export_settings"))
            row.update(pipeline_wall_s=receipt.get("pipeline_wall_s"),
                       remesh_divisor=stats.get("remesh_divisor"),
                       output_faces=stats.get("output_faces"),
                       cuda_peak_allocated_mib=stats.get("cuda_peak_allocated_mib"),
                       model_quality=stats.get("model_quality"), mesh_path=stats.get("mesh_path"),
                       ss_tokens=stats.get("ss_tokens"), sparse_repair=stats.get("structure", {}).get("repair"),
                       decoded=topo.get("decoded"), glb=topo["glb"], topology=topo)
        else:
            row["error"] = result.get("error")
        rows.append(row)
    return sorted(rows, key=lambda r: (r["sample"], r["variant"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, help="directory containing the sample JPG files")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--app", default="modal-sprint3d-trial-landscape")
    ap.add_argument("--background-mode", choices=("auto", "preserve"), default="auto")
    ap.add_argument("--samples", nargs="+", default=["t016", "t014", "t009"],
                    help="JPG stems in --images; defaults: t016 t014 t009")
    ap.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(DEFAULT_VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delivery", choices=("volume", "huggingface"), default="volume")
    ap.add_argument("--poll-seconds", type=int, default=120,
                    help="Bounded collection window; use --collect-only to resume")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--collect-only", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "plan.json"
    submitted_path = args.output / "submitted.json"
    results_path = args.output / "results.json"

    if args.collect_only:
        manifest = read(manifest_path)
        by_id = {r["job_id"]: r for r in read(submitted_path)}
        rows = [by_id.get(r["job_id"], r) for r in manifest["rows"]]
    else:
        if manifest_path.exists():
            if not args.submit or submitted_path.exists():
                ap.error("plan already exists; submit it once or use --collect-only")
            manifest = read(manifest_path)
        else:
            if args.images is None:
                ap.error("--images is required to create a plan")
            if not args.app.startswith("modal-sprint3d-trial-"):
                ap.error("use an isolated trial App")
            if len(set(args.samples)) != len(args.samples) or len(set(args.variants)) != len(args.variants):
                ap.error("duplicate samples or variants")
            try:
                manifest = plan(args)
            except (ValueError, OSError) as exc:
                ap.error(str(exc))
            write(manifest_path, manifest)
            print("PLANNED", len(manifest["rows"]), flush=True)
        if not args.submit:
            return
        rows = []
    if not manifest["app"].startswith("modal-sprint3d-trial-"):
        ap.error("refusing a non-trial App")
    if any("model_quality" not in row for row in manifest["rows"]):
        ap.error("legacy geometry plan: create a fresh output directory")

    import modal
    if args.submit:
        model_class = modal.Cls.from_name(manifest["app"], "Sprint3DModel")
        models = {quality: (model_class() if quality == "student" else model_class(model_quality=quality))
                  for quality in {row["model_quality"] for row in manifest["rows"]}}
        # Persist the submission boundary before any remote call. A crash is
        # recoverable by collecting known calls, never by replaying the batch.
        write(submitted_path, rows)
        for row in manifest["rows"]:
            row = dict(row)
            # A durable intent exists before invoking spawn; a crash in the
            # uncertain boundary can recover by job id, never replay blindly.
            rows.append(row)
            write(submitted_path, rows)
            try:
                data = Path(row["input"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != row["input_sha256"]:
                    raise RuntimeError("input changed after planning")
                call = models[row["model_quality"]].generate.spawn(data, row["job_id"], row["seed"],
                                            manifest["delivery"], row["background_mode"], row["geometry"])
                row["call_id"] = call.object_id
                print("SUBMITTED", row["job_id"], call.object_id, flush=True)
            except Exception as error:
                row["submit_error"] = repr(error)
            write(submitted_path, rows)
    volume = modal.Volume.from_name("sprint3d-artifacts")
    results = read(results_path) if results_path.exists() else {}
    deadline = time.monotonic() + max(0, args.poll_seconds)
    pending = [row for row in rows if results.get(row["job_id"], {}).get("status") != "succeeded"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending:
            futures = {}
            for row in pending:
                futures[pool.submit(collect, row, volume)] = row
            write(results_path, results)
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {**row, "status": "collect_failed", "error": repr(error)}
                old = results.get(row["job_id"], {}).get("status")
                results[row["job_id"]] = result
                write(results_path, results)
                write(args.output / "summary.json", summarize(results))
                if old != result["status"]:
                    print("RESULT", row["job_id"], result["status"], flush=True)
            pending = [row for row in pending if results[row["job_id"]]["status"] == "pending"]
            if not pending or time.monotonic() >= deadline:
                break
            time.sleep(min(2, max(0, deadline - time.monotonic())))

    write(args.output / "summary.json", summarize(results))
    if manifest["delivery"] == "huggingface":
        # Committed GPU jobs now dispatch their own delivery. This collector
        # reads only the explicitly requested durable receipts; never re-spawn.
        from delivery import valid_receipt
        ids = [r["job_id"] for r in results.values() if r["status"] == "succeeded"]
        delivery_rows = {}
        delivery_path = args.output / "delivery-receipts.json"
        end = time.monotonic() + args.poll_seconds
        while True:
            for jid in ids:
                if delivery_rows.get(jid, {}).get("status") == "delivered":
                    continue
                try:
                    receipt = json.loads(b"".join(volume.read_file(f"jobs/{jid}/delivery.receipt.json")))
                    if not valid_receipt(receipt, results[jid]["receipt"]["delivery_intent"]):
                        raise ValueError("invalid delivery receipt")
                    delivery_rows[jid] = receipt
                except (FileNotFoundError, ValueError, UnicodeDecodeError) as error:
                    delivery_rows[jid] = {"status": "pending", "error": repr(error)}
            write(delivery_path, delivery_rows)
            if all(r["status"] == "delivered" for r in delivery_rows.values()) or time.monotonic() >= end:
                break
            time.sleep(min(2, max(0, end - time.monotonic())))
        if any(r["status"] != "delivered" for r in delivery_rows.values()):
            raise RuntimeError("delivery not yet verified; resume collection or explicitly retry by job ID")
    failures = len(manifest["rows"]) - sum(r["status"] == "succeeded" for r in results.values())
    if failures:
        raise RuntimeError(f"{failures} geometry requests not verified; inspect summary.json")


if __name__ == "__main__":
    main()
