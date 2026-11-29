"""Paired background experiment. Plan by default; explicit submit to isolated deployed app."""
import argparse
import hashlib
import json
from pathlib import Path
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)

def plan(images, batch, seed):
    rows = []
    for i, path in enumerate(images):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        modes = ("auto", "preserve") if i % 2 == 0 else ("preserve", "auto")
        for mode in modes:
            rows.append(dict(input=str(path), input_sha256=digest, seed=seed,
                             mode=mode, job_id=f"{batch}_{path.stem}_{mode}"))
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--app", default="modal-sprint3d-trial-background")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect-only", action="store_true", help="resume collection from saved call IDs; never resubmit GPU tasks")
    args = ap.parse_args()
    if not args.app.startswith("modal-sprint3d-trial-"):
        ap.error("use an isolated trial app")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "plan.json"
    if args.collect_only:
        if args.submit:
            ap.error("choose --submit or --collect-only")
        rows = json.loads((args.output / "submitted.json").read_text(encoding="utf-8"))
        args.app = json.loads(manifest.read_text(encoding="utf-8"))["app"]
    else:
        if manifest.exists():
            ap.error("use a fresh output directory to avoid duplicate submission")
        images = [args.images / f"t{i:03}.jpg" for i in range(8, 17)]
        rows = plan(images, "bg_" + uuid.uuid4().hex[:12], args.seed)
        write(manifest, {"app": args.app, "rows": rows})
        print(f"Planned {len(rows)} jobs", flush=True)
        if not args.submit:
            return
    import modal
    from modal.functions import FunctionCall
    calls = {}
    if not args.collect_only:
        model = modal.Cls.from_name(args.app, "Sprint3DModel")()
        for row in rows:
            data = Path(row["input"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["input_sha256"]:
                raise RuntimeError("input changed")
            call = model.generate.spawn(data, row["job_id"], row["seed"], "huggingface", row["mode"])
            row["call_id"] = call.object_id
            calls[row["job_id"]] = call
            write(args.output / "submitted.json", rows)
            print("SUBMITTED", row["job_id"], call.object_id, flush=True)
    else:
        calls = {row["job_id"]: FunctionCall.from_id(row["call_id"]) for row in rows if "call_id" in row}
    volume = modal.Volume.from_name("sprint3d-artifacts")
    results = []
    deliveries = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(call.get): jid for jid, call in calls.items()}
        for future in as_completed(futures):
            jid = futures[future]
            try:
                result = future.result()
                child_id = result.get("delivery", {}).get("call_id")
                if not child_id:
                    raise RuntimeError("GPU did not return a cloud delivery call ID")
                deliveries.append(([jid], FunctionCall.from_id(child_id)))
                write(args.output / "delivery-calls.json", [
                    {"job_ids": ids, "call_id": call.object_id} for ids, call in deliveries])
                try:
                    full = json.loads(b"".join(volume.read_file(f"jobs/{jid}/result.json")))
                    result["stats"] = full["stats"]
                    result["source_sha256"] = full["source_sha256"]
                    result["runtime_policy"] = full["runtime_policy"]
                except Exception as exc:
                    result["diagnostics_error"] = str(exc)
                results.append(result)
                print("PERSISTED", jid, result["timings"]["e2e_s"], flush=True)
            except Exception as exc:
                results.append({"job_id": jid, "error": str(exc)})
                print("FAILED", jid, str(exc), flush=True)
            write(args.output / "results.json", results)
    receipts = []
    for ids, call in deliveries:
        try:
            call.get()
            for jid in ids:
                receipt = json.loads(b"".join(volume.read_file(f"jobs/{jid}/delivery.receipt.json")))
                if receipt.get("status") != "delivered" or receipt.get("intent", {}).get("job_id") != jid:
                    raise RuntimeError("missing verified delivery receipt")
                receipts.append({"job_id": jid, **receipt})
        except Exception as exc:
            receipts.append({"job_ids": ids, "error": str(exc)})
        write(args.output / "delivery-results.json", receipts)
    print("Completed", len(results), "failed", sum("error" in r for r in results), flush=True)
    if any("error" in r for r in results + receipts):
        raise SystemExit(1)

if __name__ == "__main__":
    main()

