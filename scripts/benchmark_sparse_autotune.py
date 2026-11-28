"""Isolated GPU benchmark: full FlexGEMM tuning vs one legal candidate.

Never deploys or modifies the production App; output GLBs are temporary.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import modal
import modal_app as m

app = modal.App("modal-sprint3d-sparse-benchmark")


@contextmanager
def tune_probe(module, policy):
    if policy not in ("full", "one"):
        raise ValueError("unknown autotune test policy")
    triton_cls = module.TritonPersistentCacheAutotuner
    python_cls = module.PersistentCacheAutoTuner
    original_prune = triton_cls.prune_configs
    original_bench = triton_cls._bench
    original_python = python_cls._benchmark
    original_save = module.save_autotune_cache
    metrics = dict(triton_misses=0, triton_candidates=0, triton_bench_calls=0,
                   triton_bench_s=0.0, python_misses=0, python_candidates=0,
                   python_tune_s=0.0, save_calls=0, save_s=0.0)

    def prune(self, *args, **kwargs):
        configs = list(original_prune(self, *args, **kwargs))
        metrics["triton_misses"] += 1
        metrics["triton_candidates"] += len(configs)
        return configs[:1] if policy == "one" else configs

    def bench(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return original_bench(self, *args, **kwargs)
        finally:
            metrics["triton_bench_calls"] += 1
            metrics["triton_bench_s"] += time.perf_counter() - started

    def python_bench(self, args, kwargs, configs):
        configs = list(configs)
        metrics["python_misses"] += 1
        metrics["python_candidates"] += len(configs)
        started = time.perf_counter()
        try:
            return original_python(self, args, kwargs, configs[:1] if policy == "one" else configs)
        finally:
            metrics["python_tune_s"] += time.perf_counter() - started

    def save(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_save(*args, **kwargs)
        finally:
            metrics["save_calls"] += 1
            metrics["save_s"] += time.perf_counter() - started

    with patch.object(triton_cls, "prune_configs", prune), patch.object(triton_cls, "_bench", bench), \
         patch.object(python_cls, "_benchmark", python_bench), patch.object(module, "save_autotune_cache", save):
        yield metrics


@app.function(image=m.image.add_local_python_source("modal_app"), gpu=m.GPU,
              cpu=m.CPU, memory=16384, timeout=1200, startup_timeout=1200,
              block_network=True, max_containers=2,
              volumes={"/data": m.model_store.with_mount_options(sub_path=m.SUBPATH, read_only=True),
                       "/artifacts": m.artifacts.with_mount_options(read_only=True)})
def benchmark(policy: str, inputs: list):
    import torch
    from PIL import Image
    from io import BytesIO
    from sprint3d.pipeline import configure_process
    from sprint3d.config import Config
    from sprint3d.weights import WeightPaths
    from sprint3d.stages import shape

    instance = uuid.uuid4().hex
    restored = m.restore_kernel_seed()
    configure_process(threads=m.CPU, autotune_cache="/tmp/flexgemm-autotune.json")
    model, _ = m.load_profiled_model(Config(threads=m.CPU, attention_fallback="fa2"),
                                     WeightPaths.from_env(offline=True), m.RuntimeConfig())
    tuner = importlib.import_module("flex_gemm.utils.autotuner")
    samples = sorted(Path(os.environ["SPRINT3D_PIXAL3D_SRC"]).joinpath("assets/images").glob("*.png"))
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        warmup = model.run(samples[0], base / "warmup.glb",
                           object_id=m.sha256_file(samples[0]), seed=0, work_dir=base)
        m.inspect_glb(base / "warmup.glb")
        print("BENCH_READY", policy, instance, warmup["timings"]["e2e_s"], restored, flush=True)
        rows = []
        for repeat in (1, 2):
            for name, data in inputs:
                root = base / f"{repeat}_{name}"
                root.mkdir()
                with Image.open(BytesIO(data)) as source:
                    source.convert("RGB").save(root / "input.png")
                identity = hashlib.sha256(data).hexdigest()
                coords = {}
                select = shape.select_fine_support

                def capture(*args, **kwargs):
                    output = select(*args, **kwargs)
                    coords.update(m.parity_value(output[0]))
                    return output

                started = time.perf_counter()
                with tune_probe(tuner, policy) as metrics:
                    with patch.object(shape, "select_fine_support", capture):
                        result = model.run(root / "input.png", root / "output.glb",
                                           object_id=identity, seed=0, work_dir=root)
                wall = time.perf_counter() - started
                size, digest = m.inspect_glb(root / "output.glb")
                stats = result["stats"]
                row = {"policy": policy, "input": name, "repeat": repeat, "instance_id": instance,
                       "wall_s": wall, "timings": result["timings"], "tuning": metrics,
                       "fine_coords": coords, "glb_size": size, "glb_sha256": digest,
                       "stats": {k: stats.get(k) for k in ("ss_tokens", "hr_tokens", "resolution",
                                 "source_faces", "output_faces", "export_settings")}}
                rows.append(row)
                print("BENCH_RESULT", json.dumps(row), flush=True)
        return {"policy": policy, "instance_id": instance, "kernel_cache": restored, "results": rows}


@app.local_entrypoint()
def main(input_dir: str, output_dir: str = "outputs/sparse-autotune-ab"):
    root = Path(input_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = [(f"t{n:03}", (root / f"t{n:03}.jpg").read_bytes()) for n in (8, 9)]
    calls = {policy: benchmark.spawn(policy, files) for policy in ("full", "one")}
    manifest = {k: v.object_id for k, v in calls.items()}
    (output / "submitted.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("BENCH_SUBMITTED", manifest, flush=True)
    for policy, call in calls.items():
        try:
            result = call.get(timeout=1000)
            (output / f"{policy}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("BENCH_COMPLETE", policy, flush=True)
        except Exception as error:
            (output / f"{policy}.error.txt").write_text(repr(error), encoding="utf-8")
            print("BENCH_ERROR", policy, repr(error), flush=True)

