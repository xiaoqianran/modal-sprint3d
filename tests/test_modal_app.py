"""CPU-only tests for the Modal adapter. No torch or CUDA needed."""
import json
import hashlib
import tarfile
import zlib
import csv
import io
import zipfile
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modal_app as m
import modal_wheels as w


class ModalAdapterTests(unittest.TestCase):
    def test_job_id(self):
        self.assertEqual(m.validate_job_id("demo_123-a"), "demo_123-a")
        for bad in ("", "../a", "a/b", "a\\b", ".", "a" * 81):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.validate_job_id(bad)

    def test_glb_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "output.glb"
            p.write_bytes(struct.pack("<4sII", b"glTF", 2, 16) + b"test")
            m.verify_glb(p)
            self.assertEqual(len(m.sha256_file(p)), 64)
            p.write_bytes(struct.pack("<4sII", b"glTF", 2, 99) + b"test")
            with self.assertRaises(ValueError):
                m.verify_glb(p)
            p.write_bytes(b"glTF")
            with self.assertRaises(ValueError):
                m.verify_glb(p)

    def test_plain_png_fast_path(self):
        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
        sig = b"\x89PNG\r\n\x1a\n"
        header = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        data = chunk(b"IDAT", zlib.compress(b"\0\x01\x02\x03\xff"))
        end = chunk(b"IEND", b"")
        self.assertTrue(m.plain_png(sig + header + data + end))
        self.assertFalse(m.plain_png(sig + header + chunk(b"tEXt", b"a\0b") + data + end))
        self.assertFalse(m.plain_png(sig + header + data + end + b"tail"))
        self.assertFalse(m.plain_png(sig + header + data))
        palette = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 3, 0, 0, 0))
        self.assertFalse(m.plain_png(sig + palette + data + end))

    def test_kernel_seed_verified_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "sprint3d-triton").mkdir()
            (source / "sprint3d-triton" / "kernel.cubin").write_bytes(b"kernel")
            (source / "flexgemm-autotune.json").write_text("{}")
            archive = root / "seed.tar.gz"
            with tarfile.open(archive, "w:gz") as f:
                for name in ("sprint3d-triton", "flexgemm-autotune.json"):
                    f.add(source / name, arcname=name)
            sha = m.sha256_file(archive)
            target = root / "target"
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                m.unpack_kernel_seed(archive, target, "0" * 64, ("sprint3d-triton",))
            m.unpack_kernel_seed(archive, target, sha, ("sprint3d-triton", "flexgemm-autotune.json"))
            self.assertEqual((target / "sprint3d-triton" / "kernel.cubin").read_bytes(), b"kernel")
            self.assertEqual((target / "flexgemm-autotune.json").read_text(), "{}")
            with tarfile.open(archive, "w:gz") as f:
                f.add(source / "flexgemm-autotune.json", arcname="../escape")
            with self.assertRaisesRegex(RuntimeError, "unsafe"):
                m.unpack_kernel_seed(archive, root / "new", m.sha256_file(archive))

    def test_kernel_cache_key(self):
        key = w.kernel_cache_key()
        self.assertEqual(len(key), 64)
        self.assertEqual(key, w.kernel_cache_key())
        with patch.object(w, "TORCH_UPGRADE", ("changed",)):
            self.assertNotEqual(key, w.kernel_cache_key())

    def test_stream_download_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "output.glb.part"
            raw = struct.pack("<4sII", b"glTF", 2, 16) + b"test"
            sha = hashlib.sha256(raw).hexdigest()
            timing = m.download_glb([raw[:7], raw[7:]], p, len(raw), sha)
            self.assertEqual(p.read_bytes(), raw)
            self.assertGreaterEqual(timing["sha256_stream_s"], 0)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                m.download_glb([raw], p, len(raw), "0" * 64)
            self.assertFalse(p.exists())

    def test_delivery_staging_recovery_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / ".staging" / "job123"
            dest = root / "jobs" / "job123"
            dest.parent.mkdir()
            raw = struct.pack("<4sII", b"glTF", 2, 16) + b"test"
            request = {"input_sha256": "input", "seed": 0, "release": m.RELEASE}
            camera = {"camera_angle_x": 1.0, "distance": 2.0, "mesh_scale": 1.0}
            report = {"job_id": "job123", "request": request, "path": "jobs/job123/output.glb",
                      "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "delivery_version": 2,
                      "normalized_input_size": 3, "stats": {"camera": camera, "prepared_size": [1, 1]}}
            with m.artifact_stage(stage):
                (stage / "output.glb").write_bytes(raw)
                (stage / "input.png").write_bytes(b"png")
                m.atomic_json(stage / "camera.json", {"object_id": "job123", "image": "input.png",
                                                      "camera": camera, "prepared_size": [1, 1]})
                m.atomic_json(stage / "result.json", report)
            self.assertFalse(dest.exists())
            self.assertEqual(m.existing_job(stage, request), report)
            m.publish_job(stage, dest, report)
            self.assertFalse(stage.exists())
            self.assertEqual(m.existing_job(dest, request), report)
            with self.assertRaisesRegex(ValueError, "different request"):
                m.existing_job(dest, dict(request, seed=1))
            (dest / "output.glb").write_bytes(raw[:-1] + b"x")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                m.existing_job(dest, request)
            with m.artifact_stage(stage):
                with self.assertRaisesRegex(RuntimeError, "refusing to replace"):
                    m.publish_job(stage, dest, report)
            self.assertEqual((dest / "output.glb").read_bytes(), raw[:-1] + b"x")

    def test_delivery_partial_cleanup_and_legacy_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / ".staging" / "job"
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with m.artifact_stage(stage):
                    (stage / "output.partial.glb").write_bytes(b"partial")
                    raise RuntimeError("injected")
            self.assertFalse(stage.exists())
            dest = root / "jobs" / "job"
            dest.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "incomplete existing job"):
                m.existing_job(dest, {})
            raw = struct.pack("<4sII", b"glTF", 2, 16) + b"test"
            (dest / "output.glb").write_bytes(raw)
            report = {"job_id": "job", "request": {}, "path": "jobs/job/output.glb",
                      "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            m.atomic_json(dest / "result.json", report)
            self.assertEqual(m.existing_job(dest, {}), report)

    def test_delivery_commit_is_shared_and_failure_does_not_ack(self):
        from unittest.mock import Mock
        volume = Mock()
        rows = [{"delivery_timings": {}, "_commit_started": 1.0} for _ in range(4)]
        with patch.object(m, "artifacts", volume):
            volume.commit.side_effect = RuntimeError("injected")
            with self.assertRaisesRegex(RuntimeError, "injected"):
                m.finish_job_commit(rows)
            self.assertTrue(all("_commit_started" in row for row in rows))
            self.assertTrue(all("artifact_commit_s" not in row["delivery_timings"] for row in rows))
            volume.commit.reset_mock(side_effect=True)
            m.finish_job_commit(rows)
            volume.commit.assert_called_once_with()
            self.assertTrue(all("_commit_started" not in row for row in rows))
            self.assertEqual(len({row["delivery_timings"]["artifact_commit_s"] for row in rows}), 1)

    def test_delivery_reuses_verified_local_file(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job"
            job.mkdir()
            raw = struct.pack("<4sII", b"glTF", 2, 16) + b"test"
            target = job / "output.glb"
            target.write_bytes(raw)
            report = {"job_id": "job", "path": "jobs/job/output.glb", "size": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest()}
            volume = Mock()
            with patch.object(m, "artifacts", volume):
                reused = m.download_result(dict(report), str(root), 0)
                self.assertTrue(reused["local_timings"]["local_reused"])
                volume.read_file.assert_not_called()
                target.write_bytes(raw[:-1] + b"x")
                volume.read_file.return_value = iter([raw[:7], raw[7:]])
                fetched = m.download_result(dict(report), str(root), 0)
                self.assertFalse(fetched["local_timings"]["local_reused"])
                self.assertEqual(target.read_bytes(), raw)
                self.assertFalse(list(job.glob("*.part")))

    def test_weight_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = {"sources": [{"local_dir": "a", "files": [{"path": "b", "size": 3}]}]}
            with patch.object(m, "MANIFEST", manifest):
                self.assertFalse(m.weights_ready(root))
                (root / "a").mkdir()
                (root / "a/b").write_bytes(b"123")
                m.atomic_json(root / ".ready.json", {"release": m.RELEASE})
                self.assertTrue(m.weights_ready(root))
                (root / "a/b").write_bytes(b"12")
                self.assertFalse(m.weights_ready(root))
                self.assertEqual(json.loads((root / ".ready.json").read_text())["release"], m.RELEASE)

    def test_blackwell_configuration(self):
        self.assertEqual(m.GPU, "RTX-PRO-6000")
        self.assertEqual(m.GPU_ARCH, "12.0")
        self.assertEqual(m.CLOUD_PYTHON, "3.11")
        self.assertIn("torch2.7cxx11abiTRUE-cp311", m.FA2_WHEEL)
        self.assertIn("#sha256=", m.FA2_WHEEL)
        self.assertEqual(m.NATTEN_WHEEL, "natten==0.21.0+torch270cu128")
        self.assertIn("nvdiffrast-0.4.0%2Bcu128torch2.7-cp311", m.NVDIFFRAST_WHEEL)
        self.assertIn("#sha256=", m.NVDIFFRAST_WHEEL)

    def test_native_wheel_fingerprint(self):
        key = w.native_key()
        self.assertEqual(len(key), 64)
        self.assertEqual(key, w.native_key())
        self.assertTrue(w.release_tag(key).endswith(key[:16]))
        with patch.object(w, "BUILD_RECIPE", "changed"):
            self.assertNotEqual(key, w.native_key())

    def test_native_wheel_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(RuntimeError):
                w.wheel_hashes(root)
            for n in w.NATIVE_NAMES:
                (root / f"{n}-0.0.1-cp311-cp311-linux_x86_64.whl").write_bytes(n.encode())
            self.assertEqual(len(w.wheel_hashes(root)), 2)
            p = next(root.glob("*.whl"))
            previous = w.wheel_hashes(root)
            p.write_bytes(b"changed")
            self.assertNotEqual(previous, w.wheel_hashes(root))
            (root / "unexpected.whl").write_bytes(b"extra")
            with self.assertRaises(RuntimeError):
                w.wheel_hashes(root)

    def test_wheel_license_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "sample.whl"
            rec = "sample-1.dist-info/RECORD"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("sample/native.so", b"binary")
                z.writestr(rec, "sample/native.so,,\\n" + rec + ",,\\n")
            w.bundle_notices(path, b"complete notices")
            with zipfile.ZipFile(path) as z:
                self.assertEqual(z.read("sample/native.so"), b"binary")
                notice = "sample-1.dist-info/licenses/THIRD_PARTY_LICENSES.txt"
                self.assertEqual(z.read(notice), b"complete notices")
                rows = list(csv.reader(io.StringIO(z.read(rec).decode())))
                self.assertEqual(sum(row[0] == notice for row in rows), 1)

    def test_evidence_requires_exact_wheel_and_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "output"
            job = out / "job"
            job.mkdir(parents=True)
            manifest = {"key": "key", "sha256": {"native.whl": "a"}}
            result = {"native_wheel_hashes": {"native.whl": "b"}, "smoke": {"passed": True}}
            (job / "result.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, "requested wheels"):
                w.record_verification(root, manifest, out)
            result["native_wheel_hashes"] = manifest["sha256"]
            result["smoke"]["passed"] = False
            (job / "result.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, "validation missing"):
                w.record_verification(root, manifest, out)

    def test_published_native_key_gate(self):
        urls = ["https://example.invalid/wheel.whl#sha256=test"]
        with patch.object(w, "PUBLISHED_NATIVE", {"key": w.native_key(), "urls": urls}):
            self.assertEqual(w.published_urls(), tuple(urls))
            with patch.object(w, "BUILD_RECIPE", "changed"):
                self.assertEqual(w.published_urls(), ())

    def test_pinned_build(self):
        command = m.source_install("test", "owner/repo", "abc", "subdir")
        self.assertIn("checkout --quiet abc", command)
        self.assertIn("--no-build-isolation /tmp/build-test/subdir", command)
        self.assertEqual(m.REMOTE, "/opt/sprint3d")



class LoaderExperimentTests(unittest.TestCase):
    def test_loader_materialization_routes(self):
        import sys
        from contextlib import nullcontext
        from types import ModuleType, SimpleNamespace
        from unittest.mock import Mock

        class Tensor:
            def __init__(self, dtype, shape=(2, 3), stride=(3, 1)):
                self.dtype, self.shape, self._stride = dtype, shape, stride
                self.copy_ = Mock()
            def stride(self):
                return self._stride

        expected = {"a": Tensor("bf16"), "b": Tensor("fp32", stride=(1, 2))}
        raw = {"a": Tensor("bf16"), "b": Tensor("bf16")}
        torch = ModuleType("torch")
        torch.no_grad = nullcontext
        torch.empty_strided = Mock(side_effect=lambda shape, stride, dtype, device: Tensor(dtype, shape, stride))
        safetensors = ModuleType("safetensors")
        safetensors.torch = ModuleType("safetensors.torch")
        safetensors.torch.load_file = Mock(side_effect=lambda *a, **kw: dict(raw))
        handle = SimpleNamespace(keys=lambda: raw.keys(), get_tensor=raw.__getitem__)
        safetensors.safe_open = Mock(side_effect=lambda *a, **kw: nullcontext(handle))
        with patch.dict(sys.modules, {"torch": torch, "safetensors": safetensors,
                                     "safetensors.torch": safetensors.torch}):
            for mode, device in (("fast", "cpu"), ("gpu", "cuda:0"), ("gpu_stream", "cuda:0")):
                with self.subTest(mode=mode):
                    safetensors.torch.load_file.reset_mock()
                    safetensors.safe_open.reset_mock()
                    state, converted = m.materialize_checkpoint("weights.safetensors", expected, mode)
                    self.assertEqual(converted, 1)
                    if mode == "fast":
                        self.assertIs(state["a"], raw["a"])
                    else:
                        self.assertIsNot(state["a"], raw["a"])
                        state["a"].copy_.assert_called_once_with(raw["a"])
                        self.assertEqual(state["a"].stride(), expected["a"].stride())
                    self.assertEqual(state["b"].dtype, "fp32")
                    self.assertEqual(state["b"].stride(), (1, 2))
                    state["b"].copy_.assert_called_once_with(raw["b"])
                    torch.empty_strided.assert_called_with((2, 3), (1, 2), dtype="fp32", device=device)
                    if mode == "gpu_stream":
                        safetensors.torch.load_file.assert_not_called()
                        safetensors.safe_open.assert_called_once_with("weights.safetensors", framework="pt", device=0)
                    else:
                        safetensors.torch.load_file.assert_called_once_with("weights.safetensors", device=device)
            for mode in ("fast", "gpu", "gpu_stream"):
                with self.assertRaisesRegex(ValueError, "checkpoint keys"):
                    m.materialize_checkpoint("weights.safetensors", {"other": expected["a"]}, mode)
            raw["a"] = Tensor("bf16", shape=(3, 2))
            for mode in ("fast", "gpu", "gpu_stream"):
                with self.assertRaisesRegex(ValueError, "checkpoint shape"):
                    m.materialize_checkpoint("weights.safetensors", expected, mode)

    def test_snapshot_and_parity(self):
        from scripts.benchmark_loaders import snapshot_status, parity_check, summarize
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "b", "capture_id": "x"}), "restored")
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "b", "capture_id": "y"}), "new_capture")
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "a", "capture_id": "x"}), "same_instance")
        row = {"stats": {"source_faces": 100, "cuda_peak_allocated_mib": 123},
               "timings": {"e2e_s": 7}, "parity_sha256": {"fine": "abc"},
               "load_profile": {"events": [{"memory": {"rss_peak_bytes": 20}}]},
               "memory": {"capture": {"after_load": {"rss_peak_bytes": 15}}}}
        parity_check(row, row, True)
        with self.assertRaisesRegex(RuntimeError, "decoder input"):
            parity_check(row, dict(row, parity_sha256={"fine": "def"}), True)
        with self.assertRaisesRegex(RuntimeError, "source parity"):
            parity_check(row, dict(row, stats={"source_faces": 101}), False)
        self.assertEqual(summarize([row])["observed_memory_max_bytes"]["rss_peak_bytes"], 20)

    def test_early_stage_parity(self):
        from scripts.benchmark_loaders import EARLY_STAGE_ORDER, first_stage_difference, parity_check
        stages = {key: {"sha256": key} for key in EARLY_STAGE_ORDER}
        base = {"stats": {"hr_tokens": 33154}, "parity_sha256": {"fine": "a"},
                "parity_stages": stages}
        candidate = dict(base, parity_stages={**stages, "lr_rollout_s": {"sha256": "different"}})
        self.assertIsNone(first_stage_difference(base, base))
        self.assertEqual(first_stage_difference(base, candidate)["stage"], "lr_rollout_s")
        with self.assertRaisesRegex(RuntimeError, "early stage parity differs: lr_rollout_s"):
            parity_check(base, candidate, True)

    def test_production_defaults_and_cache_seed(self):
        self.assertEqual(m.LOAD_MODE, "gpu")
        self.assertEqual((m.RESOURCE_CPU, m.RESOURCE_MEMORY), (4, 16384))
        self.assertFalse(m.LOAD_AUDIT)
        self.assertFalse(m.PROFILE_MEMORY)
        self.assertFalse(m.AUX_GPU)
        self.assertFalse(m.STUDENT_GPU)
        self.assertFalse(m.OPTIMIZE_REQUEST)
        self.assertFalse(m.DEVICE_ATLAS)
        self.assertEqual(m.selected_kernel_seed(), m.KERNEL_CACHE_SEED)


if __name__ == "__main__":
    unittest.main()
