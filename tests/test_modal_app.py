"""CPU-only tests for the Modal adapter. No torch or CUDA needed."""
import json
import hashlib
import gzip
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

    def test_restore_selected_cache_without_rewinding_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "seed.tar.gz"
            with tarfile.open(archive, "w:gz") as writer:
                for name in ("sprint3d-triton/first", "sprint3d-cuda/skip", "sprint3d-triton/last"):
                    payload = (name.encode() + b" ") * 4096
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    writer.addfile(info, io.BytesIO(payload))
            seek = gzip.GzipFile.seek
            def forward_only(stream, offset, whence=0):
                if whence == 0:
                    self.assertGreaterEqual(offset, stream.tell(), "cache restore rewound gzip")
                return seek(stream, offset, whence)
            dest = root / "out"
            with patch.object(gzip.GzipFile, "seek", forward_only):
                m.unpack_kernel_seed(archive, dest, m.sha256_file(archive), ("sprint3d-triton",))
            self.assertFalse((dest / "sprint3d-cuda").exists())
            for name in ("sprint3d-triton/first", "sprint3d-triton/last"):
                self.assertEqual((dest / name).read_bytes(), (name.encode() + b" ") * 4096)

    def test_late_invalid_skipped_member_leaves_no_installed_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "seed.tar.gz"
            with tarfile.open(archive, "w:gz") as writer:
                writer.addfile(tarfile.TarInfo("sprint3d-triton/first"))
                writer.addfile(tarfile.TarInfo("sprint3d-cuda/../../escape"))
            dest = root / "out"
            with self.assertRaisesRegex(RuntimeError, "unsafe"):
                m.unpack_kernel_seed(archive, dest, m.sha256_file(archive), ("sprint3d-triton",))
            self.assertEqual(list(dest.iterdir()), [])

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

    def test_gpu_configuration(self):
        self.assertIn((m.GPU, m.GPU_ARCH), (("RTX-PRO-6000", "12.0"), ("L40S", "8.9")))
        self.assertEqual(m.GPU_CAPABILITY, tuple(map(int, m.GPU_ARCH.split("."))))
        self.assertEqual(m.CLOUD_PYTHON, "3.11")
        self.assertIn("torch2.7cxx11abiTRUE-cp311", m.FA2_WHEEL)
        self.assertIn("#sha256=", m.FA2_WHEEL)
        self.assertIn("natten-0.21.0%2Btorch270cu128-cp311", m.NATTEN_WHEEL)
        self.assertIn("#sha256=", m.NATTEN_WHEEL)
        self.assertIn("nvdiffrast-0.4.0%2Bcu128torch2.7-cp311", m.NVDIFFRAST_WHEEL)
        self.assertIn("#sha256=", m.NVDIFFRAST_WHEEL)

    def test_delivery_image_receives_selected_gpu_profile(self):
        self.assertEqual(m.GPU_PROFILE_ENV["SPRINT3D_GPU_PROFILE"], m.GPU_PROFILE)
        self.assertEqual(json.loads(m.GPU_PROFILE_ENV["SPRINT3D_GPU_CONFIG"]), m.GPU_CONFIG)

    def test_native_wheel_fingerprint(self):
        key = w.native_key()
        self.assertEqual(len(key), 64)
        self.assertEqual(key, w.native_key())
        self.assertTrue(w.release_tag(key).endswith(key[:16]))
        with patch.object(w, "BUILD_RECIPE", "changed"):
            self.assertNotEqual(key, w.native_key())

    def test_native_wheel_file_hash_streams_and_matches_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "large.bin"
            data = b"wheel-data" * 300000
            path.write_bytes(data)
            self.assertEqual(w.file_sha256(path), hashlib.sha256(data).hexdigest())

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

    def test_exact_wheel_evidence_success_and_corrupt_glb(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job = root / "output" / "job"
            job.mkdir(parents=True)
            manifest = {"key": "key", "sha256": {"native.whl": "a"}}
            data = b"verified glb" * 100000
            (job / "output.glb").write_bytes(data)
            result = {"job_id": "job", "native_wheel_hashes": manifest["sha256"],
                      "smoke": {"passed": True}, "sha256": hashlib.sha256(data).hexdigest(),
                      "timings": {}, "stats": {}, "load_s": 1.0}
            (job / "result.json").write_text(json.dumps(result))
            evidence = w.record_verification(root, manifest, root / "output")
            self.assertEqual(evidence["results"][0]["glb_sha256"], result["sha256"])
            self.assertEqual(json.loads((root / "verification.json").read_text()), evidence)
            (job / "output.glb").write_bytes(data[:-1] + b"x")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                w.record_verification(root, manifest, root / "output")

    def test_published_native_key_gate(self):
        urls = ["https://example.invalid/wheel.whl#sha256=test"]
        with patch.object(w, "PUBLISHED_NATIVE", {"key": w.native_key(), "urls": urls}):
            self.assertEqual(w.published_urls(), tuple(urls))
            with patch.object(w, "BUILD_RECIPE", "changed"):
                self.assertEqual(w.published_urls(), ())

    def test_profile_native_keys_and_locks_are_isolated(self):
        # Recompute both keys from the same pinned native tree; the original
        # immutable SM120 release must remain usable after adding SM89.
        with patch.object(w, "GPU_ARCH", "12.0"):
            pro_key = w.native_key()
            self.assertEqual(pro_key, w.PUBLISHED_NATIVE_PRO6000["key"])
            self.assertIn("-sm120-", w.release_tag(pro_key))
        with patch.object(w, "GPU_ARCH", "8.9"):
            ada_key = w.native_key()
            self.assertNotEqual(ada_key, pro_key)
            self.assertIn("-sm89-", w.release_tag(ada_key))
            with patch.object(w, "PUBLISHED_NATIVE", w.PUBLISHED_NATIVE_PRO6000):
                self.assertEqual(w.published_urls(), ())

    def test_local_wheel_cache_rejects_cross_architecture_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text(json.dumps({
                "key": w.native_key(), "gpu_arch": "12.0" if w.GPU_ARCH == "8.9" else "8.9",
            }))
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                w.read_manifest(root, w.native_key())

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
                self.to = Mock(return_value=self)
            def stride(self):
                return self._stride
            def is_contiguous(self):
                return self._stride == (3, 1)
            def numel(self):
                return self.shape[0] * self.shape[1]
            def element_size(self):
                return 2 if self.dtype == "bf16" else 4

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
            # Exact-layout tensor transfers directly from CPU mapping into
            # independent GPU storage. Mismatched dtype/stride stages on GPU.
            safetensors.safe_open.reset_mock()
            safetensors.torch.load_file.reset_mock()
            raw["a"].to.reset_mock()
            raw["b"].to.reset_mock()
            transfer = {}
            state, converted = m.materialize_checkpoint("weights.safetensors", expected, "gpu_stream",
                                                        stream_direct=True, transfer=transfer)
            self.assertEqual(converted, 1)
            safetensors.safe_open.assert_called_once_with("weights.safetensors", framework="pt", device="cpu")
            safetensors.torch.load_file.assert_not_called()
            raw["a"].to.assert_not_called()
            raw["b"].to.assert_called_once_with(device="cuda:0")
            self.assertIsNot(state["a"], raw["a"])
            state["a"].copy_.assert_called_once_with(raw["a"])
            state["b"].copy_.assert_called_once_with(raw["b"])
            self.assertEqual(transfer, {**dict.fromkeys(m.TRANSFER_KEYS, 0),
                                        "direct_tensors": 1, "direct_bytes": 12, "direct_target_bytes": 12,
                                        "staged_tensors": 1, "staged_bytes": 12, "staged_target_bytes": 24,
                                        "dtype_tensors": 1, "dtype_bytes": 12})
            with self.assertRaisesRegex(ValueError, "direct streaming"):
                m.materialize_checkpoint("weights.safetensors", expected, "gpu", stream_direct=True)
            with self.assertRaisesRegex(ValueError, "converted checkpoint dtype"):
                m.materialize_checkpoint("weights.safetensors", expected, "gpu_stream",
                                         stream_direct=True, strict_dtype=True)
            # A preconverted checkpoint removes the dtype mismatch. A
            # non-contiguous target still needs the proven layout conversion.
            raw["b"] = Tensor("fp32")
            state, converted = m.materialize_checkpoint("converted.safetensors", expected, "gpu_stream",
                                                        strict_dtype=True, stream_direct=True, transfer=transfer)
            self.assertEqual(converted, 1)
            self.assertEqual(transfer["dtype_tensors"], 0)
            self.assertEqual(transfer["layout_tensors"], 1)
            expected["b"] = Tensor("fp32")
            raw["b"].to.reset_mock()
            state, converted = m.materialize_checkpoint("converted.safetensors", expected, "gpu_stream",
                                                        strict_dtype=True, stream_direct=True, transfer=transfer)
            self.assertEqual(converted, 0)
            self.assertEqual(transfer["direct_tensors"], 2)
            self.assertEqual(transfer["direct_target_bytes"], 36)
            self.assertEqual(transfer["staged_target_bytes"], 0)
            raw["b"].to.assert_not_called()
            self.assertIsNot(state["b"], raw["b"])
            for mode in ("fast", "gpu", "gpu_stream"):
                with self.assertRaisesRegex(ValueError, "checkpoint keys"):
                    m.materialize_checkpoint("weights.safetensors", {"other": expected["a"]}, mode)
            raw["a"] = Tensor("bf16", shape=(3, 2))
            for mode in ("fast", "gpu", "gpu_stream"):
                with self.assertRaisesRegex(ValueError, "checkpoint shape"):
                    m.materialize_checkpoint("weights.safetensors", expected, mode)

    def test_converted_identity_binds_target_layout(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        source = next(row for row in m.MANIFEST["sources"] if row["name"] == "pixal3d")
        names = {row["path"] for row in source["files"]}
        name = next(name for name in names if name.endswith(".safetensors")
                    and name.removesuffix(".safetensors") + ".json" in names)
        weight = Path("/data") / source["local_dir"] / name
        tensor = Mock(shape=(2, 3), dtype="bf16")
        tensor.stride.return_value = (3, 1)
        tensor.numel.return_value = 6
        tensor.element_size.return_value = 2
        with patch.dict(sys.modules, {"torch": SimpleNamespace(__version__="test") }):
            root, identity = m.converted_checkpoint_identity(weight, {"a": tensor})
            self.assertEqual(identity["schema"], 2)
            self.assertEqual(identity["target_bytes"], 12)
            self.assertEqual(identity["tensor_count"], 1)
            self.assertEqual((root, identity), m.converted_checkpoint_identity(weight, {"a": tensor}))
            tensor.stride.return_value = (1, 2)
            self.assertNotEqual(root, m.converted_checkpoint_identity(weight, {"a": tensor})[0])

    def test_converted_identity_resolved_modal_mount(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        source = next(row for row in m.MANIFEST["sources"] if row["name"] == "pixal3d")
        names = {row["path"] for row in source["files"]}
        name = next(n for n in names if n.endswith(".safetensors") and Path(n).with_suffix(".json").as_posix() in names)
        logical = Path("/data") / source["local_dir"]
        physical = Path("/__modal/volumes/vo-test") / source["local_dir"]
        tensor = Mock(shape=(2, 3), dtype="bf16")
        tensor.stride.return_value = (3, 1)
        tensor.numel.return_value = 6
        tensor.element_size.return_value = 2
        def resolve(path, *args, **kwargs):
            return physical / path.relative_to(logical) if path.is_relative_to(logical) else path
        with patch.dict(sys.modules, {"torch": SimpleNamespace(__version__="test")}), patch.object(type(logical), "resolve", resolve):
            self.assertEqual(m.converted_checkpoint_identity(logical / name, {"a": tensor}),
                             m.converted_checkpoint_identity(physical / name, {"a": tensor}))
            with self.assertRaises(ValueError):
                m.converted_checkpoint_identity(physical.parent / "untrusted" / name, {"a": tensor})

    def test_converted_receipt_and_atomic_publication(self):
        from unittest.mock import Mock
        identity = {"source_size": 256 * 2**20, "target_bytes": 3}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            temporary = root / "pending.tmp"
            temporary.write_bytes(b"abcdef")
            pair = (root, identity)
            self.assertTrue(m.converted_cache_eligible(identity))
            self.assertFalse(m.converted_cache_eligible({"source_size": 1024, "target_bytes": 3}))
            self.assertFalse(m.converted_payload_size_valid(True, identity))
            self.assertFalse(m.converted_payload_size_valid(3, identity))
            self.assertIsNone(m.find_converted_checkpoint(None, None, identity_pair=pair))
            stages = []

            def commit():
                stages.append((root / "receipt.json").is_file())

            with patch.object(m, "artifacts", Mock(commit=Mock(side_effect=commit))):
                payload = m.publish_converted_checkpoint(root, identity, temporary)
            self.assertEqual(stages, [False, True])
            self.assertFalse(temporary.exists())
            self.assertEqual(payload.stem, hashlib.sha256(b"abcdef").hexdigest())
            self.assertEqual(m.find_converted_checkpoint(None, None, identity_pair=pair), payload)
            receipt_path = root / "receipt.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            m.atomic_json(receipt_path, {**receipt, "sha256": "../bad"})
            self.assertIsNone(m.find_converted_checkpoint(None, None, identity_pair=pair))
            m.atomic_json(receipt_path, {**receipt, "identity": {"source_size": 1}})
            self.assertIsNone(m.find_converted_checkpoint(None, None, identity_pair=pair))
            m.atomic_json(receipt_path, receipt)
            payload.write_bytes(b"bad")
            self.assertIsNone(m.find_converted_checkpoint(None, None, identity_pair=pair))
            payload.write_bytes(b"ABCDEF")
            # Immutable Volume receipts are trusted on ordinary cold starts;
            # explicit audits still detect same-size corruption.
            self.assertEqual(m.find_converted_checkpoint(None, None, identity_pair=pair), payload)
            self.assertIsNone(m.find_converted_checkpoint(None, None, verify_payload=True, identity_pair=pair))

    def test_converted_cache_integrity_mode_and_hash_cost(self):
        from unittest.mock import Mock
        identity = {"source_size": 256 * 2**20, "target_bytes": 3}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            temporary = root / "pending.tmp"
            temporary.write_bytes(b"abcdef")
            with patch.object(m, "artifacts", Mock()):
                payload = m.publish_converted_checkpoint(root, identity, temporary)
            with patch.object(m, "sha256_file", wraps=m.sha256_file) as digest:
                self.assertEqual(m.find_converted_checkpoint(None, None, identity_pair=(root, identity)), payload)
                digest.assert_not_called()
                self.assertEqual(m.find_converted_checkpoint(None, None, verify_payload=True,
                                                             identity_pair=(root, identity)), payload)
                digest.assert_called_once_with(payload)

    def test_converted_failed_payload_commit_has_no_receipt(self):
        from unittest.mock import Mock
        identity = {"source_size": 256 * 2**20, "target_bytes": 3}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            temporary = root / "pending.tmp"
            temporary.write_bytes(b"abcdef")
            with patch.object(m, "artifacts", Mock(commit=Mock(side_effect=OSError("commit failed")))):
                with self.assertRaisesRegex(OSError, "commit failed"):
                    m.publish_converted_checkpoint(root, identity, temporary)
            self.assertFalse((root / "receipt.json").exists())
            self.assertIsNone(m.find_converted_checkpoint(None, None, identity_pair=(root, identity)))

    def test_converted_builder_rejects_bad_readback(self):
        import sys
        from contextlib import nullcontext
        from types import SimpleNamespace, ModuleType
        from unittest.mock import Mock
        identity = {"source_size": 256 * 2**20, "target_bytes": 3,
                    "source_sha256": "original", "config_sha256": "config", "source": "test"}

        def tensor():
            t = Mock(shape=(3,), dtype="bf16", device=SimpleNamespace(type="cpu"))
            t.stride.return_value = (1,)
            t.detach.return_value = t
            t.contiguous.return_value = t
            t.reshape.return_value = t
            t.view.return_value = t
            return t

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "cache"
            source = Path(d) / "original.safetensors"
            value, actual = tensor(), tensor()
            fake_torch = SimpleNamespace(no_grad=nullcontext, uint8="u8", equal=Mock(return_value=False))
            fake_safe = ModuleType("safetensors")
            fake_safe.torch = ModuleType("safetensors.torch")
            fake_safe.safe_open = Mock(return_value=nullcontext(
                SimpleNamespace(keys=lambda: ["a"], get_tensor=lambda key: actual)))
            fake_safe.torch.save_file = Mock(side_effect=lambda state, path: Path(path).write_bytes(b"abcdef"))
            with patch.dict(sys.modules, {"torch": fake_torch, "safetensors": fake_safe,
                                         "safetensors.torch": fake_safe.torch}), patch.object(
                    m, "sha256_file", side_effect=lambda path: "config" if path.suffix == ".json" else "original"
                    ), patch.object(m, "publish_converted_checkpoint") as publish:
                with self.assertRaisesRegex(RuntimeError, "bytes differ"):
                    m.prepare_converted_checkpoint(source, {"a": value}, {"a": value},
                                                   identity_pair=(root, identity))
                publish.assert_not_called()
                self.assertEqual(list(root.iterdir()), [])

    def test_trial_app_idle_guard(self):
        from scripts.acceptance import previous_app_idle
        rows = [{"description": "modal-sprint3d", "state": "deployed", "tasks": "3"},
                {"description": "modal-sprint3d-trial-single-app", "state": "deployed", "tasks": "0"}]
        with patch("scripts.acceptance.subprocess.check_output", return_value=json.dumps(rows)):
            self.assertEqual(previous_app_idle("modal-sprint3d-trial-single-app", True), rows[1])
            self.assertIsNone(previous_app_idle("modal-sprint3d-trial-other", True))
            with self.assertRaisesRegex(RuntimeError, "not uniquely idle"):
                previous_app_idle()

    def test_converted_read_fallback_and_oom(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        class OOM(RuntimeError):
            pass
        class SafetensorError(Exception):
            pass
        identity = {"source_size": 256 * 2**20, "target_bytes": 3, "tensor_count": 1}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / ("a" * 64)
            root.mkdir()
            source = Path(d) / "original.safetensors"
            payload = root / ("b" * 64 + ".safetensors")
            payload.write_bytes(b"abcdef")
            modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OOM)),
                       "safetensors": SimpleNamespace(SafetensorError=SafetensorError)}
            with patch.dict(sys.modules, modules), patch.object(m, "converted_checkpoint_identity",
                    return_value=(root, identity)), patch.object(m, "find_converted_checkpoint",
                    return_value=payload), patch.object(m, "materialize_checkpoint",
                    side_effect=[({"cached": 1}, 0), ValueError("bad dtype"), ({"raw": 2}, 1),
                                 OOM("oom"), RuntimeError("CUDA illegal memory access")]) as loader:
                state, _, status, info, _ = m.materialize_with_cache(
                    source, {}, "gpu_stream", audit=True, converted_cache="read", stream_direct=True)
                self.assertEqual((state, status, info["payload_sha256"]), ({"cached": 1}, "hit", "b" * 64))
                self.assertTrue(loader.call_args.kwargs["strict_dtype"])
                state, _, status, info, _ = m.materialize_with_cache(
                    source, {}, "gpu_stream", converted_cache="read", stream_direct=True)
                self.assertEqual((state, status, info["payload_sha256"]), ({"raw": 2}, "fallback", None))
                self.assertEqual(loader.call_args.args[0], source)
                with self.assertRaises(OOM):
                    m.materialize_with_cache(source, {}, "gpu_stream", converted_cache="read", stream_direct=True)
                self.assertEqual(loader.call_count, 4)
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    m.materialize_with_cache(source, {}, "gpu_stream", converted_cache="read", stream_direct=True)
                self.assertEqual(loader.call_count, 5)

    def test_converted_all_eligible_coverage_and_cross_container_provenance(self):
        from copy import deepcopy
        from scripts.benchmark_loaders import converted_cache_evidence
        from scripts.acceptance import compare_cache_provenance

        build = []
        for i in range(7):
            eligible = i < 4
            build.append({"label": str(i), "converted_cache": "prepared" if eligible else "not_worth_storing",
                          "cache": {"key": f"{i:064x}", "eligible": eligible, "source_bytes": 200,
                                    "target_bytes": 90, "payload_bytes": 100 if eligible else 0,
                                    "payload_sha256": "b" * 64 if eligible else None,
                                    "integrity_mode": "full_sha256" if eligible else "immutable_receipt"}})
        reader = deepcopy(build)
        for row in reader:
            if row["cache"]["eligible"]:
                row["converted_cache"] = "hit"
                row["cache"]["integrity_mode"] = "immutable_receipt"
        expected = converted_cache_evidence(build, "build", audit=True)
        actual = converted_cache_evidence(reader, "read", audit=False)
        audited = deepcopy(reader)
        for row in audited:
            if row["cache"]["eligible"]:
                row["cache"]["integrity_mode"] = "full_sha256"
        self.assertEqual(converted_cache_evidence(audited, "read", audit=True), actual)
        self.assertEqual(expected, actual)
        self.assertEqual((actual["eligible"], actual["covered"], actual["saved_bytes"]), (4, 4, 400))
        bad = deepcopy(reader)
        bad[1]["converted_cache"] = "miss"
        with self.assertRaisesRegex(RuntimeError, "did not read"):
            converted_cache_evidence(bad, "read")
        build_report = {"rounds": [{"cache_evidence": expected}]}
        read_report = {"rounds": [{"cache_evidence": actual}, {"cache_evidence": actual}]}
        self.assertEqual(compare_cache_provenance(build_report, read_report), actual)
        changed = deepcopy(actual)
        next(iter(changed["payloads"].values()))["sha256"] = "c" * 64
        read_report["rounds"][1]["cache_evidence"] = changed
        with self.assertRaisesRegex(RuntimeError, "changed across containers"):
            compare_cache_provenance(build_report, read_report)

    def test_stale_converted_build_snapshot_receipts(self):
        from unittest.mock import Mock
        identity = {"source_size": 256 * 2**20, "target_bytes": 3}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            cache_root = Path(d)
            root = cache_root / key
            root.mkdir()
            temporary = root / "pending.tmp"
            temporary.write_bytes(b"abcdef")
            with patch.object(m, "artifacts", Mock()):
                payload = m.publish_converted_checkpoint(root, identity, temporary)
            events = [{"stage": "base", "label": "flow", "converted_cache": "prepared",
                       "cache": {"key": key, "eligible": True, "payload_sha256": payload.stem,
                                 "payload_bytes": payload.stat().st_size}}]
            events += [{"stage": "base", "label": str(i), "converted_cache": "not_worth_storing",
                        "cache": {"eligible": False}} for i in range(6)]
            m.verify_published_cache_receipts(events, cache_root)
            receipt_path = root / "receipt.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            m.atomic_json(receipt_path, {**receipt, "sha256": "a" * 64})
            with self.assertRaisesRegex(RuntimeError, "stale receipt"):
                m.verify_published_cache_receipts(events, cache_root)
            receipt_path.unlink()
            with self.assertRaisesRegex(RuntimeError, "missing or invalid receipt"):
                m.verify_published_cache_receipts(events, cache_root)

    def test_bounded_remote_success_timeout_and_cancel(self):
        from unittest.mock import Mock
        from modal.exception import TimeoutError as ModalTimeoutError
        from scripts.benchmark_loaders import bounded_remote
        method, call, submitted = Mock(), Mock(), Mock()
        call.object_id = "fc-test"
        method.spawn.return_value = call
        call.get.return_value = {"ok": True}
        self.assertEqual(bounded_remote(method, (1, "x"), 17, submitted), {"ok": True})
        method.spawn.assert_called_once_with(1, "x")
        submitted.assert_called_once_with("fc-test")
        call.get.assert_called_once_with(timeout=17)
        call.cancel.assert_not_called()
        call.get.side_effect = ModalTimeoutError("no result")
        with self.assertRaisesRegex(TimeoutError, "fc-test exceeded 17s"):
            bounded_remote(method, (), 17, submitted)
        call.cancel.assert_called_once_with()
        call.cancel.side_effect = RuntimeError("network failure")
        with self.assertRaisesRegex(TimeoutError, "cancel failed for fc-test"):
            bounded_remote(method, (), 17, submitted)

    def test_bounded_remote_cancels_on_receipt_write_failure(self):
        from unittest.mock import Mock
        from scripts.benchmark_loaders import bounded_remote
        method, call = Mock(), Mock()
        method.spawn.return_value = call
        with self.assertRaises(OSError):
            bounded_remote(method, (), 17, Mock(side_effect=OSError("disk full")))
        call.cancel.assert_called_once_with()
        call.get.assert_not_called()

    def test_bounded_remote_interrupt_and_remote_failure(self):
        from unittest.mock import Mock
        from scripts.benchmark_loaders import bounded_remote
        method, call = Mock(), Mock()
        method.spawn.return_value = call
        call.get.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            bounded_remote(method, (), 17, Mock())
        call.cancel.assert_called_once_with()
        call.cancel.reset_mock()
        call.get.side_effect = ValueError("different request")
        with self.assertRaisesRegex(ValueError, "different request"):
            bounded_remote(method, (), 17, Mock())
        call.cancel.assert_not_called()

    def test_runtime_receipt_rejects_stale_source(self):
        from scripts.benchmark_loaders import validate_runtime_receipt
        config = {"mode": "gpu_stream"}
        policy = {"stream_direct": True}
        sha = m.runtime_source_sha256()
        self.assertRegex(sha, r"^[a-f0-9]{64}$")
        receipt = {"source_sha256": sha, "experiment": config,
                   "runtime_policy": policy, "load_profile_mode": "gpu_stream"}
        validate_runtime_receipt(receipt, config, policy, sha, handshake=True)
        with self.assertRaisesRegex(RuntimeError, "source fingerprint mismatch"):
            validate_runtime_receipt(dict(receipt, source_sha256="old"), config, policy, sha)
        with self.assertRaisesRegex(RuntimeError, "runtime receipt mismatch"):
            validate_runtime_receipt(dict(receipt, runtime_policy={}), config, policy, sha)
        with self.assertRaisesRegex(RuntimeError, "loader mode mismatch"):
            validate_runtime_receipt(dict(receipt, load_profile_mode="fast"), config, policy, sha, handshake=True)

    def test_standalone_parity_receipt_requires_full_evidence(self):
        from scripts.benchmark_loaders import (validate_parity_receipt, PARITY_FIELDS,
                                               DECODER_HASH_KEYS, EARLY_STAGE_ORDER)
        row = {"stats": dict.fromkeys(PARITY_FIELDS, 1),
               "parity_sha256": dict.fromkeys(DECODER_HASH_KEYS, "a" * 64),
               "parity_stages": {key: {"sha256": "b" * 64} for key in EARLY_STAGE_ORDER}}
        validate_parity_receipt(row, True)
        with self.assertRaisesRegex(RuntimeError, "source parity evidence missing"):
            validate_parity_receipt(dict(row, stats={}), False)
        with self.assertRaisesRegex(RuntimeError, "incomplete decoder input hashes"):
            validate_parity_receipt(dict(row, parity_sha256={"fine_coords": "a" * 64}), True)
        with self.assertRaisesRegex(RuntimeError, "incomplete early-stage trace"):
            validate_parity_receipt(dict(row, parity_stages={}), True)

    def test_benchmark_runtime_policy_matches_model_runtime(self):
        from types import SimpleNamespace
        from scripts.benchmark_loaders import runtime_policy
        args = SimpleNamespace(
            optimized_request=False, no_retain_allocator=False, converted_cache="off",
            gpu_aux=False, gpu_students=False, prefetch_base=False, share_naf=False,
            device_atlas=False, stream_overlap=False, gpu_texture_pack=False,
            stream_direct=False, audit=False,
        )
        policy = runtime_policy(args)
        config = {"mode": "gpu", "audit": False, "memory_profile": True,
                  "cpu": 4, "memory_mib": 16384}
        self.assertEqual(m.RuntimeConfig(**config, **policy).policy(), policy)

    def test_snapshot_only_benchmark_can_skip_kernel_seed(self):
        from scripts.benchmark_loaders import validate_kernel_cache_status
        validate_kernel_cache_status("disabled", False)
        validate_kernel_cache_status("restored", True)
        with self.assertRaisesRegex(RuntimeError, "expected 'restored'"):
            validate_kernel_cache_status("disabled", True)
        with self.assertRaisesRegex(RuntimeError, "expected 'disabled'"):
            validate_kernel_cache_status("fallback", False)

    def test_snapshot_initial_capture_then_restores(self):
        from scripts.benchmark_loaders import snapshot_verified
        self.assertTrue(snapshot_verified(["new_capture", "restored"]))
        self.assertTrue(snapshot_verified(["new_capture", "restored", "restored"]))
        self.assertTrue(snapshot_verified(["restored", "restored"]))
        self.assertFalse(snapshot_verified([]))
        self.assertFalse(snapshot_verified(["new_capture"]))
        self.assertFalse(snapshot_verified(["new_capture", "new_capture"]))
        self.assertFalse(snapshot_verified(["restored", "new_capture"]))

    def test_snapshot_rejects_missing_or_contradictory_identity(self):
        from scripts.benchmark_loaders import snapshot_status
        with self.assertRaisesRegex(RuntimeError, "missing snapshot identity"):
            snapshot_status({"instance_id": "a", "capture_id": None},
                            {"instance_id": "b", "capture_id": None})
        with self.assertRaisesRegex(RuntimeError, "different snapshot captures"):
            snapshot_status({"instance_id": "a", "capture_id": "x"},
                            {"instance_id": "a", "capture_id": "y"})

    def test_snapshot_and_parity(self):
        from scripts.benchmark_loaders import snapshot_status, parity_check, summarize
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "b", "capture_id": "x"}), "restored")
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "b", "capture_id": "y"}), "new_capture")
        self.assertEqual(snapshot_status({"instance_id": "a", "capture_id": "x"},
                                         {"instance_id": "a", "capture_id": "x"}), "same_instance")
        row = {"stats": {"camera": {}, "prepared_size": [1, 1], "ss_tokens": 1, "hr_tokens": 1,
                         "resolution": 1, "source_vertices": 100, "source_faces": 100,
                         "export_settings": {}, "cuda_peak_allocated_mib": 123},
               "timings": {"e2e_s": 7}, "parity_sha256": {"fine": "abc"},
               "load_profile": {"events": [{"memory": {"rss_peak_bytes": 20}}]},
               "memory": {"capture": {"after_load": {"rss_peak_bytes": 15}}}}
        parity_check(row, row, True)
        with self.assertRaisesRegex(RuntimeError, "decoder input"):
            parity_check(row, dict(row, parity_sha256={"fine": "def"}), True)
        with self.assertRaisesRegex(RuntimeError, "source parity differs"):
            parity_check(row, dict(row, stats={**row["stats"], "source_faces": 101}), False)
        with self.assertRaisesRegex(RuntimeError, "source parity evidence missing"):
            parity_check(row, dict(row, stats={"source_faces": 100}), False)
        self.assertEqual(summarize([row])["observed_memory_max_bytes"]["rss_peak_bytes"], 20)

    def test_early_stage_parity(self):
        from scripts.benchmark_loaders import EARLY_STAGE_ORDER, first_stage_difference, parity_check
        stages = {key: {"sha256": key} for key in EARLY_STAGE_ORDER}
        base = {"stats": {"camera": {}, "prepared_size": [1, 1], "ss_tokens": 1, "hr_tokens": 33154,
                          "resolution": 1, "source_vertices": 1, "source_faces": 1, "export_settings": {}},
                "parity_sha256": {"fine": "a"}, "parity_stages": stages}
        candidate = dict(base, parity_stages={**stages, "lr_rollout_s": {"sha256": "different"}})
        self.assertIsNone(first_stage_difference(base, base))
        self.assertEqual(first_stage_difference(base, candidate)["stage"], "lr_rollout_s")
        with self.assertRaisesRegex(RuntimeError, "early stage parity differs: lr_rollout_s"):
            parity_check(base, candidate, True)

    def test_production_defaults_and_cache_seed(self):
        runtime = m.RuntimeConfig()
        self.assertEqual(m.DEFAULT_MODE, "gpu")
        self.assertEqual(runtime.mode, "gpu")
        self.assertEqual((runtime.cpu, runtime.memory_mib), (4, 16384))
        for key in ("audit", "memory_profile", "aux_gpu", "student_gpu", "optimize_request", "device_atlas"):
            self.assertFalse(getattr(runtime, key))
        self.assertEqual(runtime.autotune_policy, m.DEFAULT_AUTOTUNE_POLICY)
        # Runtime source changes invalidate immutable seed archives; do not
        # silently alias incompatible executables to the new fingerprint.
        with patch.object(m.modal, "is_local", return_value=True):
            with patch.object(m, "kernel_cache_key", return_value=m.KERNEL_CACHE_SEED["key"]):
                expected = m.KERNEL_CACHE_SEED if m.published_urls() else {}
                self.assertEqual(m.selected_kernel_seed(), expected)
            with patch.object(m, "kernel_cache_key", return_value="0" * 64):
                self.assertEqual(m.selected_kernel_seed(), {})
        with patch.object(m.modal, "is_local", return_value=False):
            self.assertEqual(m.selected_kernel_seed(), {})
        self.assertEqual(m.RuntimeConfig(autotune_policy="full").autotune_policy, "full")
        with self.assertRaisesRegex(ValueError, "autotune_policy"):
            m.RuntimeConfig(autotune_policy="invalid")

    def test_runtime_parameter_isolation(self):
        from dataclasses import FrozenInstanceError
        from unittest.mock import Mock
        fast = m.RuntimeConfig(mode="fast", audit=True, memory_profile=True)
        gpu = m.RuntimeConfig(mode="gpu", audit=True, memory_profile=True)
        stream = m.RuntimeConfig(mode="gpu_stream", audit=True, memory_profile=True)
        for runtime in (fast, gpu, stream):
            self.assertEqual(m.RuntimeConfig(**runtime.experiment(), **runtime.policy()), runtime)
            self.assertEqual(m.RuntimeConfig.from_instance(runtime), runtime)
            # Real local Modal SDK binding, without starting a remote container.
            m.bind_runtime(m.Sprint3DModel, runtime)
        self.assertEqual(len({r.mode for r in (fast, gpu, stream)}), 3)
        self.assertEqual(fast.policy(), gpu.policy())
        direct = m.RuntimeConfig(mode="gpu_stream", stream_direct=True, audit=True)
        self.assertTrue(direct.policy()["stream_direct"])
        m.bind_runtime(m.Sprint3DModel, direct)
        with self.assertRaises(FrozenInstanceError):
            fast.mode = "gpu"
        cls = Mock()
        m.bind_runtime(cls, gpu)
        cls.assert_called_once_with(**gpu.parameters())
        cls.with_options.assert_not_called()
        small = m.RuntimeConfig(cpu=2, memory_mib=8192)
        m.bind_runtime(cls, small)
        cls.with_options.assert_called_once_with(cpu=2, memory=8192)
        cls.with_options.return_value.assert_called_once_with(**small.parameters())

    def test_direct_stream_performance_comparison(self):
        from types import SimpleNamespace
        from scripts.acceptance import performance
        request = {"release": "pinned", "input_sha256": "same", "seed": 0}
        base = {"rounds": [{"summary": {"samples": 2}, "load_s": 20.0}],
                "results": [{"request": request, "pipeline_wall_s": 8.0}] * 2,
                "summary": {}}
        direct = {"rounds": [{"summary": {"samples": 2}, "load_s": 15.0}],
                  "results": [{"request": request, "pipeline_wall_s": 8.1}] * 2
                             + [{"request": request, "pipeline_wall_s": 100.0}],
                  "summary": {}}
        args = SimpleNamespace(pipeline_regression_pct=5, load_regression_pct=10)
        comparison = performance(base, direct, args)
        self.assertEqual(comparison["load_ratio"], 0.75)
        self.assertTrue(comparison["pipeline_pass"])
        self.assertTrue(comparison["load_pass"])
        self.assertEqual(comparison["pipeline_candidate_s"], 8.1)
        direct["results"][0] = {"request": dict(request, seed=1), "pipeline_wall_s": 8.1}
        with self.assertRaisesRegex(RuntimeError, "input order"):
            performance(base, direct, args)

    def test_runtime_rejects_invalid_combinations(self):
        for config in (
            {"mode": "unknown"}, {"mode": "fast", "cpu": 2, "memory_mib": 8192},
            {"mode": "fast", "student_gpu": True}, {"device_atlas": True},
            {"mode": "fast", "stream_direct": True}, {"mode": "gpu", "stream_direct": True},
            {"mode": "gpu_stream", "prefetch_base": True},
            {"audit": True, "prefetch_base": True}, {"converted_cache": "build"},
            {"mode": "fast", "converted_cache": "read"}, {"cpu": 2},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                m.RuntimeConfig(**config)


if __name__ == "__main__":
    unittest.main()
