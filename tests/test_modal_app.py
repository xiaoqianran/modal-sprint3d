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


if __name__ == "__main__":
    unittest.main()
