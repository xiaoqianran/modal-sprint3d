"""Volume/HF delivery regressions. No network, GPU, or real Modal calls."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import delivery as d
from hf_bucket import DEFAULT_BUCKET, IntegrityError, public_url


def glb_bytes(payload=b"fake-payload"):
    return struct.pack("<4sII", b"glTF", 2, 12 + len(payload)) + payload


def result_for(jid, data):
    return {"job_id": jid, "path": f"jobs/{jid}/output.glb",
            "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "request": {"input_sha256": "a" * 64, "release": "b" * 64, "seed": 0},
            "delivery_timings": {}}


class MemoryBucket:
    """Content-addressed fake with independent upload and readback bookkeeping."""
    def __init__(self, bucket, store, uploads):
        self.bucket, self.store, self.uploads = bucket, store, uploads

    def publish(self, source, remote_path, size, digest):
        data = source.read_bytes() if isinstance(source, Path) else source
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise IntegrityError("source mismatch")
        key = (self.bucket, remote_path)
        reused = key in self.store
        if reused and self.store[key] != data:
            raise IntegrityError("remote mismatch")
        if not reused:
            self.store[key] = data
            self.uploads.append(key)
        return {"url": public_url(self.bucket, remote_path), "reused": reused}


class DeliveryTests(unittest.TestCase):
    def test_compact_result_preserves_exact_native_wheel_hashes(self):
        hashes = {"sprint3d_cubvh.whl": "a" * 64, "sprint3d_cumesh.whl": "b" * 64}
        result = d.compact_result({"job_id": "job", "path": "jobs/job/output.glb",
                                   "size": 16, "sha256": "c" * 64,
                                   "native_wheel_hashes": hashes})
        self.assertEqual(result["native_wheel_hashes"], hashes)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store, self.uploads = {}, []
        self.factory = lambda bucket: MemoryBucket(bucket, self.store, self.uploads)

    def job(self, jid="job1", *, app=d.PRODUCTION_APP, data=None, intent=True):
        data = data if data is not None else glb_bytes()
        folder = self.root / "jobs" / jid
        folder.mkdir(parents=True)
        (folder / "output.glb").write_bytes(data)
        result = result_for(jid, data)
        frozen = d.make_intent(result, app, DEFAULT_BUCKET) if intent else None
        if frozen:
            result["delivery_intent"] = frozen
            d.write_json(folder / d.INTENT, frozen)
        d.write_json(folder / "result.json", result)
        return folder, frozen

    def test_atomic_job_publish_includes_intent_before_commit(self):
        import modal_app as m

        data = glb_bytes()
        stage = self.root / ".staging" / "job"
        stage.mkdir(parents=True)
        (stage / "output.glb").write_bytes(data)
        result = result_for("job", data)
        result["delivery_intent"] = d.make_intent(result, d.PRODUCTION_APP, DEFAULT_BUCKET)
        dest = self.root / "jobs" / "job"
        dest.parent.mkdir()
        m.publish_job(stage, dest, result)
        self.assertFalse(stage.exists())
        self.assertEqual(d.read_json(dest / d.INTENT), result["delivery_intent"])
        self.assertEqual(d.read_json(dest / "result.json"), result)
        with patch.object(m, "artifacts") as volume:
            volume.commit.side_effect = OSError("commit failed")
            with self.assertRaisesRegex(OSError, "commit failed"):
                m.finish_job_commit([result], 0)
            self.assertNotIn("batch_commit_id", result)

    def test_compact_result_excludes_large_diagnostics(self):
        result = result_for("job", glb_bytes())
        result["delivery_intent"] = d.make_intent(result, d.PRODUCTION_APP, DEFAULT_BUCKET)
        result["load_profile"] = {"large": "x" * (3 * 1024 * 1024)}
        receipt = d.compact_result(result)
        self.assertLess(len(json.dumps(receipt)), 4096)
        self.assertEqual(receipt["delivery"]["status"], "pending")
        self.assertNotIn("load_profile", receipt)

    def test_policy_frozen_and_legacy_jobs_not_migrated(self):
        folder, intent = self.job("new")
        result = d.read_json(folder / "result.json")
        d.assert_frozen_policy(folder, result, "huggingface", d.PRODUCTION_APP, DEFAULT_BUCKET)
        with self.assertRaisesRegex(ValueError, "different delivery policy"):
            d.assert_frozen_policy(folder, result, "volume", d.PRODUCTION_APP, DEFAULT_BUCKET)
        with self.assertRaisesRegex(ValueError, "different delivery policy"):
            d.assert_frozen_policy(folder, result, "huggingface", d.PRODUCTION_APP, "other/bucket")
        old, _ = self.job("old", intent=False)
        d.assert_frozen_policy(old, d.read_json(old / "result.json"), "volume", d.PRODUCTION_APP, DEFAULT_BUCKET)
        with self.assertRaises(ValueError):
            d.assert_frozen_policy(old, d.read_json(old / "result.json"), "huggingface", d.PRODUCTION_APP, DEFAULT_BUCKET)

    def test_discovery_isolation_legacy_and_unpublished(self):
        self.job("old", intent=False)
        self.job("trial", app="modal-sprint3d-trial-delivery-test")
        folder, intent = self.job("production")
        stage = self.root / ".staging" / "staged"
        stage.mkdir(parents=True)
        d.write_json(stage / d.INTENT, intent)
        incomplete, _ = self.job("incomplete")
        (incomplete / "result.json").unlink()
        self.assertEqual([i["job_id"] for _, i in d.discover(self.root, d.PRODUCTION_APP)], ["production"])
        self.assertEqual([i["job_id"] for _, i in d.discover(
            self.root, "modal-sprint3d-trial-delivery-test")], ["trial"])
        self.assertEqual(d.discover(self.root, d.PRODUCTION_APP, ["trial", "old"]), [])

    def test_delivery_and_idempotent_recovery_after_receipt_loss(self):
        folder, intent = self.job()
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=100)
        self.assertEqual(rows[0]["status"], "delivered")
        self.assertEqual(len(self.uploads), 2)  # GLB and public job index
        receipt = d.read_json(folder / d.RECEIPT)
        self.assertTrue(d.valid_receipt(receipt, intent))
        self.assertEqual(d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory), [])
        (folder / d.RECEIPT).unlink()
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=200)
        self.assertTrue(rows[0]["asset_reused"])
        self.assertEqual(len(self.uploads), 2)
        self.assertTrue(d.valid_receipt(d.read_json(folder / d.RECEIPT), intent))

    def test_upload_failure_keeps_source_and_retry_resumes(self):
        folder, intent = self.job()
        failed = Mock()
        failed.publish.side_effect = TimeoutError("simulated network failure")
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=lambda _: failed, now=100)
        self.assertEqual(rows[0]["status"], "retry_wait")
        retry = d.read_json(folder / d.RETRY)
        self.assertEqual(retry["attempts"], 1)
        self.assertTrue((folder / "output.glb").is_file())
        self.assertFalse((folder / d.RECEIPT).exists())
        self.assertEqual(d.status(intent, retry=retry, now=101)["status"], "retry_wait")
        self.assertIsNone(retry["next_retry_at"])
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, ["job1"], provider_factory=self.factory, now=101, strict=True)
        self.assertEqual(rows[0]["status"], "delivered")
        self.assertTrue(d.valid_receipt(d.read_json(folder / d.RECEIPT), intent))

    def test_asset_uploaded_before_index_failure_is_reused(self):
        folder, intent = self.job()
        bucket = self.factory(DEFAULT_BUCKET)
        original = bucket.publish
        def flaky(source, path, size, digest):
            if path.endswith(".json"):
                raise TimeoutError("index upload failed")
            return original(source, path, size, digest)
        bucket.publish = flaky
        failed = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=lambda _: bucket, now=100)
        self.assertEqual(failed[0]["status"], "retry_wait")
        self.assertEqual(len(self.uploads), 1)
        self.assertFalse((folder / d.RECEIPT).exists())
        recovered = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=161)
        self.assertTrue(recovered[0]["asset_reused"])
        self.assertEqual(len(self.uploads), 2)

    def test_receipt_write_failure_does_not_repeat_asset_upload(self):
        folder, intent = self.job()
        original = d.write_json
        def fail_receipt(path, value):
            if path.name == d.RECEIPT:
                raise OSError("receipt write failed")
            original(path, value)
        with patch.object(d, "write_json", side_effect=fail_receipt):
            rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=100)
        self.assertEqual(rows[0]["status"], "retry_wait")
        self.assertEqual(len(self.uploads), 2)
        self.assertFalse((folder / d.RECEIPT).exists())
        recovered = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=161)
        self.assertTrue(recovered[0]["asset_reused"])
        self.assertEqual(len(self.uploads), 2)

    def test_same_size_source_corruption_is_permanent(self):
        folder, intent = self.job()
        source = folder / "output.glb"
        data = source.read_bytes()
        source.write_bytes(data[:-1] + b"X")
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=100)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["error"], "IntegrityError")
        self.assertFalse((folder / d.RECEIPT).exists())
        self.assertEqual(self.uploads, [])

    def test_same_content_parallel_batch_uses_one_asset(self):
        a, ia = self.job("a")
        b, ib = self.job("b")
        c, ic = self.job("c", data=glb_bytes(b"different"))
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, provider_factory=self.factory, now=100)
        self.assertEqual({r["job_id"] for r in rows}, {"a", "b", "c"})
        self.assertEqual(len([p for _, p in self.uploads if p.endswith(".glb")]), 2)
        self.assertEqual(len([p for _, p in self.uploads if p.endswith(".json")]), 3)
        self.assertTrue(all(d.valid_receipt(d.read_json(f / d.RECEIPT), i)
                            for f, i in ((a, ia), (b, ib), (c, ic))))

    def test_missing_hf_credentials_cannot_undo_persisted_job(self):
        folder, intent = self.job()
        with patch.dict("os.environ", {"HF_TOKEN": ""}):
            rows = d.deliver_batch(self.root, d.PRODUCTION_APP, now=100)
        self.assertEqual(rows[0]["status"], "retry_wait")
        self.assertEqual(d.read_json(folder / "result.json")["delivery_intent"], intent)
        self.assertTrue((folder / "output.glb").is_file())

    def test_default_local_output_only_metadata_and_explicit_download(self):
        import modal_app as m

        result = d.compact_result(result_for("job", glb_bytes()))
        with patch.object(m, "download_result") as download:
            row = m.save_local_result(result, str(self.root), 0)
            download.assert_not_called()
            self.assertTrue(row["local_timings"]["download_skipped"])
            self.assertTrue((self.root / "job" / "result.json").is_file())
            self.assertFalse((self.root / "job" / "output.glb").exists())
            m.save_local_result(result, str(self.root), 0, download=True)
            download.assert_called_once_with(result, str(self.root), 0)

    def test_post_commit_dispatch_failure_is_visible_and_recoverable(self):
        import modal_app as m

        folder, intent = self.job("job")
        report = d.read_json(folder / "result.json")
        worker = Mock()
        worker.spawn.side_effect = [TimeoutError("dispatch lost"), Mock(object_id="fc-child")]
        with patch.object(m, "deliver_committed", worker):
            with self.assertRaises(TimeoutError):
                m.dispatch_committed_delivery(report)
            # Same persisted job is checked and reused by _generate on retry.
            recovered = m.existing_job(folder, report["request"])
            response = m.dispatch_committed_delivery(recovered)
        self.assertEqual(response["delivery"]["call_id"], "fc-child")
        self.assertEqual(worker.spawn.call_count, 2)
        self.assertEqual(d.read_json(folder / d.INTENT), intent)

    def test_volume_only_never_spawns_cpu_delivery(self):
        import modal_app as m
        with patch.object(m, "deliver_committed") as worker:
            result = m.dispatch_committed_delivery(result_for("job", glb_bytes()))
            worker.spawn.assert_not_called()
        self.assertEqual(result["delivery"]["status"], "not_requested")

    def test_cpu_commits_partial_receipts_before_native_retry(self):
        import modal_app as m
        a, _ = self.job("a")
        b, _ = self.job("b", data=glb_bytes(b"other"))
        bucket = self.factory(DEFAULT_BUCKET)
        publish = bucket.publish
        def flaky(source, path, size, digest):
            if isinstance(source, Path) and source.parent == b:
                raise TimeoutError("temporary network failure")
            return publish(source, path, size, digest)
        bucket.publish = flaky
        original = d.deliver_batch
        def batch(*args, **kwargs):
            return original(*args, **kwargs, provider_factory=lambda _: bucket)
        with patch.object(m, "artifacts") as volume, patch.object(d, "deliver_batch", side_effect=batch):
            with self.assertRaisesRegex(RuntimeError, "DELIVERY_RETRY_REQUIRED: b"):
                m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, ["a", "b"])
            volume.commit.assert_called_once()
            self.assertTrue((a / d.RECEIPT).is_file())
            self.assertTrue((b / d.RETRY).is_file())
            bucket.publish = publish
            rows = m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, ["a", "b"])
            self.assertEqual([r["job_id"] for r in rows], ["b"])
            self.assertEqual(len(self.uploads), 4)
            self.assertEqual(m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, ["a", "b"]), [])
            self.assertEqual(volume.commit.call_count, 2)

    def test_targeted_worker_rejects_scan_and_missing_intent(self):
        import modal_app as m
        with patch.object(m, "artifacts") as volume:
            for invalid in (None, []):
                with self.assertRaises(ValueError):
                    m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, invalid)
            volume.reload.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, ["missing"])

    def test_manual_force_attempt_does_not_trigger_native_retry(self):
        import modal_app as m

        folder, intent = self.job()
        failed = Mock()
        failed.publish.side_effect = TimeoutError("temporary failure")
        for _ in range(d.MAX_ATTEMPTS):
            d.deliver_batch(self.root, d.PRODUCTION_APP, ["job1"],
                            provider_factory=lambda _: failed, strict=True)
        original = d.deliver_batch
        def batch(*args, **kwargs):
            return original(*args, **kwargs, provider_factory=lambda _: failed)
        with patch.object(m, "artifacts") as volume, patch.object(d, "deliver_batch", side_effect=batch):
            rows = m.deliver_committed_jobs(self.root, d.PRODUCTION_APP, ["job1"], force=True)
            self.assertEqual(rows[0]["status"], "retry_wait")
            volume.commit.assert_called_once()
        self.assertEqual(d.read_json(folder / d.RETRY)["attempts"], 1)

    def test_native_retry_budget_and_permanent_failure(self):
        folder, intent = self.job()
        failed = Mock()
        failed.publish.side_effect = TimeoutError("temporary failure")
        for attempt in range(1, d.MAX_ATTEMPTS + 1):
            rows = d.deliver_batch(self.root, d.PRODUCTION_APP, ["job1"], provider_factory=lambda _: failed, strict=True)
            self.assertEqual(rows[0]["attempts"], attempt)
            self.assertEqual(rows[0]["status"], "failed" if attempt == d.MAX_ATTEMPTS else "retry_wait")
        self.assertEqual(d.deliver_batch(self.root, d.PRODUCTION_APP, ["job1"], provider_factory=self.factory, strict=True), [])
        rows = d.deliver_batch(self.root, d.PRODUCTION_APP, ["job1"], force=True, provider_factory=self.factory, strict=True)
        self.assertEqual(rows[0]["status"], "delivered")
        self.assertTrue(d.valid_receipt(d.read_json(folder / d.RECEIPT), intent))


if __name__ == "__main__":
    unittest.main()
