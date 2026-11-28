"""Pure unit tests for the HF Bucket transport; no credentials or network."""
import hashlib
import io
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from hf_bucket import HuggingFaceBucket, IntegrityError, public_url, CHUNK_SIZE


def http_error(status):
    return HTTPError("https://example.invalid", status, "test", None, None)


class Response(io.BytesIO):
    status = 200


class BucketTests(unittest.TestCase):
    def setUp(self):
        self.bucket = HuggingFaceBucket("owner/bucket", token="unit-test-only")
        self.path = "sprint3d/assets/sha256/a.glb"
        self.data = b"x" * (CHUNK_SIZE + 7)
        self.digest = hashlib.sha256(self.data).hexdigest()

    def test_url_validation(self):
        self.assertEqual(public_url("owner/bucket", self.path),
                         f"https://huggingface.co/buckets/owner/bucket/resolve/{self.path}")
        for value in ("../secret", "a/../b", "/absolute", "a?token=1", "a//b"):
            with self.assertRaises(ValueError):
                public_url("owner/bucket", value)

    def test_streaming_public_verification_no_token(self):
        response = Response(self.data)
        with patch("hf_bucket.urlopen", return_value=response) as open_url:
            self.bucket.verify(self.path, len(self.data), self.digest)
        request = open_url.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(request.get_header("Accept-encoding"), "identity")

    def test_same_size_remote_corruption(self):
        with patch("hf_bucket.urlopen", return_value=Response(self.data[:-1] + b"Y")):
            with self.assertRaises(IntegrityError):
                self.bucket.verify(self.path, len(self.data), self.digest)

    def test_existing_object_never_uploaded_again(self):
        with patch.object(self.bucket, "verify") as verify, patch.object(self.bucket, "upload") as upload:
            receipt = self.bucket.publish(Path("local.glb"), self.path, len(self.data), self.digest)
        verify.assert_called_once_with(self.path, len(self.data), self.digest)
        upload.assert_not_called()
        self.assertTrue(receipt["reused"])

    def test_404_upload_then_verified(self):
        with patch.object(self.bucket, "verify", side_effect=[http_error(404), None]) as verify:
            with patch.object(self.bucket, "upload") as upload:
                receipt = self.bucket.publish(Path("local.glb"), self.path, len(self.data), self.digest)
        self.assertEqual(verify.call_count, 2)
        upload.assert_called_once_with(Path("local.glb"), self.path)
        self.assertFalse(receipt["reused"])

    def test_permission_or_corruption_does_not_overwrite(self):
        for error in (http_error(403), IntegrityError("corrupt"), TimeoutError()):
            with patch.object(self.bucket, "verify", side_effect=error):
                with patch.object(self.bucket, "upload") as upload:
                    with self.assertRaises(type(error)):
                        self.bucket.publish(Path("local.glb"), self.path, len(self.data), self.digest)
                    upload.assert_not_called()

    def test_ambiguous_upload_success_reconciled_by_readback(self):
        with patch.object(self.bucket, "verify", side_effect=[http_error(404), None]):
            with patch.object(self.bucket, "upload", side_effect=TimeoutError()):
                result = self.bucket.publish(Path("local.glb"), self.path, len(self.data), self.digest)
        self.assertFalse(result["reused"])

    def test_ambiguous_upload_failure_remains_failure(self):
        with patch.object(self.bucket, "verify", side_effect=[http_error(404), http_error(404)]):
            with patch.object(self.bucket, "upload", side_effect=TimeoutError()):
                with self.assertRaises(TimeoutError):
                    self.bucket.publish(Path("local.glb"), self.path, len(self.data), self.digest)


if __name__ == "__main__":
    unittest.main()
