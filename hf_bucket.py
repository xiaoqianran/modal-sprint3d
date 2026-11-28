"""Small HF Storage Bucket adapter; only CPU delivery uses the HF SDK."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_BUCKET = "seachen/modal-vllm-sglang-assets"
CHUNK_SIZE = 1024 * 1024
_BUCKET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_SAFE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")


class IntegrityError(ValueError):
    """Never overwrite an object with a mismatching content address."""


def validate_bucket(bucket: str) -> str:
    if not isinstance(bucket, str) or not _BUCKET.fullmatch(bucket):
        raise ValueError("HF bucket must be owner/name")
    return bucket


def public_url(bucket: str, remote_path: str) -> str:
    validate_bucket(bucket)
    if not isinstance(remote_path, str) or not _SAFE.fullmatch(remote_path) or any(
        part in (".", "..") for part in remote_path.split("/")
    ):
        raise ValueError("unsafe HF object path")
    return f"https://huggingface.co/buckets/{quote(bucket, safe='/')}/resolve/{quote(remote_path, safe='/')}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HuggingFaceBucket:
    def __init__(self, bucket: str, token: str | None = None):
        self.bucket = validate_bucket(bucket)
        self.token = token or os.environ.get("HF_TOKEN")
        if not self.token:
            raise PermissionError("HF_TOKEN is required in huggingface-secret")

    def verify(self, remote_path: str, size: int, digest: str) -> None:
        # Public readback follows the URL used by clients; never send HF_TOKEN.
        request = Request(public_url(self.bucket, remote_path), headers={"Accept-Encoding": "identity"})
        actual = hashlib.sha256()
        received = 0
        with urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise RuntimeError("HF verification requires a full response")
            for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                received += len(chunk)
                if received > size:
                    raise IntegrityError("HF object exceeds expected size")
                actual.update(chunk)
        if received != size or actual.hexdigest() != digest:
            raise IntegrityError("HF object does not match its SHA-256 receipt")

    def upload(self, source: Path | bytes, remote_path: str) -> None:
        from huggingface_hub import batch_bucket_files

        public_url(self.bucket, remote_path)
        payload = str(source) if isinstance(source, Path) else source
        batch_bucket_files(self.bucket, add=[(payload, remote_path)], token=self.token)

    def publish(self, source: Path | bytes, remote_path: str, size: int, digest: str) -> dict:
        """404 alone authorizes upload; verify any ambiguous upload outcome."""
        url = public_url(self.bucket, remote_path)
        try:
            self.verify(remote_path, size, digest)
        except HTTPError as error:
            if error.code != 404:
                raise
        else:
            return {"url": url, "reused": True}
        try:
            self.upload(source, remote_path)
        except Exception as upload_error:
            # The server may already have committed the object before a timeout.
            try:
                self.verify(remote_path, size, digest)
            except IntegrityError:
                raise
            except Exception:
                raise upload_error from None
        else:
            self.verify(remote_path, size, digest)
        return {"url": url, "reused": False}
