# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub==2.1.1", "hf-xet==1.6.0"]
# ///
"""Standalone Xet RAM throughput experiment; not imported by Gallery.

Usage: uv run --python 3.12 --script experiments/xet_stream_benchmark.py
  --path sprint3d/assets/sha256/<sha256>.glb --size <receipt bytes>
"""
import argparse
import hashlib
import json
import os
import re
import time
from urllib.parse import urljoin, urlsplit

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

HUB = "https://huggingface.co"
BUCKET = "seachen/modal-vllm-sglang-assets"
PATH = re.compile(r"sprint3d(?:/trials/modal-sprint3d-trial-[A-Za-z0-9-]{1,43})?/assets/sha256/([a-f0-9]{64})\.glb")


def measure(path: str, size: int) -> dict:
    from hf_xet import XetFileInfo, XetSession
    from huggingface_hub import HfApi

    match = PATH.fullmatch(path)
    if not match or not 12 < size <= 512 * 1024 * 1024:
        raise ValueError("Invalid asset receipt")
    start = time.perf_counter()
    meta = HfApi(endpoint=HUB, token=False).get_bucket_file_metadata(BUCKET, path, token=False)
    if meta.size != size or not meta.xet_file_data:
        raise ValueError("Metadata does not match receipt or lacks Xet data")
    data = meta.xet_file_data
    refresh = urljoin(HUB, data.refresh_route)
    if urlsplit(refresh).scheme != "https" or urlsplit(refresh).netloc != "huggingface.co":
        raise ValueError("Unexpected token refresh origin")
    metadata_s = time.perf_counter() - start
    session = XetSession()
    group = session.new_download_stream_group(token_refresh_url=refresh, token_refresh_headers={})
    stream = group.download_stream(XetFileInfo(data.file_hash, meta.size))
    stream_start = time.perf_counter()
    digest = hashlib.sha256()
    received = 0
    first = None
    try:
        for chunk in stream:
            if not chunk:
                continue
            if first is None:
                first = time.perf_counter() - start
            received += len(chunk)
            if received > size:
                raise ValueError("Stream exceeds receipt size")
            digest.update(chunk)
    finally:
        stream.cancel()
    end = time.perf_counter()
    if received != size or digest.hexdigest() != match.group(1):
        raise ValueError("Size or SHA-256 mismatch")
    return {
        "bytes": received, "metadata_s": metadata_s,
        "stream_setup_s": stream_start - start - metadata_s,
        "first_byte_s": first, "stream_s": end - stream_start,
        "total_s": end - start, "MB_per_s": received / (end - start) / 1e6,
        "sha256_verified": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True)
    parser.add_argument("--size", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(measure(args.path, args.size), indent=2))
