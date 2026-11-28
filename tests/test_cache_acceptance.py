"""Unit tests for the focused converted-cache acceptance harness."""
import unittest

from scripts.cache_acceptance import (
    cache_phase_summary,
    compare_loads,
    is_trial_app_name,
)


def cache_report(integrity="immutable_receipt", status="hit", route_count=7):
    events = []
    payloads = {}
    for index in range(route_count):
        eligible = index < 2
        if eligible:
            key = f"{index:064x}"
            payloads[key] = {"size": 100, "sha256": "b" * 64}
        events.append({
            "stage": "base",
            "converted_cache": status if eligible else "not_worth_storing",
            "cache": {
                "eligible": eligible,
                "integrity_mode": integrity,
                "verify_s": 0.01,
            },
        })
    evidence = {
        "eligible": len(payloads),
        "covered": len(payloads),
        "payloads": payloads,
        "source_bytes": 400,
        "payload_bytes": 200,
        "saved_bytes": 200,
    }
    return {
        "status": "passed",
        "results": [{"load_profile": {"events": events}}],
        "rounds": [{"cache_evidence": evidence}],
    }


def perf_report(load_s, seed=0):
    return {
        "status": "passed",
        "results": [{
            "request": {"release": "release-a", "input_sha256": "a" * 64, "seed": seed},
            "load_s": load_s,
        }],
    }


class CacheAcceptanceTests(unittest.TestCase):
    def test_cache_phase_accepts_immutable_receipt(self):
        result = cache_phase_summary(cache_report(), "immutable_receipt", {"hit"})
        self.assertEqual(result["eligible"], 2)
        self.assertAlmostEqual(result["verify_s_total"], 0.02)
        self.assertEqual(result["evidence"]["saved_bytes"], 200)

    def test_cache_phase_rejects_wrong_integrity_mode(self):
        with self.assertRaisesRegex(RuntimeError, "integrity mode"):
            cache_phase_summary(cache_report(), "full_sha256", {"hit"})

    def test_cache_phase_rejects_incomplete_routes(self):
        with self.assertRaisesRegex(RuntimeError, "seven base checkpoints"):
            cache_phase_summary(cache_report(route_count=6), "immutable_receipt", {"hit"})

    def test_perf_comparison_requires_identical_input_and_seed(self):
        with self.assertRaisesRegex(RuntimeError, "identical release, input and seed"):
            compare_loads(perf_report(18.83), perf_report(12.0, seed=1))

    def test_perf_comparison_classifies_speedup_and_noise(self):
        faster = compare_loads(perf_report(18.83), perf_report(12.0))
        near = compare_loads(perf_report(18.83), perf_report(18.5))
        slower = compare_loads(perf_report(18.83), perf_report(54.33))
        self.assertEqual(faster["decision"], "faster")
        self.assertEqual(near["decision"], "inconclusive")
        self.assertEqual(slower["decision"], "slower")

    def test_only_isolated_trial_apps_are_allowed(self):
        self.assertTrue(is_trial_app_name("modal-sprint3d-trial-cache-a"))
        self.assertFalse(is_trial_app_name("modal-sprint3d"))
        self.assertFalse(is_trial_app_name("modal-sprint3d-trial-"))
        self.assertFalse(is_trial_app_name("modal-sprint3d-trial-缓存"))



    def test_missing_phase_report_records_failure(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.cache_acceptance import run_phase

        with tempfile.TemporaryDirectory() as tmp, patch("scripts.cache_acceptance.run_logged"):
            out = Path(tmp)
            target = out / "summary.json"
            with self.assertRaisesRegex(RuntimeError, "expected one report"):
                run_phase("build", [], out, "trial", SimpleNamespace(startup_wait=1, remote_timeout=1),
                          {"phases": {}}, target)
            self.assertEqual(json.loads(target.read_text())["phases"]["build"]["status"], "failed")

    def test_parallel_phases_preserve_both_reports(self):
        import json
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from threading import Barrier
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.cache_acceptance import run_phase

        barrier = Barrier(2, timeout=5)
        def fake_run(command, log, **kwargs):
            barrier.wait()
            folder = Path(command[command.index("--output") + 1]) / "sample"
            folder.mkdir()
            (folder / "report.json").write_text('{"status":"passed"}', encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            state = {"phases": {}}
            target = out / "summary.json"
            args = SimpleNamespace(startup_wait=1, remote_timeout=1)
            with patch("scripts.cache_acceptance.run_logged", side_effect=fake_run):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(run_phase, name, [], out, "trial", args, state, target)
                               for name in ("baseline", "cached")]
                    for future in futures:
                        future.result()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), state)
            self.assertEqual({k: v["status"] for k, v in state["phases"].items()},
                             {"baseline": "passed", "cached": "passed"})

    def test_large_benchmark_report_receipt_roundtrip_and_corruption(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from modal_app import publish_benchmark_receipt, read_benchmark_receipt

        batch = "testbatch"
        rows = [{"job_id": "testbatch_00", "diagnostics": "x" * (3 * 1024 * 1024)}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("modal_app.artifacts") as volume:
                receipt = publish_benchmark_receipt(batch, rows, root=root)
                volume.commit.assert_called_once()
                self.assertGreater(receipt["size"], 2 * 1024 * 1024)
                self.assertLess(len(str(receipt)), 512)
                data = (root / receipt["path"]).read_bytes()
                volume.read_file.return_value = iter((data[:100], data[100:]))
                self.assertEqual(read_benchmark_receipt(receipt, batch), rows)
                volume.read_file.return_value = iter((data[:-1] + b"X",))
                with self.assertRaisesRegex(RuntimeError, "integrity mismatch"):
                    read_benchmark_receipt(receipt, batch)
                with self.assertRaisesRegex(ValueError, "invalid benchmark receipt"):
                    read_benchmark_receipt(dict(receipt, path="other.json"), batch)
