"""Recovery and timeout regressions for the cloud benchmark collector."""
from unittest.mock import Mock, patch
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_landscape_geometry import collect


def row_and_receipt():
    geometry = dict(mode="landscape", diagnostics=True, face_budget=1000000,
                    remesh_band=1, mesh_route="auto", sparse_fill="none")
    row = dict(job_id="test_001", sample="t016", variant="full_1m",
               input_sha256="a"*64, seed=0, background_mode="auto", model_quality="student",
               geometry=geometry, call_id="fc-test")
    receipt = dict(job_id=row["job_id"], sha256="b"*64, size=120,
                   path="jobs/test_001/output.glb",
                   request=dict(input_sha256=row["input_sha256"], seed=0, geometry=geometry),
                   stats=dict(model_quality="student", topology={"glb": {"faces": 3}}))
    return row, receipt


def test_committed_receipt_does_not_require_call_result():
    row, receipt = row_and_receipt()
    volume = Mock()
    volume.read_file.return_value = [json.dumps(receipt).encode()]
    with patch("modal.functions.FunctionCall.from_id", side_effect=AssertionError("must not poll")):
        assert collect(row, volume)["status"] == "succeeded"
        row.pop("call_id")
        assert collect(row, volume)["status"] == "succeeded"


def test_both_timeout_types_are_pending():
    from modal.exception import TimeoutError as ModalTimeoutError
    row, _ = row_and_receipt()
    volume = Mock()
    volume.read_file.side_effect = FileNotFoundError
    for error in (TimeoutError(), ModalTimeoutError()):
        with patch("modal.functions.FunctionCall.from_id") as factory:
            factory.return_value.get.side_effect = error
            assert collect(row, volume)["status"] == "pending"
            factory.return_value.get.assert_called_once_with(timeout=1)


def test_unknown_submission_is_not_replayed():
    row, _ = row_and_receipt()
    row.pop("call_id")
    volume = Mock()
    volume.read_file.side_effect = FileNotFoundError
    with patch("modal.functions.FunctionCall.from_id", side_effect=AssertionError("unknown call")):
        assert collect(row, volume)["status"] == "submission_unknown"


def test_transient_empty_receipt_is_retried_after_call_completes():
    row, receipt = row_and_receipt()
    volume = Mock()
    volume.read_file.side_effect = [[b""], [json.dumps(receipt).encode()]]
    with patch("modal.functions.FunctionCall.from_id") as factory:
        factory.return_value.get.return_value = {"sha256": receipt["sha256"]}
        assert collect(row, volume)["status"] == "succeeded"
    volume.read_file.side_effect = [[b""], [b""]]
    with patch("modal.functions.FunctionCall.from_id") as factory:
        factory.return_value.get.return_value = {"sha256": receipt["sha256"]}
        result = collect(row, volume)
        assert result["status"] == "pending"
        assert "JSONDecodeError" in result["error"]

def test_summary_observations_do_not_guess_missing_legacy_limits():
    from benchmark_landscape_geometry import summarize
    row, receipt = row_and_receipt()
    stats = receipt["stats"]
    stats.update(prepared_size=[390, 390], background_mode="auto", resolution=1536,
                 hr_raw_tokens=394865, hr_tokens=17273)
    data = {row["job_id"]: dict(row, status="succeeded", receipt=receipt)}
    summary, = summarize(data)
    assert (summary["input_sha256"], summary["seed"], summary["background_mode"],
            summary["prepared_size"], summary["resolution"], summary["hr_raw_tokens"],
            summary["hr_tokens"]) == ("a"*64, 0, "auto", [390, 390], 1536, 394865, 17273)
    assert summary["fine_support"] is None  # an old receipt cannot prove the configured limit
    stats["fine_support"] = dict(requested_resolution=1536, actual_resolution=1024,
                                 max_num_tokens=49152, n_tokens=50000, cap_satisfied=False)
    stats.update(resolution=1024, hr_tokens=50000)
    summary, = summarize(data)
    assert summary["fine_support"] == stats["fine_support"]


def test_collect_fails_closed_if_observed_background_differs_from_requested():
    import pytest
    row, receipt = row_and_receipt()
    receipt["stats"]["background_mode"] = "preserve"
    volume = Mock()
    volume.read_file.return_value = [json.dumps(receipt).encode()]
    with pytest.raises(RuntimeError, match="actual runtime background"):
        collect(row, volume)


def test_plan_accepts_held_out_jpg_and_rejects_unsafe_or_duplicate_names(tmp_path):
    import pytest
    from types import SimpleNamespace
    from benchmark_landscape_geometry import plan
    args = SimpleNamespace(images=tmp_path, samples=["heldout-01"], variants=["full_1m"],
                           seed=3, background_mode="preserve", app="trial", delivery="volume")
    (tmp_path / "heldout-01.jpg").write_bytes(b"fixture")
    row, = plan(args)["rows"]
    assert row["sample"] == "heldout-01" and row["input_sha256"] and row["seed"] == 3
    for names in (["../t016"], [r"D:\\outside"], ["x/y"], ["x.."], ["a"*48],
                  ["heldout-01", "HELDOUT-01"], ["CON"]):
        args.samples = names
        with pytest.raises(ValueError):
            plan(args)
