"""CPU tests for bounded FlexGEMM search, using the upstream method contract."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sprint3d.runtime.autotune import flexgemm_policy


class FakeTriton:
    def __init__(self, timings):
        self.timings = timings
        self.cache = {}
        self.tested = []

    def prune_configs(self, kwargs):
        return list(self.timings)

    def _bench(self, *args, config, **kwargs):
        self.tested.append(config)
        return [self.timings[config], 0, 0]

    def run(self, key):
        if key not in self.cache:
            values = {c: self._bench(config=c) for c in self.prune_configs({})}
            self.cache[key] = min(values, key=values.get)
        return self.cache[key]


class FakePython:
    def _benchmark(self, args, kwargs, configs):
        return configs[0]


MODULE = types.SimpleNamespace(TritonPersistentCacheAutotuner=FakeTriton,
                               PersistentCacheAutoTuner=FakePython)


class AutotuneTests(unittest.TestCase):
    def test_one_candidate_cache_hit_and_restore(self):
        t = FakeTriton({"a": 2, "b": 1})
        with flexgemm_policy("one", MODULE) as m:
            self.assertEqual(t.run("new"), "a")
            self.assertEqual(t.run("new"), "a")
            self.assertEqual(t.tested, ["a"])
            self.assertEqual(m["triton_bench_calls"], 1)
            self.assertEqual(m["triton_candidates"], 2)
            self.assertEqual(FakePython()._benchmark((), {}, [1, 2]), 1)
            self.assertEqual(t.prune_configs({}), ["a", "b"])
        self.assertEqual(t.run("other"), "b")

    def test_reject_nonfinite_and_try_next(self):
        t = FakeTriton({"bad": float("inf"), "valid": 2, "later": 1})
        with flexgemm_policy("one", MODULE) as m:
            self.assertEqual(t.run("new"), "valid")
            self.assertEqual(t.tested, ["bad", "valid"])
            self.assertEqual(m["rejected_configs"], 1)

    def test_no_valid_config_is_not_cached(self):
        t = FakeTriton({"bad": float("inf")})
        with self.assertRaisesRegex(RuntimeError, "no executable"), flexgemm_policy("one", MODULE):
            t.run("new")
        self.assertEqual(t.cache, {})
        self.assertEqual(t.prune_configs({}), ["bad"])

    def test_full_and_unknown(self):
        t = FakeTriton({"a": 2, "b": 1})
        with flexgemm_policy("full", MODULE):
            self.assertEqual(t.run("new"), "b")
        with self.assertRaises(ValueError), flexgemm_policy("bad", MODULE):
            pass

    def test_exception_propagates_and_restores(self):
        original = FakeTriton.run
        with self.assertRaisesRegex(RuntimeError, "sentinel"), flexgemm_policy("one", MODULE):
            raise RuntimeError("sentinel")
        self.assertIs(FakeTriton.run, original)


if __name__ == "__main__":
    unittest.main()

