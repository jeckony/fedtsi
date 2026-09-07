"""Current-paper convergence semantics, multi-seed aggregation and provenance gates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from fedtsi.config import ROOT, ConfigError, load_config
from fedtsi.evaluation.efficiency import detect_target_round, validate_and_measure
from fedtsi.protocols import load_protocol
from fedtsi.provenance import canonical_hash


class PaperEfficiencyTest(unittest.TestCase):
    def protocol(self):
        return load_protocol(ROOT / "configs/protocols/efficiency_paper.json")

    def records(self, protocol):
        records = []
        sources = {
            "fedtsi/runners/efficiency.py", "fedtsi/baselines/prototype.py",
            "fedtsi/evaluation/timing.py", "fedtsi/runners/factory.py",
            "fedtsi/data/partition_audit.py", "fedtsi/provenance.py",
            "fedtsi/protocols.py", "protocol",
        }
        for method in protocol["methods"]:
            for seed in protocol["training"]["seeds"]:
                duration = (seed + 1) * 0.001
                records.append({
                    "_source": f"synthetic_{method['key']}_{seed}", "status": "complete",
                    "method_key": method["key"], "seed": seed,
                    "protocol_sha256": canonical_hash(protocol),
                    "environment_policy_passed": True,
                    "environment": {"python": "synthetic", "pytorch": "synthetic", "gpu": "synthetic"},
                    "dataset_audit": {"sha256": "a" * 64},
                    "protected_core_sha256": {key: "b" * 64 for key in protocol["reference_core_sha256"]},
                    "experiment_hash_schema": 2,
                    "experiment_code_sha256": {key: "c" * 64 for key in sources},
                    "validation": {"rounds": list(range(201)), "macro_accuracy": [0.1] + [0.6] * 200},
                    "selection_history": [list(range(10)) for _ in range(200)],
                    "aggregation_timing": {
                        "clock": "time.perf_counter_ns", "cuda_synchronize": True, "unit": "seconds",
                        "rounds": [{"round": r, "total_seconds": duration,
                                    "components_seconds": {key: duration / len(method["aggregation_components"]) for key in method["aggregation_components"]}}
                                   for r in range(1, 201)],
                    },
                })
        return records

    def test_sustained_target_is_reported_when_confirmed(self):
        for horizon, expected in ((8, None), (9, 9), (20, 9)):
            result = detect_target_round(range(horizon + 1), [0.1] + [0.6] * horizon,
                                         target_accuracy_pct=50, smooth_window=5, consecutive=5,
                                         report_at="confirmation", require_full_window=True)
            self.assertEqual(result, expected)

    def test_short_spike_does_not_count_as_convergence(self):
        values = [0.1] + [0.6] * 5 + [0.1] * 20
        self.assertIsNone(detect_target_round(range(len(values)), values,
                                             target_accuracy_pct=50, report_at="confirmation", require_full_window=True))

    def test_three_seed_statistics_and_complete_matrix(self):
        protocol = self.protocol()
        rows, summary, errors, _ = validate_and_measure(self.records(protocol), protocol)
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 21)
        self.assertEqual(len(summary), 7)
        for row in summary:
            self.assertEqual(row["rounds_mean"], 9)
            self.assertEqual(row["rounds_std"], 0)
            self.assertAlmostEqual(row["average_aggregation_ms_mean"], 2)
            self.assertAlmostEqual(row["average_aggregation_ms_std"], 1)

    def test_strict_protocol_rejects_mixed_protocols_or_sources(self):
        protocol = self.protocol()
        records = self.records(protocol)
        records[0]["protocol_sha256"] = "d" * 64
        self.assertTrue(any("protocol hash mismatch" in error for error in validate_and_measure(records, protocol)[2]))
        records = self.records(protocol)
        records[0]["experiment_code_sha256"]["fedtsi/runners/factory.py"] = "d" * 64
        self.assertTrue(any("experiment-code hashes" in error for error in validate_and_measure(records, protocol)[2]))

    def test_missing_seed_is_not_summarized_as_three_runs(self):
        protocol = self.protocol()
        errors = validate_and_measure(self.records(protocol)[:-1], protocol)[2]
        self.assertTrue(any("missing runs" in error for error in errors))

    def test_new_and_legacy_configuration_seed_sets_stay_separate(self):
        load_config(ROOT / "configs/experiments/efficiency_paper.yaml")
        with self.assertRaises(ConfigError):
            load_config(ROOT / "configs/experiments/efficiency_legacy.yaml", ['launcher.seeds="0,1,2"'])

    def test_evaluation_import_is_independent_of_torch(self):
        result = subprocess.run([sys.executable, "-c", "import fedtsi.evaluation.efficiency,sys; assert 'torch' not in sys.modules"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
