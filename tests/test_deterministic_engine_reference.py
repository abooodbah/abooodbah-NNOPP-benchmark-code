import json
import sys
import unittest
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
ENGINE_DIR = THIS_DIR.parent / "engine" / "reference"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import deterministic_engine_reference as engine


def _load_json(name):
    return json.loads((ENGINE_DIR / name).read_text(encoding="utf-8"))


class DeterministicEngineReferenceTests(unittest.TestCase):
    def test_ddp_regression_targets_match_published_constants(self):
        packet = _load_json("ddp_regression_fixture.json")
        result = engine.evaluate_packet(packet)

        performance = result["criterion_results"]["performance"]["score_candidate"]["per_scale"]
        performance_by_label = {entry["scale_label"]: entry for entry in performance}

        self.assertAlmostEqual(performance_by_label["2_gpu"]["chosen_speedup"], 2.06, places=2)
        self.assertAlmostEqual(performance_by_label["4_gpu"]["chosen_speedup"], 3.60, places=2)
        self.assertAlmostEqual(
            performance_by_label["2_gpu"]["chosen_efficiency_percent"], 103.0, places=2
        )
        self.assertAlmostEqual(
            performance_by_label["4_gpu"]["chosen_efficiency_percent"], 95.0, places=2
        )

        sustainability = result["criterion_results"]["sustainability"]["score_candidate"]["per_scale"]
        sustainability_by_label = {entry["scale_label"]: entry for entry in sustainability}

        self.assertAlmostEqual(sustainability_by_label["2_gpu"]["chosen_ppse"], 1.02, places=2)
        self.assertAlmostEqual(sustainability_by_label["4_gpu"]["chosen_ppse"], 0.91, places=2)
        self.assertAlmostEqual(sustainability_by_label["2_gpu"]["chosen_mbepr"], 0.50, places=2)
        self.assertAlmostEqual(sustainability_by_label["4_gpu"]["chosen_mbepr"], 0.25, places=2)

    def test_four_gpu_efficiency_discrepancy_is_preserved_and_flagged(self):
        packet = _load_json("ddp_regression_fixture.json")
        result = engine.evaluate_packet(packet)
        performance = result["criterion_results"]["performance"]["score_candidate"]["per_scale"]
        performance_by_label = {entry["scale_label"]: entry for entry in performance}

        self.assertAlmostEqual(
            performance_by_label["4_gpu"]["derived_efficiency_percent"], 90.0, places=2
        )
        self.assertIn(
            "reported_efficiency_mismatch_vs_speedup",
            performance_by_label["4_gpu"]["flags"],
        )

    def test_evidence_status_cases(self):
        cases = _load_json("evidence_status_fixture.json")["cases"]
        for case in cases:
            with self.subTest(case_id=case["case_id"]):
                result = engine.evaluate_packet(case["packet"])
                self.assertEqual(
                    result["criterion_results"][case["criterion"]]["evidence_status"],
                    case["expected_status"],
                )


if __name__ == "__main__":
    unittest.main()
